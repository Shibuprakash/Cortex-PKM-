"""
Embedding service — turns text into a 384-dim vector with all-MiniLM-L6-v2,
and owns the WRITE side of storage: splitting a PDF into per-page pieces and the
PostgreSQL + Qdrant dual-write. Runs locally via sentence-transformers,
independent of Ollama/Gemini, so the embedding space stays stable regardless of
chat backend.
"""
import uuid
from functools import lru_cache

from django.conf import settings
from django.contrib.postgres.search import SearchVector
from django.db.models import F, Func, TextField, Value
from qdrant_client.models import PointStruct

from core import qdrant

# Fixed namespace so a given (item_id, chunk_index) always maps to the same
# Qdrant point UUID — makes re-indexing idempotent (upsert overwrites).
_POINT_NS = uuid.UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8")


@lru_cache(maxsize=1)
def get_embedder():
    # Lazy singleton: the ~90 MB model loads on first use and is cached for the
    # life of the process. The import is inside the function so management
    # commands that never embed (migrate, makemigrations) don't pay for it.
    from sentence_transformers import SentenceTransformer  #Imports the library only when needed.

    return SentenceTransformer(settings.EMBEDDING_MODEL) 


def encode(text: str) -> list[float]:
    # One string -> one normalized 384-dim vector as a plain list (JSON/Qdrant
    # friendly). Normalizing means cosine similarity == dot product downstream.
    vector = get_embedder().encode(text, normalize_embeddings=True)
    return vector.tolist()


# ── Chunking ────────────────────────────────────────────────────────────────

def make_chunks(item_fields):
    """Return the list of text pieces to embed for one item.

    - PDF: one piece per page. We prepend the Title/Summary header to each page
      so every page still says which document it came from.
    - Everything else (note, url, image): one piece = the whole combined_text.
    """
    pages = item_fields.get("pages")

    # Only PDFs carry a per-page list. If it's missing/empty, fall through to the
    # single-chunk case below.
    if item_fields.get("source_type") == "pdf" and pages:
        header = _header_for(item_fields)
        chunks = []
        for page_text in pages:
            page_text = page_text.strip()
            if not page_text:
                continue
            if header:
                chunks.append(header + "\n\n" + page_text)
            else:
                chunks.append(page_text)
        if chunks:
            return chunks

    # Non-PDF (or a PDF with no usable pages): embed the whole thing as one vector.
    return [item_fields.get("combined_text", "")]


# ── Dual-write (PostgreSQL row + Qdrant point(s)) ────────────────────────────

# The real column names on the KnowledgeItem model. write_item() keeps only
# these keys from the incoming dict, so an extra key (like the "error" note that
# enrich adds when Ollama is down) can't break KnowledgeItem.objects.create().
MODEL_FIELDS = {
    "source_type", "source_path", "title", "thumbnail_path", "raw_text",
    "image_description", "user_notes", "combined_text", "summary", "tags",
}


def write_item(item_fields):
    """Save one finished item to BOTH databases and return the saved row.

    Steps:
      1. Create the KnowledgeItem row in PostgreSQL.
      2. Fill its search_vector (the keyword/BM25 index column).
      3. Turn its combined_text into vector(s) and store them in Qdrant.
    If step 3 fails, we delete the row from step 1 so the two databases never
    disagree about what exists.
    """
    from core.models import KnowledgeItem  # imported here to avoid import cycles

    # Keep only the keys that are real model fields.
    data = {}
    for key, value in item_fields.items():
        if key in MODEL_FIELDS:
            data[key] = value

    item = KnowledgeItem.objects.create(**data)   # step 1: PostgreSQL row
    _update_search_vector(item)                   # step 2: keyword index

    try:
        _index_chunks(item, item_fields)          # step 3: Qdrant vectors
    except Exception:
        item.delete()                             # undo step 1 if step 3 failed
        raise

    return item


def _update_search_vector(item):
    """Fill the item's search_vector column, used later for keyword/BM25 search.

    search_vector is a special PostgreSQL full-text column. We build it from
    title + summary + combined_text + tags, so a keyword query can match any of
    them. `tags` is a list column, so we use PostgreSQL's array_to_string() to
    turn ["a", "b"] into "a b" before adding it to the searchable text.
    """
    from core.models import KnowledgeItem

    # array_to_string(tags, ' ') -> the tags list joined into a single string.
    tags_as_text = Func(F("tags"), Value(" "), function="array_to_string", output_field=TextField())

    KnowledgeItem.objects.filter(pk=item.pk).update(
        search_vector=SearchVector("title", "summary", "combined_text") + SearchVector(tags_as_text)
    )


def _index_chunks(item, item_fields):
    """Embed the item's text and store the vector(s) in Qdrant.

    A PDF becomes one vector per page; every other item becomes one vector. Every
    vector carries the same item_id in its payload, which links it back to the
    PostgreSQL row.
    """
    chunks = make_chunks(item_fields)

    # Build one Qdrant "point" (id + vector + payload) for each chunk.
    points = []  # This list will store all the Qdrant points.
    for chunk_index, chunk_text in enumerate(chunks):
        point = PointStruct(
            id=_point_id(item.id, chunk_index),
            vector=encode(chunk_text),            # MiniLM turns the text into 384 numbers
            payload={
                "item_id": item.id,               # links this vector back to its PG row
                "source_type": item.source_type,
                "created_at": item.created_at.isoformat(),
                "chunk_index": chunk_index,
            },
        )
        points.append(point)

    qdrant.bootstrap()  # make sure the collection exists (safe to call every time)
    # upsert = insert-or-overwrite these points in Qdrant in one call.
    qdrant.get_client().upsert(collection_name=settings.QDRANT_COLLECTION, points=points)


def _header_for(item_fields):
    # A short "Title / Summary" string that make_chunks() prepends to each PDF
    # page, so every page vector still says which document it came from.
    parts = []
    if item_fields.get("title"):
        parts.append(f"Title: {item_fields['title']}")
    if item_fields.get("summary"):
        parts.append(f"Summary: {item_fields['summary']}")
    return "\n".join(parts)


def _point_id(item_id, chunk_index):
    # Build a stable UUID for each (item, chunk). Because it's always the same
    # for the same pair, re-indexing an item overwrites its old points instead
    # of creating duplicates.
    return str(uuid.uuid5(_POINT_NS, f"{item_id}-{chunk_index}"))


# ── Retrieval helper: collapse chunk hits back to whole items ────────────────

def collapse_to_parent(hits):
    """Turn chunk-level search hits into one hit per item.

    A long document is stored as several chunks, so a single search can return
    multiple hits that belong to the same item. We keep only the best-scoring hit
    for each item_id, then sort those from highest score to lowest — so the user
    sees each whole item once, ranked by its strongest matching passage.
    (Each `hit` is a Qdrant result with a `.payload` dict and a `.score`.)
    """
    best_hit_by_item = {}
    for hit in hits:
        item_id = hit.payload["item_id"]
        # Keep this hit if it's the first one for its item, or if it scores
        # higher than the best one we've seen for that item so far.
        seen_better = item_id in best_hit_by_item and best_hit_by_item[item_id].score >= hit.score
        if not seen_better:
            best_hit_by_item[item_id] = hit

    # Return the kept hits, highest score first.
    return sorted(best_hit_by_item.values(), key=lambda hit: hit.score, reverse=True)
