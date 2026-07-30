"""
Embedding service — turns text into a 384-dim vector with all-MiniLM-L6-v2,
and owns the WRITE side of storage: chunking long docs and the PostgreSQL +
Qdrant dual-write. Runs locally via sentence-transformers, independent of
Ollama/Gemini, so the embedding space stays stable regardless of chat backend.
"""
import re
import uuid
from functools import lru_cache

from django.conf import settings
from django.contrib.postgres.search import SearchVector
from django.db.models import F, Func, TextField, Value
from qdrant_client.models import PointStruct

from core import qdrant

# --- Chunking thresholds (workflow §5). "Token" is approximated as one
# whitespace word — good enough for these thresholds and keeps chunking pure
# (no tokenizer/model load), so it stays fast and unit-testable without torch.
SINGLE_CHUNK_MAX_TOKENS = 1000   # <= this -> embed the whole thing as one vector
CHUNK_TOKENS = 500               # target window size for long docs
CHUNK_OVERLAP = 80               # words shared between neighbouring windows

# Fixed namespace so a given (item_id, chunk_index) always maps to the same
# Qdrant point UUID — makes re-indexing idempotent (upsert overwrites).
_POINT_NS = uuid.UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8")


@lru_cache(maxsize=1)
def get_embedder():
    # Lazy singleton: the ~90 MB model loads on first use and is cached for the
    # life of the process. The import is inside the function so management
    # commands that never embed (migrate, makemigrations) don't pay for it.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.EMBEDDING_MODEL)


def encode(text: str) -> list[float]:
    # One string -> one normalized 384-dim vector as a plain list (JSON/Qdrant
    # friendly). Normalizing means cosine similarity == dot product downstream.
    vector = get_embedder().encode(text, normalize_embeddings=True)
    return vector.tolist()


# ── Chunking ────────────────────────────────────────────────────────────────

def chunk_if_long(text: str, header: str = "") -> list[str]:
    """Return the passages to embed for `text`.

    Short text (<= ~1000 tokens) -> one chunk, the text as-is.
    Long text -> ~500-token windows with ~80-token overlap, split on paragraph
    boundaries. `header` (e.g. "Title: ...\\nSummary: ...") is prepended to every
    window EXCEPT the first — the first window already begins with it (it's the
    start of combined_text), so each chunk stays self-describing without doubling
    the header on chunk 0.
    """
    if _approx_tokens(text) <= SINGLE_CHUNK_MAX_TOKENS:
        return [text]

    windows = _split_windows(text)
    if header:
        windows = [windows[0]] + [f"{header}\n\n{w}" for w in windows[1:]]
    return windows


def _approx_tokens(text: str) -> int:
    return len(text.split())


def _split_windows(text: str, size: int = CHUNK_TOKENS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    # Pack whole paragraphs into ~`size`-word windows; carry the last ~`overlap`
    # words into the next window so context isn't cut mid-thought. A single
    # oversized paragraph is hard-split by words.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    windows: list[str] = []
    current: list[str] = []

    for para in paragraphs:
        words = para.split()
        if len(words) > size:
            if current:
                windows.append(" ".join(current))
                current = []
            for i in range(0, len(words), size - overlap):
                windows.append(" ".join(words[i:i + size]))
            continue
        if len(current) + len(words) > size:
            windows.append(" ".join(current))
            current = current[-overlap:] + words   # seed next window with overlap
        else:
            current += words

    if current:
        windows.append(" ".join(current))
    return windows or [text]


# ── Dual-write (PostgreSQL row + Qdrant point(s)) ────────────────────────────

# Only these keys are accepted from the enriched dict — anything else (e.g. an
# "error" note from enrich) is ignored, so write_item(**item_fields) is safe.
_MODEL_KEYS = {
    "source_type", "source_path", "title", "thumbnail_path", "raw_text",
    "image_description", "user_notes", "combined_text", "summary", "tags",
}


def write_item(item_fields: dict):
    """Persist one enriched item: create the KnowledgeItem row, build its BM25
    search_vector, and upsert one Qdrant point per chunk (payload carries
    item_id/source_type/created_at). Returns the saved KnowledgeItem.

    If Qdrant fails, the PostgreSQL row is rolled back so the two stores never
    drift out of sync.
    """
    from core.models import KnowledgeItem  # local import avoids app-load cycles

    data = {k: v for k, v in item_fields.items() if k in _MODEL_KEYS}
    item = KnowledgeItem.objects.create(**data)
    _update_search_vector(item)

    try:
        _index_chunks(item, item_fields)
    except Exception:
        item.delete()  # keep PG and Qdrant consistent
        raise
    return item


def _update_search_vector(item) -> None:
    from core.models import KnowledgeItem

    # BM25 arm = full-text over title + summary + tags + combined_text.
    # tags is an ArrayField, so array_to_string(tags, ' ') folds it into text.
    tags_text = Func(F("tags"), Value(" "), function="array_to_string", output_field=TextField())
    KnowledgeItem.objects.filter(pk=item.pk).update(
        search_vector=SearchVector("title", "summary", "combined_text") + SearchVector(tags_text)
    )


def _index_chunks(item, item_fields: dict) -> None:
    header = _header_for(item_fields)
    chunks = chunk_if_long(item_fields.get("combined_text", ""), header=header)

    points = [
        PointStruct(
            id=_point_id(item.id, idx),
            vector=encode(chunk),
            payload={
                "item_id": item.id,
                "source_type": item.source_type,
                "created_at": item.created_at.isoformat(),
                "chunk_index": idx,
            },
        )
        for idx, chunk in enumerate(chunks)
    ]

    qdrant.bootstrap()  # idempotent — ensures the collection exists
    qdrant.get_client().upsert(collection_name=settings.QDRANT_COLLECTION, points=points)


def _header_for(item_fields: dict) -> str:
    # Compact context prepended to later chunks of long docs.
    parts = []
    if item_fields.get("title"):
        parts.append(f"Title: {item_fields['title']}")
    if item_fields.get("summary"):
        parts.append(f"Summary: {item_fields['summary']}")
    return "\n".join(parts)


def _point_id(item_id: int, chunk_index: int) -> str:
    # Deterministic UUID per (item, chunk) — re-indexing overwrites cleanly.
    return str(uuid.uuid5(_POINT_NS, f"{item_id}-{chunk_index}"))


# ── Retrieval helper: collapse chunk hits back to whole items ────────────────

def collapse_to_parent(hits: list) -> list:
    """Given Qdrant search hits (each with payload.item_id + score), keep the
    best-scoring chunk per item_id and return them highest-score first — so the
    user always sees whole items, never fragments (workflow §5)."""
    best: dict = {}
    for hit in hits:
        item_id = _hit_payload(hit)["item_id"]
        if item_id not in best or _hit_score(hit) > _hit_score(best[item_id]):
            best[item_id] = hit
    return sorted(best.values(), key=_hit_score, reverse=True)


def _hit_payload(hit):
    return hit.payload if hasattr(hit, "payload") else hit["payload"]


def _hit_score(hit):
    return hit.score if hasattr(hit, "score") else hit["score"]
