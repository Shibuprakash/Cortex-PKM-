"""
ingestion.py — the orchestration layer for adding one Knowledge Item.

This ties together the pieces built in earlier phases into the two-phase,
human-in-the-loop "add knowledge" flow (workflow §4, §5, §11):

  1. extract(input_value, user_notes)
        detect type -> run the right extractor -> auto summary + tags.
        Returns an editable dict. NOTHING is saved yet — the user reviews and
        fixes these fields on the Preview & Edit page first.

  2. confirm(edited_fields)
        build_combined_text -> write_item (PostgreSQL row + Qdrant vectors)
        -> find 5 nearest neighbours -> store their ids in related_items.
        Returns the saved KnowledgeItem.

Splitting the two is deliberate: extraction and auto-tagging are imperfect, so
the user corrects them BEFORE anything is embedded. That keeps the invariant
"what is retrieved = what the user meant to save".
"""
from core.services import enrich, extraction
from core.services.embedding import collapse_to_parent, encode, write_item

# How many related items we precompute and store on each new item.
RELATED_ITEMS_COUNT = 5


# ── Phase 1 of ingestion: extract + enrich (no save) ─────────────────────────

def extract(input_value, user_notes=""):
    """Read one input and return an editable fields dict — WITHOUT saving.

    `input_value` is a file path (pdf/image/note file), a URL, or typed note
    text. `user_notes` is any context the user typed alongside it.

    The returned dict is what the Preview & Edit page shows in editable boxes.
    For a PDF it also carries the transient "pages" list (one string per page);
    that is not a form field, so the view must keep it for the confirm step.
    """
    # Step 1: detect the type and run the matching extractor. extraction.extract
    # already does the detect-then-dispatch, so we just call it.
    fields = extraction.extract(input_value, user_notes=user_notes)

    # Step 2: fill the summary + tags. Images already got these from Gemini
    # during extraction; pdf/url/note get one Ollama call here.
    enriched = enrich.summary_and_tags(fields, fields.get("source_type", ""))
    fields["summary"] = enriched.get("summary", "")
    fields["tags"] = enriched.get("tags", [])

    # If auto-tagging failed (e.g. Ollama is down), pass the message along so the
    # preview page can warn the user. It's a transient key; write_item drops it.
    if enriched.get("error"):
        fields["enrich_error"] = enriched["error"]

    return fields


# ── Phase 2 of ingestion: build combined_text, save, link related ────────────

def confirm(edited_fields):
    """Save the user-approved fields to both stores and return the saved item.

    `edited_fields` is the dict from extract(), with the editable fields
    (title, summary, tags, text, notes) replaced by whatever the user submitted
    on the Preview & Edit page. For a PDF it must still contain "pages".
    """
    # Step 1: build the single string that actually gets embedded (workflow §5).
    edited_fields["combined_text"] = enrich.build_combined_text(edited_fields)

    # Step 2: the dual-write — one PostgreSQL row + one Qdrant point per chunk,
    # sharing the new row's id. (A PDF makes one vector per page here.)
    item = write_item(edited_fields)

    # Step 3: precompute this item's 5 nearest neighbours and remember their ids
    # so the item page can show a "Related items" panel without searching live.
    item.related_items = _find_related_ids(item)
    item.save(update_fields=["related_items"])

    return item


def _find_related_ids(item):
    """Return up to RELATED_ITEMS_COUNT ids of the items most similar to `item`.

    We embed this item's combined_text and ask Qdrant for the closest vectors,
    then collapse page-level hits back to one hit per item and drop the item
    itself. On any error (e.g. Qdrant hiccup) we just return an empty list —
    related items are a nice-to-have, never a reason to fail the save.
    """
    from django.conf import settings
    from core import qdrant

    try:
        query_vector = encode(item.combined_text)

        # query_points = Qdrant's "find nearest vectors" call. We ask for more
        # than we need because some hits will be this item's own pages (a PDF
        # has several) and get filtered out below.
        response = qdrant.get_client().query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=(RELATED_ITEMS_COUNT + 1) * 4,
            with_payload=True,
        )

        # One hit per item, best score first (a PDF returns many page hits).
        best_per_item = collapse_to_parent(response.points)

        related = []
        for hit in best_per_item:
            neighbour_id = hit.payload["item_id"]
            if neighbour_id == item.id:
                continue  # skip the item itself
            related.append(neighbour_id)
            if len(related) >= RELATED_ITEMS_COUNT:
                break
        return related
    except Exception:
        return []
