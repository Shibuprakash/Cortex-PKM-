"""
items.py — reading and editing saved Knowledge Items.

This is the "read side" that the Library grid and the item pages use. It keeps
two ideas from the workflow (§3, §6) straight:

  - A CARD is the light projection shown in grids and search results:
        id, thumbnail_path, title, source_type, summary, tags, created_at.
    Heavy fields (raw_text, image_description) are NOT in a card.
  - The FULL record is only loaded when the user opens one item.

Functions here are plain wrappers around the Django ORM, so views stay thin.
"""
from core.models import KnowledgeItem

# The sort options the Library offers, mapped to the ORM ordering they use.
# newest/oldest sort by save time; most_accessed by the opens counter.
SORT_OPTIONS = {
    "newest": "-created_at",
    "oldest": "created_at",
    "most_accessed": "-access_count",
}


# ── Card projection ──────────────────────────────────────────────────────────

def to_card(item):
    """Return only the card-level fields of one item (a plain dict).

    This is what the grid renders — deliberately WITHOUT raw_text /
    image_description, so a list of results stays light and scannable.
    """
    return {
        "id": item.id,
        "thumbnail_path": item.thumbnail_path,
        "title": item.title,
        "source_type": item.source_type,
        "summary": item.summary,
        "tags": item.tags,
        "created_at": item.created_at,
    }


# ── Library listing ──────────────────────────────────────────────────────────

def list(source_type="", sort="newest"):
    """Return a list of item cards for the Library grid.

    - source_type: keep only that type ("" or None = all types).
    - sort: one of SORT_OPTIONS ("newest" / "oldest" / "most_accessed");
      anything unrecognised falls back to newest.
    """
    query = KnowledgeItem.objects.all()

    # Optional filter by source type.
    if source_type:
        query = query.filter(source_type=source_type)

    # Pick the ORM ordering; default to newest if the value is unknown.
    order_by = SORT_OPTIONS.get(sort, SORT_OPTIONS["newest"])
    query = query.order_by(order_by)

    # Turn each row into a light card dict.
    cards = []
    for item in query:
        cards.append(to_card(item))
    return cards


# ── Single item ──────────────────────────────────────────────────────────────

def get(item_id):
    """Load one FULL item and count the open (access_count += 1).

    Returns the KnowledgeItem, or None if there's no such id. The counter is
    what powers the "most accessed" sort in the Library.
    """
    try:
        item = KnowledgeItem.objects.get(pk=item_id)
    except KnowledgeItem.DoesNotExist:
        return None

    # F("access_count") + 1 tells PostgreSQL to increment the column itself,
    # which avoids a read-then-write race if two opens happen at once.
    from django.db.models import F
    KnowledgeItem.objects.filter(pk=item_id).update(access_count=F("access_count") + 1)

    item.refresh_from_db()  # reload so the returned object shows the new count
    return item


# ── Tag editing (PostgreSQL only — NO re-embedding) ──────────────────────────

def update_tags(item_id, tags):
    """Replace an item's tags in PostgreSQL only. Returns the item, or None.

    Editing tags is treated as a cheap metadata fix (workflow §6): we do NOT
    re-embed, even though tags also live inside combined_text. A full re-embed
    only happens via the admin "rebuild index" action.
    """
    try:
        item = KnowledgeItem.objects.get(pk=item_id)
    except KnowledgeItem.DoesNotExist:
        return None

    # Clean the incoming tags the same way ingestion does: lowercase, no blanks,
    # no duplicates. Reusing enrich keeps tag rules in one place.
    from core.services.enrich import _normalize_tags
    item.tags = _normalize_tags(tags)
    item.save(update_fields=["tags"])
    return item


# ── Notes editing (PostgreSQL only — like tags, no re-embed) ─────────────────

def update_notes(item_id, notes):
    """Replace an item's user_notes in PostgreSQL only. Returns the item or None.

    Same idea as update_tags: editing the personal note is a cheap metadata fix,
    so we don't rebuild combined_text or re-embed here.
    """
    try:
        item = KnowledgeItem.objects.get(pk=item_id)
    except KnowledgeItem.DoesNotExist:
        return None

    item.user_notes = (notes or "").strip()
    item.save(update_fields=["user_notes"])
    return item


# ── Delete (from BOTH stores) ────────────────────────────────────────────────

def delete(item_id):
    """Delete one item from PostgreSQL AND its vector(s) from Qdrant.

    Returns True if the item existed and was deleted, False if it wasn't found.
    We remove the vectors first (filtered by item_id) so we never leave orphan
    vectors pointing at a row that's gone.
    """
    try:
        item = KnowledgeItem.objects.get(pk=item_id)
    except KnowledgeItem.DoesNotExist:
        return False

    _delete_vectors(item_id)
    item.delete()
    return True


def _delete_vectors(item_id):
    """Remove every Qdrant point whose payload item_id matches (all a PDF's
    pages, or the single point for other types)."""
    from django.conf import settings
    from qdrant_client.models import FilterSelector, Filter, FieldCondition, MatchValue

    from core import qdrant

    # A filter that matches every point carrying this item_id in its payload.
    point_filter = Filter(
        must=[FieldCondition(key="item_id", match=MatchValue(value=item_id))]
    )
    qdrant.get_client().delete(
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=FilterSelector(filter=point_filter),
    )


# ── Distinct tags across the whole base ──────────────────────────────────────

def all_tags():
    """Return the sorted list of every distinct tag used across all items.

    Powers the Library filter and the Browse feature. tags is an array column,
    so we flatten every row's list into one set, then sort it.
    """
    seen = set()
    for row_tags in KnowledgeItem.objects.values_list("tags", flat=True):
        for tag in row_tags:
            seen.add(tag)
    return sorted(seen)
