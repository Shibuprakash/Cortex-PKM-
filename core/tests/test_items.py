"""items.py — the read/edit side used by the Library grid and item pages.

Most tests only need PostgreSQL. The delete test also needs Qdrant (it removes
vectors), so it uses the throwaway 'cortex_items_test' collection + a fake
encode, exactly like the dual-write / ingestion tests.
"""
import pytest
from django.conf import settings

from core import qdrant
from core.models import KnowledgeItem
from core.services import embedding, items


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make(source_type="note", title="t", tags=None, access_count=0):
    """Create one row directly (no vectors) — enough for the read-side tests."""
    return KnowledgeItem.objects.create(
        source_type=source_type,
        title=title,
        combined_text="some text",
        summary="a summary",
        tags=tags or [],
        access_count=access_count,
    )


# ── to_card: only the light fields ───────────────────────────────────────────

@pytest.mark.django_db
def test_to_card_has_only_card_fields():
    item = _make(tags=["x"])
    card = items.to_card(item)

    assert set(card.keys()) == {
        "id", "thumbnail_path", "title", "source_type", "summary", "tags", "created_at",
    }
    # Heavy body fields must NOT leak into a card.
    assert "raw_text" not in card
    assert "image_description" not in card


# ── list: filter + sort ──────────────────────────────────────────────────────

@pytest.mark.django_db
def test_list_filters_by_source_type():
    _make(source_type="note")
    _make(source_type="pdf")
    _make(source_type="pdf")

    all_cards = items.list()
    pdf_cards = items.list(source_type="pdf")

    assert len(all_cards) == 3
    assert len(pdf_cards) == 2
    assert all(c["source_type"] == "pdf" for c in pdf_cards)


@pytest.mark.django_db
def test_list_sorts_by_most_accessed():
    _make(title="cold", access_count=1)
    _make(title="hot", access_count=99)

    cards = items.list(sort="most_accessed")
    assert cards[0]["title"] == "hot"   # highest access_count first


@pytest.mark.django_db
def test_list_unknown_sort_falls_back_to_newest():
    old = _make(title="old")
    new = _make(title="new")

    cards = items.list(sort="banana")   # not a real option
    assert cards[0]["id"] == new.id     # newest first


# ── get: loads the item and counts the open ──────────────────────────────────

@pytest.mark.django_db
def test_get_increments_access_count():
    item = _make(access_count=0)

    got = items.get(item.id)
    assert got.access_count == 1        # the returned object shows the new count

    item.refresh_from_db()
    assert item.access_count == 1       # and it was saved


@pytest.mark.django_db
def test_get_missing_returns_none():
    assert items.get(999999) is None


# ── update_tags: PostgreSQL only, normalised, no combined_text change ─────────

@pytest.mark.django_db
def test_update_tags_normalises_and_does_not_touch_combined_text():
    item = _make(tags=["old"])
    original_combined = item.combined_text

    updated = items.update_tags(item.id, ["  RAG ", "rag", "Vectors"])
    # Lowercased + de-duplicated by _normalize_tags.
    assert updated.tags == ["rag", "vectors"]
    # Tag edits are a metadata fix — combined_text (the embedded string) is left
    # untouched, i.e. no re-embed is implied.
    assert updated.combined_text == original_combined


# ── all_tags: distinct across every row ──────────────────────────────────────

@pytest.mark.django_db
def test_all_tags_distinct_and_sorted():
    _make(tags=["b", "a"])
    _make(tags=["a", "c"])

    assert items.all_tags() == ["a", "b", "c"]


# ── delete: removes from BOTH stores ─────────────────────────────────────────

@pytest.fixture
def test_collection(monkeypatch):
    name = "cortex_items_test"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    monkeypatch.setattr(embedding, "encode", lambda text: [0.1] * settings.EMBEDDING_DIM)
    client = qdrant.get_client()
    _drop(client, name)
    qdrant.bootstrap()
    yield client, name
    _drop(client, name)


def _drop(client, name):
    try:
        client.delete_collection(name)
    except Exception:
        pass


def _count_points(client, name, item_id):
    from qdrant_client.models import FieldCondition, Filter, MatchValue
    flt = Filter(must=[FieldCondition(key="item_id", match=MatchValue(value=item_id))])
    return client.count(name, count_filter=flt, exact=True).count


@pytest.mark.django_db
def test_delete_removes_row_and_vectors(test_collection):
    client, name = test_collection
    # Write a real item (row + 1 vector), then delete it.
    item = embedding.write_item({
        "source_type": "note", "title": "bye", "combined_text": "delete me",
    })
    assert _count_points(client, name, item.id) == 1

    assert items.delete(item.id) is True
    assert KnowledgeItem.objects.filter(pk=item.id).count() == 0   # gone from PG
    assert _count_points(client, name, item.id) == 0              # gone from Qdrant


@pytest.mark.django_db
def test_delete_missing_returns_false():
    assert items.delete(999999) is False


# ── Library view renders the grid ────────────────────────────────────────────

@pytest.mark.django_db
def test_library_view_lists_and_filters(client):
    _make(source_type="note", title="my note")
    _make(source_type="pdf", title="my pdf")

    page = client.get("/library/")
    assert page.status_code == 200
    assert b"my note" in page.content
    assert b"my pdf" in page.content

    # Filtering by type shows only that type.
    only_pdf = client.get("/library/?source_type=pdf")
    assert b"my pdf" in only_pdf.content
    assert b"my note" not in only_pdf.content
