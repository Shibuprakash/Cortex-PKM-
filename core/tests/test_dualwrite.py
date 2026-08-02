"""write_item — PostgreSQL row + Qdrant point(s) dual-write.

Integration test: needs the Docker Qdrant + a test PostgreSQL. Only encode() is
mocked (so we don't download the 90 MB model); the write plumbing is real. Uses
a throwaway 'cortex_items_test' collection so dev vectors are never touched.
"""
import pytest
from django.conf import settings
from qdrant_client.models import FieldCondition, Filter, MatchValue

from core import qdrant
from core.models import KnowledgeItem
from core.services import embedding


@pytest.fixture
def test_collection(monkeypatch):
    name = "cortex_items_test"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    # Deterministic fake vector of the right dimension — no torch, no download.
    monkeypatch.setattr(embedding, "encode", lambda text: [0.1] * settings.EMBEDDING_DIM)

    client = qdrant.get_client()
    _drop(client, name)      # clean slate if a previous run left it behind
    qdrant.bootstrap()       # (re)create the 384-dim cosine collection
    yield client, name
    _drop(client, name)      # teardown


def _drop(client, name):
    try:
        client.delete_collection(name)
    except Exception:
        pass


def _points_for(client, name, item_id):
    flt = Filter(must=[FieldCondition(key="item_id", match=MatchValue(value=item_id))])
    return client.count(name, count_filter=flt, exact=True).count


@pytest.mark.django_db
def test_short_item_one_row_one_point(test_collection):
    client, name = test_collection
    item = embedding.write_item({
        "source_type": "note", "title": "t",
        "combined_text": "a short note about vectors", "tags": ["x", "y"],
    })

    assert KnowledgeItem.objects.filter(pk=item.pk).count() == 1
    assert _points_for(client, name, item.id) == 1

    payload = client.scroll(name, limit=1)[0][0].payload
    assert payload["item_id"] == item.id
    assert payload["source_type"] == "note"
    assert payload["chunk_index"] == 0
    assert "created_at" in payload


@pytest.mark.django_db
def test_multipage_pdf_one_row_many_points(test_collection):
    client, name = test_collection
    # A 3-page PDF -> one Qdrant point per page, all under one Postgres row.
    item = embedding.write_item({
        "source_type": "pdf", "title": "Big", "summary": "big doc",
        "combined_text": "page 1\n\npage 2\n\npage 3",
        "pages": ["page 1 text", "page 2 text", "page 3 text"],
        "tags": [],
    })

    # PostgreSQL: still exactly ONE Knowledge Item (pages don't create rows).
    assert KnowledgeItem.objects.filter(pk=item.pk).count() == 1
    # Qdrant: one point per page, all under the same parent item_id.
    assert _points_for(client, name, item.id) == 3


@pytest.mark.django_db
def test_search_vector_is_populated(test_collection):
    item = embedding.write_item({
        "source_type": "note", "title": "RRF",
        "combined_text": "reciprocal rank fusion", "tags": ["fusion"],
    })
    row = KnowledgeItem.objects.get(pk=item.pk)
    assert row.search_vector is not None  # BM25 arm was built


@pytest.mark.django_db
def test_qdrant_failure_rolls_back_the_row(test_collection, monkeypatch):
    # If the vector write fails, the PostgreSQL row must not linger.
    def boom(*a, **k):
        raise RuntimeError("qdrant down")
    monkeypatch.setattr(embedding.qdrant.get_client(), "upsert", boom)

    before = KnowledgeItem.objects.count()
    with pytest.raises(RuntimeError):
        embedding.write_item({"source_type": "note", "combined_text": "x"})
    assert KnowledgeItem.objects.count() == before  # rolled back
