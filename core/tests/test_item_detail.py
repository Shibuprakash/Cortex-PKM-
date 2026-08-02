"""Item detail pages + the tag / note / delete JSON endpoints (Phase 5b).

The view/endpoint tests use Django's test client (which skips CSRF), so they
need only PostgreSQL. The delete endpoint also clears Qdrant, so that one test
points at the throwaway 'cortex_items_test' collection.
"""
import json

import pytest
from django.conf import settings

from core import qdrant
from core.models import KnowledgeItem
from core.services import embedding


def _make(source_type="note", title="t", **extra):
    return KnowledgeItem.objects.create(
        source_type=source_type, title=title,
        combined_text="c", summary="a summary", **extra,
    )


# ── Which panel renders for which type ───────────────────────────────────────

@pytest.mark.django_db
def test_text_item_uses_text_panel(client):
    item = _make(source_type="pdf", title="My PDF", raw_text="page one text")
    resp = client.get(f"/items/{item.id}/")

    assert resp.status_code == 200
    assert "item_text.html" in [t.name for t in resp.templates]
    assert b"page one text" in resp.content


@pytest.mark.django_db
def test_image_item_uses_image_panel(client):
    item = _make(source_type="image", title="My Pic", image_description="a blue square")
    resp = client.get(f"/items/{item.id}/")

    assert resp.status_code == 200
    assert "item_image.html" in [t.name for t in resp.templates]
    assert b"a blue square" in resp.content


@pytest.mark.django_db
def test_missing_item_is_404(client):
    assert client.get("/items/999999/").status_code == 404


@pytest.mark.django_db
def test_opening_counts_the_access(client):
    item = _make(access_count=0)
    client.get(f"/items/{item.id}/")
    item.refresh_from_db()
    assert item.access_count == 1


# ── Tag endpoint: JSON in, normalised JSON out ───────────────────────────────

@pytest.mark.django_db
def test_tags_endpoint_updates_and_normalises(client):
    item = _make(tags=["old"])
    resp = client.post(
        f"/items/{item.id}/tags/",
        data=json.dumps({"tags": ["  RAG ", "rag", "Vectors"]}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    assert resp.json()["tags"] == ["rag", "vectors"]

    item.refresh_from_db()
    assert item.tags == ["rag", "vectors"]


# ── Notes endpoint ───────────────────────────────────────────────────────────

@pytest.mark.django_db
def test_notes_endpoint_updates(client):
    item = _make()
    resp = client.post(
        f"/items/{item.id}/notes/",
        data=json.dumps({"notes": "  remember this  "}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    assert resp.json()["notes"] == "remember this"

    item.refresh_from_db()
    assert item.user_notes == "remember this"


# ── Delete endpoint: clears both stores ──────────────────────────────────────

@pytest.fixture
def test_collection(monkeypatch):
    name = "cortex_items_test"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    monkeypatch.setattr(embedding, "encode", lambda text: [0.1] * settings.EMBEDDING_DIM)
    client = qdrant.get_client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    qdrant.bootstrap()
    yield
    try:
        client.delete_collection(name)
    except Exception:
        pass


@pytest.mark.django_db
def test_delete_endpoint_removes_item(client, test_collection):
    item = embedding.write_item({"source_type": "note", "title": "bye", "combined_text": "x"})

    resp = client.post(f"/items/{item.id}/delete/", content_type="application/json")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    assert KnowledgeItem.objects.filter(pk=item.id).count() == 0


@pytest.mark.django_db
def test_endpoints_reject_get(client):
    item = _make()
    # These are POST-only; a GET should be a 405.
    assert client.get(f"/items/{item.id}/tags/").status_code == 405
    assert client.get(f"/items/{item.id}/delete/").status_code == 405
