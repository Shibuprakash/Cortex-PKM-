"""ingestion.py — the two-phase add-knowledge flow, end to end.

Integration test: needs the Docker Qdrant + a test PostgreSQL. Everything that
would hit the network or a model is mocked:
  - embedding.encode -> a fixed fake vector (no 90 MB model download),
  - the Ollama text lane -> fixed summary + tags,
  - Gemini / Trafilatura -> fake responses.
A throwaway 'cortex_items_test' collection keeps real dev vectors untouched.
"""
import json

import pytest
from django.conf import settings
from PIL import Image

from core import qdrant
from core.models import KnowledgeItem
from core.services import embedding, enrich, extraction, ingestion


# ── Shared setup: test collection + all the mocks ────────────────────────────

@pytest.fixture
def ingest_env(monkeypatch):
    name = "cortex_items_test"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)

    # Fake embedder: one constant 384-dim vector. write_item() calls the copy in
    # `embedding`; ingestion._find_related_ids calls the copy imported into
    # `ingestion` — so we patch both names.
    fake_vector = [0.1] * settings.EMBEDDING_DIM
    monkeypatch.setattr(embedding, "encode", lambda text: fake_vector)
    monkeypatch.setattr(ingestion, "encode", lambda text: fake_vector)

    # Fake the Ollama text lane (pdf/url/note summary + tags).
    def fake_ollama(_text):
        return {"summary": "auto summary", "tags": ["a", "b", "c", "d", "e", "f", "g", "h"]}
    monkeypatch.setattr(enrich, "_ollama_summary_and_tags", fake_ollama)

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


def _mock_gemini(monkeypatch):
    """Make extraction.extract_image return a fixed fake Gemini result."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    gemini_json = json.dumps({
        "description": "a blue square",
        "text_in_image": "HELLO",
        "summary": "An image of a blue square.",
        "tags": ["a", "b", "c", "d", "e", "f", "g", "h"],
    })

    class FakeResp:
        text = gemini_json

    class FakeClient:
        def __init__(self, *a, **k): ...
        models = type("M", (), {"generate_content": lambda self, **k: FakeResp()})()

    monkeypatch.setattr(extraction.genai, "Client", FakeClient)


def _mock_trafilatura(monkeypatch):
    """Make extraction.extract_url return fixed fake article text."""
    monkeypatch.setattr(extraction.trafilatura, "fetch_url", lambda url: "<html>")

    def fake_extract(_downloaded, **kwargs):
        if kwargs.get("output_format") == "json":
            return json.dumps({"title": "Great Article"})
        return "This is the article body about vectors."

    monkeypatch.setattr(extraction.trafilatura, "extract", fake_extract)


# ── Phase 1: extract() returns editable fields and saves NOTHING ─────────────

@pytest.mark.django_db
def test_extract_saves_nothing(ingest_env):
    before = KnowledgeItem.objects.count()
    fields = ingestion.extract("A quick note about RAG systems.")

    assert fields["source_type"] == "note"
    assert fields["summary"] == "auto summary"   # enrich ran
    assert len(fields["tags"]) == 8
    assert KnowledgeItem.objects.count() == before  # nothing persisted yet


# ── Phase 2: confirm() writes to both stores, for each of the four types ─────

@pytest.mark.django_db
def test_confirm_note(ingest_env):
    client, name = ingest_env
    fields = ingestion.extract("Transformers changed NLP.")
    item = ingestion.confirm(fields)

    assert KnowledgeItem.objects.filter(pk=item.pk).count() == 1
    assert _count_points(client, name, item.id) == 1
    assert item.combined_text  # combined_text was built before embedding


@pytest.mark.django_db
def test_confirm_url(ingest_env, monkeypatch):
    client, name = ingest_env
    _mock_trafilatura(monkeypatch)

    fields = ingestion.extract("https://example.com/post")
    assert fields["title"] == "Great Article"

    item = ingestion.confirm(fields)
    assert item.source_type == "url"
    assert _count_points(client, name, item.id) == 1


@pytest.mark.django_db
def test_confirm_image(ingest_env, monkeypatch, tmp_path):
    client, name = ingest_env
    _mock_gemini(monkeypatch)
    img = tmp_path / "pic.png"
    Image.new("RGB", (10, 10), "blue").save(img)

    fields = ingestion.extract(str(img))
    assert fields["source_type"] == "image"
    assert "a blue square" in fields["image_description"]  # from Gemini

    item = ingestion.confirm(fields)
    assert _count_points(client, name, item.id) == 1


@pytest.mark.django_db
def test_confirm_multipage_pdf(ingest_env, tmp_path):
    client, name = ingest_env
    import fitz
    p = tmp_path / "doc.pdf"
    doc = fitz.open()
    for n in range(3):
        doc.new_page().insert_text((72, 72), f"Page {n} about transformers. " * 10)
    doc.save(str(p))
    doc.close()

    fields = ingestion.extract(str(p))
    assert len(fields["pages"]) == 3

    item = ingestion.confirm(fields)
    # One PostgreSQL row, but one Qdrant point PER PAGE.
    assert KnowledgeItem.objects.filter(pk=item.pk).count() == 1
    assert _count_points(client, name, item.id) == 3


@pytest.mark.django_db
def test_related_items_link_two_items(ingest_env):
    # Save one item, then a second — the second should find the first as related.
    first = ingestion.confirm(ingestion.extract("First note about vectors."))
    second = ingestion.confirm(ingestion.extract("Second note about vectors."))

    assert first.id in second.related_items


def _count_points(client, name, item_id):
    from qdrant_client.models import FieldCondition, Filter, MatchValue
    flt = Filter(must=[FieldCondition(key="item_id", match=MatchValue(value=item_id))])
    return client.count(name, count_filter=flt, exact=True).count


# ── View-level round-trip: preview saves nothing, confirm saves + redirects ──

@pytest.mark.django_db
def test_ingest_views_round_trip(ingest_env, client):
    # The add form loads.
    assert client.get("/ingest/").status_code == 200

    # POST the form -> preview page, still nothing saved.
    before = KnowledgeItem.objects.count()
    preview = client.post("/ingest/", {"source_input": "A note about hybrid search."})
    assert preview.status_code == 200
    assert b"Preview" in preview.content
    assert KnowledgeItem.objects.count() == before

    # Confirm -> item is saved and we're redirected to its detail page.
    confirm = client.post("/ingest/confirm/", {
        "title": "Hybrid search",
        "summary": "auto summary",
        "text": "A note about hybrid search.",
        "tags": ["search", "bm25"],
        "user_notes": "keep this",
    })
    assert confirm.status_code == 302
    assert KnowledgeItem.objects.count() == before + 1

    item = KnowledgeItem.objects.latest("id")
    assert confirm["Location"] == f"/items/{item.id}/"
    assert item.tags == ["search", "bm25"]
    assert item.user_notes == "keep this"
