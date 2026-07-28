"""enrich.py — summary/tags lanes + combined_text recipes (Gemini/Ollama mocked)."""
import json

from core.services import enrich


# ── summary_and_tags ────────────────────────────────────────────────────────

def test_image_lane_reuses_gemini_and_skips_ollama(monkeypatch):
    # For images, Ollama must NOT be called — tags come from Gemini already.
    def boom(*a, **k):
        raise AssertionError("Ollama called for an image")
    monkeypatch.setattr(enrich.requests, "post", boom)

    out = enrich.summary_and_tags(
        {"summary": "Gemini summary.", "tags": ["A", "b", "b", "c"]}, "image"
    )
    assert out["summary"] == "Gemini summary."
    assert out["tags"] == ["a", "b", "c"]  # normalized: lowercased + deduped


def test_text_lane_calls_ollama_and_returns_8_to_10_tags(monkeypatch):
    payload = {
        "summary": "A concise summary.",
        "tags": ["ml", "rag", "vector", "search", "llm",
                 "embedding", "qdrant", "django", "python"],  # 9
    }

    class FakeResp:
        def raise_for_status(self): pass
        def json(self): return {"response": json.dumps(payload)}

    monkeypatch.setattr(enrich.requests, "post", lambda *a, **k: FakeResp())

    out = enrich.summary_and_tags({"title": "ML", "raw_text": "long text"}, "pdf")
    assert out["summary"] == "A concise summary."
    assert 8 <= len(out["tags"]) <= 10


def test_text_lane_degrades_on_error(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("ollama down")
    monkeypatch.setattr(enrich.requests, "post", boom)

    out = enrich.summary_and_tags({"raw_text": "x"}, "note")
    assert out["summary"] == "" and out["tags"] == []  # graceful, no crash


# ── build_combined_text (workflow §5 recipes) ───────────────────────────────

def test_combined_text_image():
    item = {
        "source_type": "image", "title": "Cricket",
        "image_description": "A batsman.\n\nText in image: ODI",
        "user_notes": "late cut", "tags": ["cricket", "odi"],
    }
    ct = enrich.build_combined_text(item)
    assert ct.startswith("Title: Cricket")
    assert "Description: A batsman." in ct
    assert "Text in image: ODI" in ct       # folded in from image_description
    assert "My note: late cut" in ct
    assert "Tags: cricket, odi" in ct


def test_combined_text_pdf():
    ct = enrich.build_combined_text(
        {"source_type": "pdf", "title": "Doc", "summary": "Sum.", "raw_text": "Body text."}
    )
    assert "Title: Doc" in ct and "Summary: Sum." in ct and "Body text." in ct


def test_combined_text_url_includes_source():
    ct = enrich.build_combined_text({
        "source_type": "url", "title": "Post",
        "source_path": "https://e.com/a", "summary": "S.", "raw_text": "B.",
    })
    assert "Source: https://e.com/a" in ct


def test_combined_text_note_is_just_the_text():
    ct = enrich.build_combined_text({"source_type": "note", "raw_text": "just the note text"})
    assert ct == "just the note text"
