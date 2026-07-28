"""extraction.py — type detection, dedup, and each extractor (Gemini/net mocked).

Every extractor must return a dict whose keys match the KnowledgeItem model.
"""
import json

from PIL import Image

from core.services import extraction


# ── detect_type / dedup_key ─────────────────────────────────────────────────

def test_detect_type():
    assert extraction.detect_type("https://example.com/a") == "url"
    assert extraction.detect_type("/up/paper.pdf") == "pdf"
    assert extraction.detect_type("/up/shot.png") == "image"
    assert extraction.detect_type("just a typed note") == "note"
    assert extraction.detect_type("http://arxiv.org/pdf/1706.pdf") == "url"  # URL wins


def test_dedup_key_url_normalization():
    # Trailing slash and host casing must not create false duplicates.
    a = extraction.dedup_key("https://Example.com/page/", "url")
    b = extraction.dedup_key("https://example.com/page", "url")
    assert a == b and len(a) == 16


# ── extract_note ────────────────────────────────────────────────────────────

def test_extract_note_typed():
    r = extraction.extract_note("# My RAG Notes\n\nRAG combines retrieval + generation.")
    assert r["source_type"] == "note"
    assert r["title"] == "My RAG Notes"
    assert "RAG combines" in r["raw_text"]


def test_extract_note_from_md_file(tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# Title Line\n\nBody content here.", encoding="utf-8")
    r = extraction.extract(str(f))  # via dispatcher
    assert r["source_type"] == "note"
    assert r["title"] == "Title Line"
    assert "Body content here." in r["raw_text"]
    assert r["source_path"] == str(f)


# ── extract_pdf ─────────────────────────────────────────────────────────────

def test_extract_pdf(tmp_path):
    import fitz
    p = tmp_path / "doc.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Attention is all you need. Transformers. " * 5)
    doc.save(str(p))
    doc.close()

    r = extraction.extract_pdf(str(p))
    assert r["source_type"] == "pdf"
    assert r["source_path"] == str(p)
    assert "Transformers" in r["raw_text"]


# ── extract_url (Trafilatura mocked) ────────────────────────────────────────

def test_extract_url(monkeypatch):
    monkeypatch.setattr(extraction.trafilatura, "fetch_url", lambda url: "<html>")

    def fake_extract(_downloaded, **kwargs):
        if kwargs.get("output_format") == "json":
            return json.dumps({"title": "Great Article"})
        return "This is the article body."

    monkeypatch.setattr(extraction.trafilatura, "extract", fake_extract)

    r = extraction.extract_url("https://example.com/post")
    assert r["source_type"] == "url"
    assert r["source_path"] == "https://example.com/post"
    assert r["raw_text"] == "This is the article body."
    assert r["title"] == "Great Article"


# ── extract_image (Gemini mocked) ───────────────────────────────────────────

def test_extract_image(monkeypatch, tmp_path):
    img = tmp_path / "pic.png"
    Image.new("RGB", (10, 10), "blue").save(img)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    gemini_json = json.dumps({
        "description": "a blue square",
        "text_in_image": "ODI",
        "summary": "An image of a blue square.",
        "tags": ["a", "b", "c", "d", "e", "f", "g", "h"],  # 8
    })

    class FakeResp:
        text = gemini_json

    class FakeClient:
        def __init__(self, *a, **k): ...
        models = type("M", (), {"generate_content": lambda self, **k: FakeResp()})()

    monkeypatch.setattr(extraction.genai, "Client", FakeClient)

    r = extraction.extract_image(str(img))
    assert r["source_type"] == "image"
    assert r["source_path"] == str(img) and r["thumbnail_path"] == str(img)
    assert 8 <= len(r["tags"]) <= 10
    # description + in-image text merged into the single image_description field
    assert "a blue square" in r["image_description"]
    assert "Text in image: ODI" in r["image_description"]
    assert r["raw_text"] == ""  # images carry no raw_text


def test_extract_image_without_key_degrades(monkeypatch, tmp_path):
    img = tmp_path / "pic.png"
    Image.new("RGB", (10, 10), "red").save(img)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    r = extraction.extract_image(str(img))
    assert r["source_type"] == "image"
    assert r["tags"] == []                      # no crash, empty result
    assert "GEMINI_API_KEY" in r["image_description"]


# ── model-shape guarantee ───────────────────────────────────────────────────

def test_result_keys_are_all_model_fields():
    from core.models import KnowledgeItem
    model_fields = {f.name for f in KnowledgeItem._meta.get_fields()}
    r = extraction.extract("a plain typed note")
    assert set(r.keys()) <= model_fields  # zero mapping needed downstream
