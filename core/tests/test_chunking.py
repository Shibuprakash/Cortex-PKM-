"""make_chunks + collapse_to_parent — pure text logic, no DB/Qdrant/model."""
from core.services.embedding import collapse_to_parent, make_chunks


# ── make_chunks ─────────────────────────────────────────────────────────────

def test_note_is_one_chunk():
    item = {"source_type": "note", "combined_text": "a short note about vectors"}
    assert make_chunks(item) == ["a short note about vectors"]


def test_url_is_one_chunk():
    item = {"source_type": "url", "combined_text": "the whole article text"}
    assert make_chunks(item) == ["the whole article text"]


def test_pdf_is_one_chunk_per_page_with_header():
    item = {
        "source_type": "pdf",
        "title": "My Doc",
        "summary": "a summary",
        "pages": ["page one text", "page two text"],
    }
    chunks = make_chunks(item)
    assert len(chunks) == 2                       # one chunk per page
    for chunk in chunks:
        assert chunk.startswith("Title: My Doc")  # header re-attached to each
    assert "page one text" in chunks[0]
    assert "page two text" in chunks[1]


def test_pdf_skips_blank_pages():
    item = {"source_type": "pdf", "title": "D", "pages": ["   ", "real page"]}
    chunks = make_chunks(item)
    assert len(chunks) == 1
    assert "real page" in chunks[0]


def test_pdf_without_pages_falls_back_to_combined_text():
    # e.g. an error path where no page list was produced.
    item = {"source_type": "pdf", "combined_text": "whole doc as one string", "pages": []}
    assert make_chunks(item) == ["whole doc as one string"]


def test_pdf_without_header_uses_page_text_as_is():
    item = {"source_type": "pdf", "pages": ["just the page"]}
    assert make_chunks(item) == ["just the page"]


# ── collapse_to_parent ──────────────────────────────────────────────────────

def _hit(item_id, score):
    # Minimal stand-in for a Qdrant ScoredPoint (has .payload and .score).
    return type("H", (), {"payload": {"item_id": item_id}, "score": score})()


def test_collapse_keeps_best_chunk_per_item_sorted():
    hits = [_hit(1, 0.4), _hit(2, 0.9), _hit(1, 0.7), _hit(2, 0.5)]
    out = collapse_to_parent(hits)

    assert [h.payload["item_id"] for h in out] == [2, 1]  # unique items, score desc
    assert out[0].score == 0.9 and out[1].score == 0.7    # best chunk per item
