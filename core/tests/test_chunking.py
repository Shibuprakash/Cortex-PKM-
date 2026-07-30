"""chunk_if_long + collapse_to_parent — pure text logic, no DB/Qdrant/model."""
from core.services import embedding
from core.services.embedding import (
    CHUNK_TOKENS,
    SINGLE_CHUNK_MAX_TOKENS,
    chunk_if_long,
    collapse_to_parent,
)


def test_short_text_is_one_unchanged_chunk():
    text = "a short note about vectors"
    assert chunk_if_long(text) == [text]


def test_long_text_splits_into_multiple_windows():
    # ~3000 words of paragraphs -> several ~500-word windows.
    paras = [("word " * 200).strip() for _ in range(15)]
    text = "\n\n".join(paras)
    assert embedding._approx_tokens(text) > SINGLE_CHUNK_MAX_TOKENS

    chunks = chunk_if_long(text)
    assert len(chunks) > 1
    # No window blows far past the target size (allow header/overlap slack).
    for c in chunks:
        assert len(c.split()) <= CHUNK_TOKENS + CHUNK_TOKENS  # generous ceiling


def test_header_prepended_to_later_chunks_only():
    header = "Title: Big Doc\nSummary: it is big"
    text = "\n\n".join([("alpha " * 250).strip() for _ in range(10)])
    chunks = chunk_if_long(text, header=header)

    assert len(chunks) > 1
    assert not chunks[0].startswith(header)   # chunk 0 already carried it
    for c in chunks[1:]:
        assert c.startswith(header)           # rest get it re-attached


def test_oversized_single_paragraph_is_hard_split():
    text = "x " * 1600  # one giant paragraph, no blank lines
    chunks = chunk_if_long(text)
    assert len(chunks) > 1


def _hit(item_id, score):
    # Minimal stand-in for a Qdrant ScoredPoint.
    return type("H", (), {"payload": {"item_id": item_id}, "score": score})()


def test_collapse_keeps_best_chunk_per_item_sorted():
    hits = [_hit(1, 0.4), _hit(2, 0.9), _hit(1, 0.7), _hit(2, 0.5)]
    out = collapse_to_parent(hits)

    assert [_hit_id(h) for h in out] == [2, 1]          # unique items, score desc
    assert out[0].score == 0.9 and out[1].score == 0.7  # best chunk per item


def _hit_id(h):
    return h.payload["item_id"]
