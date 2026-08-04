"""retrieval.ask routing + llm helpers + the /ask/ page (Phase 6b).

These tests mock the LLM and the search arms, so they need NO Docker — we're
checking the ROUTING and the response shape, not the model or the vector store.
A couple of pure helpers (date-range parsing, classify fallback) are tested too.
"""
import pytest

from core.services import items, llm, retrieval


# A tiny fake card the router can hand back (shape mirrors items.to_card).
def _card(item_id, title="t"):
    return {"id": item_id, "thumbnail_path": "", "title": title,
            "source_type": "note", "summary": "s", "tags": [], "created_at": None}


# ── ask(): each category routes to the right strategy ────────────────────────

def test_lookup_returns_cards_no_answer(monkeypatch):
    monkeypatch.setattr(llm, "classify", lambda q: "lookup")
    monkeypatch.setattr(retrieval, "hybrid_search", lambda q: [_card(1)])

    result = retrieval.ask("what was that quote")
    assert result["mode_badge"] == "lookup"
    assert result["answer"] is None
    assert [c["id"] for c in result["cards"]] == [1]


def test_aggregate_returns_cards_plus_answer(monkeypatch):
    monkeypatch.setattr(llm, "classify", lambda q: "aggregate")
    monkeypatch.setattr(retrieval, "aggregate_search", lambda q: [_card(1), _card(2)])
    monkeypatch.setattr(llm, "synthesize", lambda q, cards: "a grounded answer [1]")

    result = retrieval.ask("summarise everything about rag")
    assert result["mode_badge"] == "aggregate"
    assert result["answer"] == "a grounded answer [1]"
    assert len(result["cards"]) == 2


def test_count_answer_has_the_number(monkeypatch):
    monkeypatch.setattr(llm, "classify", lambda q: "count")
    monkeypatch.setattr(retrieval, "aggregate_search", lambda q: [_card(1), _card(2), _card(3)])

    result = retrieval.ask("how many notes on rag")
    assert result["mode_badge"] == "count"
    assert "3" in result["answer"]


def test_temporal_returns_cards_no_answer(monkeypatch):
    monkeypatch.setattr(llm, "classify", lambda q: "temporal")
    monkeypatch.setattr(retrieval, "temporal_search", lambda q: [_card(9)])

    result = retrieval.ask("what did I save last week")
    assert result["mode_badge"] == "temporal"
    assert result["answer"] is None
    assert [c["id"] for c in result["cards"]] == [9]


def test_browse_returns_tags_no_llm(monkeypatch):
    monkeypatch.setattr(llm, "classify", lambda q: "browse")
    monkeypatch.setattr(items, "all_tags", lambda: ["rag", "vectors"])
    # If synthesize were called, this would blow up — proving browse skips it.
    monkeypatch.setattr(llm, "synthesize", lambda *a: (_ for _ in ()).throw(AssertionError))

    result = retrieval.ask("what topics do I have")
    assert result["mode_badge"] == "browse"
    assert result["tags"] == ["rag", "vectors"]
    assert result["cards"] == []
    assert result["answer"] is None


def test_compare_dedupes_and_answers(monkeypatch):
    monkeypatch.setattr(llm, "classify", lambda q: "compare")
    monkeypatch.setattr(llm, "extract_compare_topics", lambda q: ("postgres", "mongodb"))
    # Topic A -> {1,2}, Topic B -> {2,3}; card 2 overlaps and must appear once.
    calls = {"postgres": [_card(1), _card(2)], "mongodb": [_card(2), _card(3)]}
    monkeypatch.setattr(retrieval, "aggregate_search", lambda topic: calls[topic])
    monkeypatch.setattr(llm, "synthesize", lambda q, cards: "comparison")

    result = retrieval.ask("compare postgres vs mongodb")
    assert result["mode_badge"] == "compare"
    assert [c["id"] for c in result["cards"]] == [1, 2, 3]   # deduped, order kept
    assert result["answer"] == "comparison"


# ── llm.classify: rule fast-paths (no model call) ────────────────────────────

def test_rule_paths_skip_the_model(monkeypatch):
    # If the rules fire, the model must NOT be called. Make the LLM path explode
    # so any accidental call fails loudly.
    monkeypatch.setattr(llm, "_ollama_classify",
                        lambda q: (_ for _ in ()).throw(AssertionError("LLM was called")))

    assert llm.classify("compare postgres vs mongodb") == "compare"
    assert llm.classify("how many notes on rag") == "count"
    assert llm.classify("what did I save last week") == "temporal"
    assert llm.classify("what topics do I have saved") == "browse"
    assert llm.classify("summarise everything about painting") == "aggregate"
    assert llm.classify("painting") == "lookup"           # short keyword
    assert llm.classify("raja ravi varma") == "lookup"    # short keyword


# ── llm.classify: model fallback for ambiguous wording ───────────────────────

def test_ambiguous_question_uses_model(monkeypatch):
    # A longer sentence with no rule cues -> the model decides.
    monkeypatch.setattr(llm, "_ollama_json", lambda prompt: {"category": "aggregate"})
    assert llm.classify("tell me about my machine learning articles") == "aggregate"


def test_model_fallback_defaults_to_lookup(monkeypatch):
    # Model down / junk reply on an ambiguous question -> safe "lookup".
    monkeypatch.setattr(llm, "_ollama_json", lambda prompt: {})
    assert llm.classify("tell me about my machine learning articles") == "lookup"


def test_model_browse_without_topic_words_is_downgraded(monkeypatch):
    # Guardrail: model says browse, but the question isn't a topics/tags question.
    monkeypatch.setattr(llm, "_ollama_json", lambda prompt: {"category": "browse"})
    assert llm.classify("tell me about my saved articles") == "lookup"


# ── llm.synthesize: empty sources need no model call ─────────────────────────

def test_synthesize_empty_cards_short_circuits(monkeypatch):
    # No cards -> a plain message, and Ollama is never called.
    monkeypatch.setattr(llm, "_ollama_text", lambda p: (_ for _ in ()).throw(AssertionError))
    assert "couldn't find" in llm.synthesize("q", [])


# ── _parse_date_range: simple phrases ────────────────────────────────────────

def test_parse_date_range_phrases():
    start, end = retrieval._parse_date_range("what did I save last week")
    assert start is not None and end is None        # a lower bound, up to now

    start, end = retrieval._parse_date_range("notes from yesterday")
    assert start is not None and end is not None     # a bounded day

    start, end = retrieval._parse_date_range("show me everything")
    assert start is None and end is None             # no phrase -> all time


# ── The /ask/ view ───────────────────────────────────────────────────────────

@pytest.mark.django_db
def test_ask_get_shows_form(client):
    page = client.get("/ask/")
    assert page.status_code == 200
    assert b"Ask Cortex" in page.content


@pytest.mark.django_db
def test_ask_post_renders_cards_and_answer(client, monkeypatch):
    monkeypatch.setattr(retrieval, "ask", lambda q: {
        "mode_badge": "aggregate",
        "cards": [_card(1, title="Vectors 101")],
        "answer": "vectors are lists of numbers [1]",
    })

    page = client.post("/ask/", {"question": "summarise vectors"})
    assert page.status_code == 200
    assert b"aggregate" in page.content            # mode badge
    assert b"Vectors 101" in page.content          # ground-truth card
    assert b"vectors are lists of numbers" in page.content  # synthesised answer
