"""
llm.py — the local Ollama calls used by retrieval (Phase 6b).

Three jobs, all handled by the local Ollama model (no cloud):

  1. classify(question)          -> which of the six question TYPES it is, so
                                    retrieval can pick the right search strategy.
  2. synthesize(question, cards) -> a written answer for "synthesis" questions
                                    (aggregate / compare), built ONLY from the
                                    retrieved cards and citing each item_id.
  3. extract_compare_topics(q)   -> split a "compare A vs B" question into its
                                    two topics.

Everything degrades gracefully: if Ollama is unreachable we fall back to the
safest default (treat the question as a plain "lookup") instead of crashing.
"""
import json

import requests
from django.conf import settings

# The six question types (workflow §6, Step 1). classify() must return one.
CATEGORIES = ["lookup", "aggregate", "temporal", "browse", "compare", "count"]

# Keep prompts/context small so the local model stays fast.
SYNTHESIS_CARD_LIMIT = 12


# ── Low-level Ollama helpers ─────────────────────────────────────────────────

def _ollama_json(prompt):
    """Ask Ollama for a JSON reply and return it as a dict (or {} on failure).

    format="json" makes Ollama return valid JSON in its "response" field, so we
    can json.loads() it safely.
    """
    try:
        resp = requests.post(
            f"{settings.OLLAMA_URL}/api/generate",
            json={
                "model": settings.OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
            },
            timeout=60,
        )
        resp.raise_for_status()
        return json.loads(resp.json()["response"])
    except Exception:
        return {}


def _ollama_text(prompt):
    """Ask Ollama for a plain-text reply and return it as a string ("" on error)."""
    try:
        resp = requests.post(
            f"{settings.OLLAMA_URL}/api/generate",
            json={
                "model": settings.OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        return (resp.json().get("response") or "").strip()
    except Exception:
        return ""


# ── 1. Classify the question ─────────────────────────────────────────────────

_CLASSIFY_PROMPT = """You sort a user's search into ONE category. Most searches are "lookup" —
a word or phrase describing what to find. Only pick another category if the
search clearly matches it.

Categories:
- lookup: find items matching a word or phrase. This is the DEFAULT.
    e.g. "painting", "seizing the day quote", "postgres indexing"
- aggregate: explicitly asks to summarise EVERYTHING about a topic.
    e.g. "summarise everything I saved about dog breeding"
- temporal: mentions WHEN (today, yesterday, last week/month/year).
    e.g. "what did I save last week?"
- browse: asks what TOPICS or TAGS exist overall (a meta question, no specific
    thing). e.g. "what topics do I have saved?", "list my tags"
- compare: compare TWO topics against each other.
    e.g. "compare what I saved on postgres vs mongodb"
- count: asks HOW MANY. e.g. "how many notes do I have on RAG?"

A single word like "painting" is a lookup, NOT browse.

Return ONLY JSON: {"category": "<one of the six>"}

Search: """

# Words that signal a real "browse" (what topics/tags do I have) question. If
# the model says browse without any of these, it's almost certainly a normal
# search, so we treat it as a lookup instead.
_BROWSE_WORDS = ["topic", "tag", "categor", "what do i have", "what have i", "list my"]


def classify(question):
    """Return the question's category (one of CATEGORIES).

    Hybrid, for speed: first try cheap word-rules that settle the obvious cases
    instantly (no model call). Only if the rules are unsure do we pay for one
    Ollama call. On your machine an LLM call is ~15s, so skipping it whenever we
    can makes most searches feel instant.
    """
    # 1) Fast path — obvious patterns need no model.
    guess = _rule_classify(question)
    if guess is not None:
        return guess

    # 2) Ambiguous wording (usually "is this a lookup or an aggregate?") — ask
    #    the model.
    return _ollama_classify(question)


def _rule_classify(question):
    """Guess the category from simple word cues, or None if it's not obvious.

    Order matters: we check the most distinctive cues first. Anything that isn't
    clearly one of these is left for the model (returns None).
    """
    text = question.lower()

    # "compare X vs Y" — two things weighed against each other.
    if "compare" in text or " vs " in text or " versus " in text:
        return "compare"

    # "how many / how much / number of" — asking for a count.
    if "how many" in text or "how much" in text or "number of" in text:
        return "count"

    # Mentions a time window — temporal. (Matches _parse_date_range's phrases.)
    time_words = ["today", "yesterday", "last week", "last month", "last year",
                  "this week", "this month", "this year", "past week", "past month"]
    if any(word in text for word in time_words):
        return "temporal"

    # Asks what topics/tags exist — a browse (meta) question.
    if any(word in text for word in ["what topic", "what tag", "list my tag",
                                     "list my topic", "what categor"]):
        return "browse"

    # Explicitly wants a summary of EVERYTHING on a topic — aggregate.
    if "everything" in text or "summarise all" in text or "summarize all" in text or "overview of" in text:
        return "aggregate"

    # A short bare keyword search ("painting", "raja ravi varma") is a lookup —
    # no need to ask the model for something this simple.
    if len(text.split()) <= 3:
        return "lookup"

    # Not sure from the words alone — let the model decide.
    return None


def _ollama_classify(question):
    """Ask the model to classify, with a safe fallback and the browse guardrail."""
    data = _ollama_json(_CLASSIFY_PROMPT + question)
    category = data.get("category", "")

    if category not in CATEGORIES:
        return "lookup"

    # Guardrail: only allow "browse" for genuine "what topics/tags exist"
    # questions. A plain search must not become a topic list.
    if category == "browse":
        lowered = question.lower()
        if not any(word in lowered for word in _BROWSE_WORDS):
            return "lookup"

    return category


# ── 2. Synthesise an answer from the retrieved cards ─────────────────────────

_SYNTHESIS_PROMPT = """Answer the user's question using ONLY the sources below — do not add outside facts.
After each point, cite the source it came from like [item_id]. If the sources
don't cover it, say so plainly.

Question: {question}

Sources:
{sources}

Answer:"""


def synthesize(question, cards):
    """Write an answer grounded in `cards`, citing each point by [item_id].

    `cards` are the light card dicts from retrieval. We only feed the model the
    id + title + summary of each — enough to answer, cheap to send.
    """
    sources = _format_sources(cards)
    if not sources:
        return "I couldn't find anything saved about that."
    prompt = _SYNTHESIS_PROMPT.format(question=question, sources=sources)
    answer = _ollama_text(prompt)
    return answer or "I couldn't generate an answer, but the matching items are shown above."


def _format_sources(cards):
    """Turn cards into a short numbered source list the model can cite from."""
    lines = []
    for card in cards[:SYNTHESIS_CARD_LIMIT]:
        title = card.get("title") or "Untitled"
        summary = card.get("summary") or ""
        lines.append(f"[{card['id']}] {title}: {summary}")
    return "\n".join(lines)


# ── 3. Split a compare question into two topics ──────────────────────────────

_COMPARE_PROMPT = """The user wants to compare two topics. Extract them.
Return ONLY JSON: {"topic_a": "<first topic>", "topic_b": "<second topic>"}

Question: """


def extract_compare_topics(question):
    """Return (topic_a, topic_b) for a compare question, or (question, "") if we
    can't split it (so the caller can still do something sensible)."""
    data = _ollama_json(_COMPARE_PROMPT + question)
    topic_a = (data.get("topic_a") or "").strip()
    topic_b = (data.get("topic_b") or "").strip()
    if topic_a and topic_b:
        return topic_a, topic_b
    return question, ""
