"""
retrieval.py — the search core (Phase 6a).

Cortex searches the SAME items two different ways and then blends the results:

  1. Dense (semantic) search  — matches by MEANING, using the vector we stored
     in Qdrant for each item's combined_text. "late cut under pressure" can find
     a cricket image even with no shared words.

  2. BM25 (keyword) search    — matches by EXACT WORDS, using PostgreSQL's
     full-text index over the item's search_vector column (title + summary +
     tags + body). Great for proper nouns, rare terms, and tag words.

Each search returns a ranked list of item ids. rrf_fuse() merges those two lists
into one combined ranking, and hybrid_search() turns the top of that into cards.

Only card-level fields are returned (workflow §3, §6): the grid stays light.
"""
from datetime import timedelta

from django.conf import settings
from django.contrib.postgres.search import SearchQuery, SearchRank
from django.db.models import F
from django.utils import timezone

from core import qdrant
from core.models import KnowledgeItem
from core.services import items, llm
from core.services.embedding import collapse_to_parent, encode

# How many candidates each arm fetches before we fuse and trim. Bigger than the
# final top-k so a good item that ranks, say, 8th in one arm still gets a chance.
CANDIDATES_PER_ARM = 20

# "Aggregate" search keeps every item whose meaning is at least this similar to
# the query (cosine, 0..1). It's a recall setting: we want ALL relevant items,
# not just the top few. Lower it to catch more (looser), raise it to be stricter.
AGGREGATE_THRESHOLD = 0.35
AGGREGATE_MAX = 50


# ── Card projection ──────────────────────────────────────────────────────────

def to_card(item):
    """Return only the light card-level fields of an item.

    We reuse items.to_card so the card shape is defined in exactly one place
    (id, thumbnail_path, title, source_type, summary, tags, created_at).
    """
    return items.to_card(item)


# ── Arm 1: dense / semantic search (Qdrant) ──────────────────────────────────

def dense_search(query_text, limit=CANDIDATES_PER_ARM):
    """Return item ids ranked by MEANING similarity to the query.

    We embed the query into a vector and ask Qdrant for the nearest stored
    vectors. A multi-page PDF is stored as several page-vectors, so the same
    item can appear multiple times — collapse_to_parent folds those down to one
    best hit per item (workflow §5).
    """
    query_vector = encode(query_text)

    # query_points = Qdrant's "find nearest vectors" call. We ask for extra
    # points because several may belong to the same PDF (its pages).
    response = qdrant.get_client().query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=query_vector,
        limit=limit * 4,
        with_payload=True,
    )

    best_per_item = collapse_to_parent(response.points)

    # Keep just the item ids, in score order, up to `limit`.
    ranked_ids = []
    for hit in best_per_item[:limit]:
        ranked_ids.append(hit.payload["item_id"])
    return ranked_ids


# ── Arm 2: BM25 / keyword search (PostgreSQL full-text) ──────────────────────

def bm25_search(query_text, limit=CANDIDATES_PER_ARM):
    """Return item ids ranked by KEYWORD match, using PostgreSQL full-text.

    - SearchQuery turns the user's words into a text-search query. "websearch"
      mode is forgiving: it accepts quotes and plain words and never errors on
      odd input.
    - We filter to rows whose search_vector matches, and SearchRank scores how
      well each one matches, so the best keyword matches come first.
    No extra search library is needed — PostgreSQL does this itself.
    """
    search_query = SearchQuery(query_text, search_type="websearch")

    rows = (
        KnowledgeItem.objects
        .filter(search_vector=search_query)                       # only matches
        .annotate(rank=SearchRank(F("search_vector"), search_query))  # score them
        .order_by("-rank")                                        # best first
        .values_list("id", flat=True)[:limit]
    )
    return list(rows)


# ── Fuse the two rankings: Reciprocal Rank Fusion ────────────────────────────

def rrf_fuse(dense_ids, bm25_ids, k=60):
    """Merge two ranked id lists into one combined ranking (RRF).

    Idea: an item's score is based on its POSITION in each list, not on the raw
    (and uncomparable) scores the two systems produce. For each list an item
    appears in, it earns  1 / (k + rank)  — so rank 1 is worth the most, and
    items that rank well in BOTH lists rise to the top. k (~60) softens the gap
    between top ranks. Returns item ids, best combined score first.
    """
    scores = {}

    # Add each list's contribution. rank starts at 1 for the first item.
    for ranked_list in (dense_ids, bm25_ids):
        for position, item_id in enumerate(ranked_list):
            rank = position + 1
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)

    # Sort the ids from highest combined score to lowest.
    fused_ids = sorted(scores.keys(), key=lambda item_id: scores[item_id], reverse=True)
    return fused_ids


# ── Put it together: hybrid search -> cards ──────────────────────────────────

def hybrid_search(query_text, top_k=5):
    """Run both arms, fuse them, and return the top_k items as cards.

    This is the "lookup" strategy (precision): a short, ranked list of the items
    that best match the query, shown as light cards.
    """
    dense_ids = dense_search(query_text)
    bm25_ids = bm25_search(query_text)
    fused_ids = rrf_fuse(dense_ids, bm25_ids)

    top_ids = fused_ids[:top_k]

    # Load the winning rows in one query, then build cards in the fused order.
    items_by_id = KnowledgeItem.objects.in_bulk(top_ids)
    cards = []
    for item_id in top_ids:
        item = items_by_id.get(item_id)
        if item is not None:
            cards.append(to_card(item))
    return cards


# ── Aggregate: every item above a similarity cutoff (recall mode) ────────────

def aggregate_search(query_text, threshold=AGGREGATE_THRESHOLD, max_items=AGGREGATE_MAX):
    """Return cards for ALL items whose meaning is similar enough to the query.

    Unlike hybrid_search (which returns a fixed top few), this uses a similarity
    THRESHOLD so a "summarise everything about X" question gets every relevant
    item. Qdrant's score_threshold does the cutoff for us.
    """
    query_vector = encode(query_text)

    response = qdrant.get_client().query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=query_vector,
        limit=max_items * 4,          # extra room for PDF pages we collapse
        with_payload=True,
        score_threshold=threshold,    # drop anything below the cutoff
    )

    best_per_item = collapse_to_parent(response.points)

    ids = []
    for hit in best_per_item[:max_items]:
        ids.append(hit.payload["item_id"])

    items_by_id = KnowledgeItem.objects.in_bulk(ids)
    cards = []
    for item_id in ids:
        item = items_by_id.get(item_id)
        if item is not None:
            cards.append(to_card(item))
    return cards


# ── Temporal: items saved within a date range ────────────────────────────────

def temporal_search(query_text):
    """Return cards for items saved in the date range named in the question.

    We read the range from simple phrases ("today", "last week", ...). If none
    match, we return everything (newest first) rather than nothing.
    """
    start, end = _parse_date_range(query_text)

    query = KnowledgeItem.objects.all()
    if start is not None:
        query = query.filter(created_at__gte=start)
    if end is not None:
        query = query.filter(created_at__lt=end)
    query = query.order_by("-created_at")

    cards = []
    for item in query:
        cards.append(to_card(item))
    return cards


def _parse_date_range(query_text):
    """Turn a phrase like "last week" into a (start, end) pair of datetimes.

    `end` of None means "up to now". Returns (None, None) if no phrase matches,
    which the caller treats as "all time".
    """
    text = query_text.lower()
    now = timezone.now()
    start_of_today = now.replace(hour=0, minute=0, second=0, microsecond=0)

    if "today" in text:
        return start_of_today, None
    if "yesterday" in text:
        return start_of_today - timedelta(days=1), start_of_today
    if "week" in text:      # "last week", "this week", "past 7 days"...
        return now - timedelta(days=7), None
    if "month" in text:
        return now - timedelta(days=30), None
    if "year" in text:
        return now - timedelta(days=365), None

    return None, None


# ── The public entry point: classify -> route -> results ─────────────────────

# Which categories produce a written LLM answer below the cards. The rest just
# show the ground-truth cards (lookup/temporal) or a tag list (browse).
SYNTHESIS_MODES = {"aggregate", "compare"}


def ask(question):
    """Answer one user question. Returns {mode_badge, cards, answer, tags?}.

    Steps: classify the question, route it to the right search strategy, and —
    for synthesis modes only — add a written answer built from the cards.
    The cards are always the ground truth, shown first in the UI.
    """
    mode = llm.classify(question)

    if mode == "lookup":
        return {"mode_badge": "lookup", "cards": hybrid_search(question), "answer": None}

    if mode == "aggregate":
        cards = aggregate_search(question)
        return {"mode_badge": "aggregate", "cards": cards,
                "answer": llm.synthesize(question, cards)}

    if mode == "count":
        cards = aggregate_search(question)
        return {"mode_badge": "count", "cards": cards,
                "answer": f"You have {len(cards)} matching item(s)."}

    if mode == "temporal":
        return {"mode_badge": "temporal", "cards": temporal_search(question), "answer": None}

    if mode == "browse":
        # No embedding, no LLM — just the distinct tags straight from PostgreSQL.
        return {"mode_badge": "browse", "cards": [], "answer": None,
                "tags": items.all_tags()}

    if mode == "compare":
        # Split into two topics, gather each set, then answer over both.
        topic_a, topic_b = llm.extract_compare_topics(question)
        cards_a = aggregate_search(topic_a)
        cards_b = aggregate_search(topic_b) if topic_b else []
        cards = _dedupe_cards(cards_a + cards_b)
        return {"mode_badge": "compare", "cards": cards,
                "answer": llm.synthesize(question, cards)}

    # Safety net: treat anything unexpected as a plain lookup.
    return {"mode_badge": "lookup", "cards": hybrid_search(question), "answer": None}


def _dedupe_cards(cards):
    """Drop duplicate cards (same id), keeping the first time each one appears."""
    seen = set()
    unique = []
    for card in cards:
        if card["id"] not in seen:
            seen.add(card["id"])
            unique.append(card)
    return unique
