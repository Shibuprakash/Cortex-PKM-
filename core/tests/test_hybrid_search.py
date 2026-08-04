"""retrieval.py — hybrid search core (Phase 6a).

The rrf_fuse tests are pure Python (no DB / Qdrant). The BM25 and hybrid tests
use PostgreSQL; the hybrid one also touches Qdrant, so it uses the throwaway
'cortex_items_test' collection with a fake encode, like the other write tests.
"""
import pytest
from django.conf import settings

from core import qdrant
from core.models import KnowledgeItem
from core.services import embedding, retrieval


# ── rrf_fuse: pure ranking logic (no database needed) ────────────────────────

def test_rrf_item_ranked_high_in_both_lists_wins():
    dense = [1, 2, 3]
    bm25 = [1, 4, 5]
    # Item 1 is rank 1 in both lists, so it must come first overall.
    fused = retrieval.rrf_fuse(dense, bm25)
    assert fused[0] == 1


def test_rrf_includes_items_from_either_list():
    dense = [10, 11]
    bm25 = [20, 21]
    fused = retrieval.rrf_fuse(dense, bm25)
    # Every id from both lists appears exactly once.
    assert set(fused) == {10, 11, 20, 21}
    assert len(fused) == 4


def test_rrf_agreement_beats_single_list_top():
    # Item 2 is only 1st in dense. Item 9 is 2nd in BOTH lists.
    dense = [2, 9]
    bm25 = [7, 9]
    fused = retrieval.rrf_fuse(dense, bm25)
    # 9 appears in both (2nd + 2nd), 2 appears once (1st).
    # scores: 9 = 1/62 + 1/62 = 0.03226 ; 2 = 1/61 = 0.01639 -> 9 wins.
    assert fused[0] == 9


def test_rrf_clear_winner_is_stable_across_k():
    dense = [1, 2, 3]
    bm25 = [1, 2, 3]
    # Item 1 is 1st in both lists, so it stays 1st whatever k is.
    assert retrieval.rrf_fuse(dense, bm25, k=10)[0] == 1
    assert retrieval.rrf_fuse(dense, bm25, k=60)[0] == 1
    assert retrieval.rrf_fuse(dense, bm25, k=1)[0] == 1


# ── to_card: card-shaped results only ────────────────────────────────────────

@pytest.mark.django_db
def test_to_card_is_card_shaped():
    item = KnowledgeItem.objects.create(
        source_type="note", title="t", combined_text="c",
        summary="s", tags=["x"], raw_text="HEAVY BODY TEXT",
    )
    card = retrieval.to_card(item)
    assert set(card.keys()) == {
        "id", "thumbnail_path", "title", "source_type", "summary", "tags", "created_at",
    }
    assert "raw_text" not in card  # heavy field must not leak into a card


# ── BM25 arm over PostgreSQL full-text ───────────────────────────────────────

@pytest.mark.django_db
def test_bm25_finds_keyword_match(test_collection):
    # Uses the test_collection fixture so write_item's encode is mocked (no model
    # download) and its vectors land in the throwaway collection. The BM25 query
    # itself only reads PostgreSQL's full-text index.
    # Two items; only one mentions "transformers".
    a = embedding.write_item({
        "source_type": "note", "title": "Transformers paper",
        "combined_text": "the transformer architecture and attention", "tags": ["nlp"],
    })
    embedding.write_item({
        "source_type": "note", "title": "Cooking",
        "combined_text": "a recipe for bread", "tags": ["food"],
    })

    ids = retrieval.bm25_search("transformers")
    assert a.id in ids
    # The bread note shouldn't match the word "transformers".
    assert len(ids) == 1


# ── Full hybrid search returns cards (integration) ───────────────────────────

@pytest.fixture
def test_collection(monkeypatch):
    name = "cortex_items_test"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    # Fake encode: same vector for everything. Dense ranking becomes arbitrary,
    # but BM25 still ranks by keyword, so the fused result is deterministic
    # enough to assert the matching item is present + results are card-shaped.
    monkeypatch.setattr(embedding, "encode", lambda text: [0.1] * settings.EMBEDDING_DIM)
    monkeypatch.setattr(retrieval, "encode", lambda text: [0.1] * settings.EMBEDDING_DIM)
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
def test_hybrid_search_returns_cards(test_collection):
    match = embedding.write_item({
        "source_type": "note", "title": "Postgres full-text",
        "combined_text": "bm25 ranking with postgres tsvector", "tags": ["search"],
    })
    embedding.write_item({
        "source_type": "note", "title": "Unrelated",
        "combined_text": "a note about gardening", "tags": ["plants"],
    })

    cards = retrieval.hybrid_search("postgres", top_k=5)

    # Results are card-shaped (light) dicts...
    assert all(set(c.keys()) == {
        "id", "thumbnail_path", "title", "source_type", "summary", "tags", "created_at",
    } for c in cards)
    # ...and the keyword-matching item is among them.
    assert match.id in [c["id"] for c in cards]
