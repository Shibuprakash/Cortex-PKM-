"""KnowledgeItem round-trip: ArrayField + JSONField persist correctly."""
import pytest

from core.models import KnowledgeItem


@pytest.mark.django_db
def test_knowledge_item_round_trip():
    item = KnowledgeItem.objects.create(
        source_type=KnowledgeItem.SourceType.NOTE,
        title="Test note",
        combined_text="a small note about testing",
        summary="A note used in tests.",
        tags=["testing", "django", "cortex"],          # ArrayField
        related_items=[{"id": 2, "score": 0.91}],       # JSONField
    )

    fetched = KnowledgeItem.objects.get(pk=item.pk)
    assert fetched.tags == ["testing", "django", "cortex"]      # list survives
    assert fetched.related_items == [{"id": 2, "score": 0.91}]  # json survives
    assert fetched.access_count == 0                            # default applied
    assert fetched.created_at is not None                       # auto_now_add set


@pytest.mark.django_db
def test_full_text_search_matches():
    # The BM25 arm relies on Postgres full-text — confirm a SearchVector query
    # over combined_text finds the item.
    from django.contrib.postgres.search import SearchQuery, SearchVector

    KnowledgeItem.objects.create(
        source_type=KnowledgeItem.SourceType.NOTE,
        combined_text="reciprocal rank fusion merges two ranked lists",
    )
    hits = (
        KnowledgeItem.objects.annotate(v=SearchVector("combined_text"))
        .filter(v=SearchQuery("fusion"))
    )
    assert hits.count() == 1
