"""
The Knowledge Item — the single unit the whole system revolves around.
One captured thing (PDF / URL / image / note) = one row here = one embedding
in Qdrant, joined by this row's `id`.
"""
from django.contrib.postgres.fields import ArrayField
from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.search import SearchVectorField
from django.db import models


class KnowledgeItem(models.Model):
    class SourceType(models.TextChoices):
        PDF = "pdf"
        DOCX = "docx"
        URL = "url"
        IMAGE = "image"
        ANNOTATED_IMAGE = "annotated_image"
        NOTE = "note"

    # `id` (BigAutoField) is added automatically — it's the item_id shared with Qdrant.
    source_type = models.CharField(max_length=20, choices=SourceType.choices)
    source_path = models.TextField(blank=True, default="")        # file path / URL — dedup + "open original"
    title = models.TextField(blank=True, default="")              # display title (card + preview header)
    thumbnail_path = models.TextField(blank=True, default="")     # cached image/cover for the card grid
    raw_text = models.TextField(blank=True, default="")           # extracted PDF/URL body (empty for images/notes)
    image_description = models.TextField(blank=True, default="")  # Gemini visual description incl. in-image text
    user_notes = models.TextField(blank=True, default="")         # personal note typed alongside the item
    combined_text = models.TextField(blank=True, default="")      # the merged string actually embedded
    summary = models.TextField(blank=True, default="")            # 2-3 sentence TLDR (shown as preview)
    tags = ArrayField(                                            # 8-10 auto tags, user-editable chips
        models.CharField(max_length=64), default=list, blank=True
    )
    related_items = models.JSONField(default=list, blank=True)    # precomputed 5 nearest-neighbour ids
    access_count = models.IntegerField(default=0)                 # opens counter — powers "most accessed"
    created_at = models.DateTimeField(auto_now_add=True)          # save time — temporal + newest/oldest sort

    # Full-text vector over title+summary+tags+combined_text. This is the BM25
    # arm of hybrid search (ranked with SearchRank). Populated on write; the
    # GIN index below keeps lookups fast.
    search_vector = SearchVectorField(null=True, blank=True)

    class Meta:
        indexes = [
            GinIndex(fields=["search_vector"], name="ki_search_gin"),
            models.Index(fields=["source_type"]),
            models.Index(fields=["-created_at"]),
        ]

    def __str__(self):
        return f"[{self.source_type}] {self.title or self.pk}"


# --- [OPTIONAL / STRETCH] Entity graph (workflow §7b) -----------------------
# Kept minimal; only populated if the entity-extraction pass is enabled.
class Entity(models.Model):
    name = models.CharField(max_length=255)
    type = models.CharField(max_length=64, blank=True, default="")

    class Meta:
        unique_together = [("name", "type")]  # one node per (name, type)

    def __str__(self):
        return f"{self.name} ({self.type})" if self.type else self.name


class Edge(models.Model):
    # A typed relation between two entities, traced back to the item it came from,
    # e.g. ("Robin Williams", PORTRAYS, "John Keating") derived from item #42.
    src_entity = models.ForeignKey(Entity, related_name="out_edges", on_delete=models.CASCADE)
    dst_entity = models.ForeignKey(Entity, related_name="in_edges", on_delete=models.CASCADE)
    relation = models.CharField(max_length=128)
    item = models.ForeignKey(KnowledgeItem, related_name="edges", on_delete=models.CASCADE)

    def __str__(self):
        return f"{self.src_entity} -{self.relation}-> {self.dst_entity}"
