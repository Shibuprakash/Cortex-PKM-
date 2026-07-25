"""Register models with Django admin for quick inspection during development."""
from django.contrib import admin

from core.models import Edge, Entity, KnowledgeItem


@admin.register(KnowledgeItem)
class KnowledgeItemAdmin(admin.ModelAdmin):
    list_display = ("id", "source_type", "title", "access_count", "created_at")
    list_filter = ("source_type",)
    search_fields = ("title", "summary", "combined_text")


admin.site.register(Entity)
admin.site.register(Edge)
