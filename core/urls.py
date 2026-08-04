"""Cortex page + endpoint routes. Grows one entry per feature phase."""
from django.urls import path

from core import views

urlpatterns = [
    path("", views.home, name="home"),
    path("health/", views.health, name="health"),
    # Phase 4 — two-phase ingestion + minimal item detail.
    path("ingest/", views.ingest, name="ingest"),
    path("ingest/confirm/", views.ingest_confirm, name="ingest_confirm"),
    path("items/<int:item_id>/", views.item_detail, name="item_detail"),
    # Phase 5 — library card grid + item detail JSON actions.
    path("library/", views.library, name="library"),
    path("items/<int:item_id>/tags/", views.item_tags, name="item_tags"),
    path("items/<int:item_id>/notes/", views.item_notes, name="item_notes"),
    path("items/<int:item_id>/delete/", views.item_delete, name="item_delete"),
    # Phase 6 — Ask Cortex (classify -> route -> cards-first answer).
    path("ask/", views.ask, name="ask"),
    # Phase 7+: graph/, settings/
]
