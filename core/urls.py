"""Cortex page + endpoint routes. Grows one entry per feature phase."""
from django.urls import path

from core import views

urlpatterns = [
    path("", views.home, name="home"),
    path("health/", views.health, name="health"),
    # Phase 4+: ingest/, library/, items/<id>/, ask/, graph/, settings/
]
