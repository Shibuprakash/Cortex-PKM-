"""
Views for Phase 1: the landing page and a /health/ readiness endpoint.
Feature pages (ingest, library, ask, graph, settings) arrive in later phases.
"""
import requests
from django.conf import settings
from django.db import connection
from django.http import JsonResponse
from django.shortcuts import render

from core import qdrant

# Someone visits '/' → Django renders home.html → sends it to the browser. Nothing else happens yet
def home(request):
    # Landing page — renders the shared base layout for now.
    return render(request, "home.html")


def health(request):
    # Liveness/readiness. Reports each dependency honestly; always HTTP 200 so
    # the frontend can show per-service status (Ollama is optional in dev).
    checks = {
        "postgres": _check_postgres(),
        "qdrant": _check_qdrant(),
        "ollama": _check_ollama(),
    }
    checks["status"] = "ok" if all(checks.values()) else "degraded"
    return JsonResponse(checks)


def _check_postgres() -> bool:
    try:
        with connection.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        return True
    except Exception:
        return False


def _check_qdrant() -> bool:
    try:
        qdrant.get_client().get_collections()  # any successful call = reachable
        return True
    except Exception:
        return False


def _check_ollama() -> bool:
    try:
        # /api/tags is a cheap GET that lists installed models.
        return requests.get(f"{settings.OLLAMA_URL}/api/tags", timeout=2).ok
    except Exception:
        return False
