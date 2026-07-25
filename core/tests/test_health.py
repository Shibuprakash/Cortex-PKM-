"""Health endpoint: shape + honest per-dependency reporting."""
import pytest
from django.urls import reverse


@pytest.mark.django_db  # health touches the DB (SELECT 1)
def test_health_returns_all_dependency_keys(client):
    resp = client.get(reverse("health"))
    assert resp.status_code == 200

    body = resp.json()
    # Every dependency is reported, plus an overall status string.
    for key in ("postgres", "qdrant", "ollama", "status"):
        assert key in body

    # The test DB is up during pytest, so Postgres must report healthy.
    assert body["postgres"] is True
    assert body["status"] in ("ok", "degraded")
