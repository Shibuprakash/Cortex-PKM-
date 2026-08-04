"""
Views for the Cortex pages.

Phase 1 added the landing page + /health/. Phase 4 adds the two-phase
ingestion flow: /ingest/ (form -> Preview & Edit) and /ingest/confirm/ (save),
plus a minimal item detail page so the post-save redirect has somewhere to land
(Phase 5 replaces it with the full image/text preview panels).
"""
import json
import os

import requests
from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.db import connection
from django.http import Http404, JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from core import qdrant
from core.forms import IngestForm
from core.models import KnowledgeItem
from core.services import ingestion, items, retrieval

# The session key under which we stash the extracted-but-not-yet-saved fields
# between the /ingest/ (preview) and /ingest/confirm/ (save) requests. Keeping
# the whole dict here is what carries the transient PDF "pages" list across the
# round-trip (it isn't an editable form field).
INGEST_SESSION_KEY = "ingest_pending"


# Someone visits '/' → Django renders home.html → sends it to the browser. Nothing else happens yet
def home(request):
    # Landing page — renders the shared base layout for now.
    return render(request, "home.html")


# ── Ingestion: step 1 — form -> extract -> Preview & Edit ────────────────────

def ingest(request):
    """GET shows the add-knowledge form; POST extracts and shows the preview.

    Nothing is saved here. On POST we work out the input (uploaded file or typed
    text), run the extract+enrich pipeline, stash the result in the session, and
    render the editable Preview page.
    """
    if request.method == "POST":
        form = IngestForm(request.POST, request.FILES)
        if form.is_valid():
            # Decide what to feed the pipeline: a saved upload path, or the text.
            upload = form.cleaned_data.get("upload")
            if upload:
                input_value = _save_upload(upload)
            else:
                input_value = form.cleaned_data["source_input"].strip()

            user_notes = form.cleaned_data.get("user_notes", "").strip()

            # Run detect -> extract -> auto summary/tags (still no save).
            fields = ingestion.extract(input_value, user_notes=user_notes)

            # Stash the full dict (incl. the transient "pages" list) for confirm.
            request.session[INGEST_SESSION_KEY] = fields

            return render(request, "ingest_preview.html", {
                "fields": fields,
                "thumb_url": _media_url(fields.get("thumbnail_path", "")),
            })
    else:
        form = IngestForm()

    return render(request, "ingest.html", {"form": form})


def _save_upload(uploaded_file):
    """Save an uploaded file under MEDIA_ROOT/uploads and return its full path.

    We hand extraction.py a real path on disk; it doesn't work with in-memory
    uploads. FileSystemStorage auto-renames on name clashes so uploads never
    overwrite each other.
    """
    uploads_dir = os.path.join(settings.MEDIA_ROOT, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    storage = FileSystemStorage(location=uploads_dir)
    saved_name = storage.save(uploaded_file.name, uploaded_file)
    return storage.path(saved_name)


# ── Ingestion: step 2 — apply the user's edits and save ──────────────────────

def ingest_confirm(request):
    """POST only: merge the user's edits onto the stashed fields, then save.

    The editable fields come from the Preview form; everything else (source_type,
    source_path, thumbnail_path, and the PDF "pages" list) is read back from the
    session so it survives the round-trip.
    """
    if request.method != "POST":
        return redirect("ingest")

    fields = request.session.get(INGEST_SESSION_KEY)
    if not fields:
        # Session expired or user jumped straight here — start over.
        return redirect("ingest")

    # Overwrite the editable fields with what the user submitted on the preview.
    fields["title"] = request.POST.get("title", "").strip()
    fields["summary"] = request.POST.get("summary", "").strip()
    fields["user_notes"] = request.POST.get("user_notes", "").strip()
    fields["tags"] = request.POST.getlist("tags")  # one value per tag input

    # The single "text" box maps to a different model field per type: images
    # have no raw_text (their content lives in image_description).
    edited_text = request.POST.get("text", "").strip()
    if fields.get("source_type") in ("image", "annotated_image"):
        fields["image_description"] = edited_text
    else:
        fields["raw_text"] = edited_text

    # build_combined_text -> dual-write -> precompute related items.
    item = ingestion.confirm(fields)

    # We're done with the stashed data — clear it so a refresh can't re-save.
    request.session.pop(INGEST_SESSION_KEY, None)

    return redirect("item_detail", item_id=item.id)


# ── Library grid (Phase 5a) ──────────────────────────────────────────────────

def library(request):
    """Show all saved items as a responsive card grid, with filter + sort.

    Reads two optional query params from the URL:
      ?source_type=pdf   → show only that type ("" = all)
      ?sort=newest       → newest / oldest / most_accessed
    """
    source_type = request.GET.get("source_type", "")
    sort = request.GET.get("sort", "newest")

    # items.list() returns light "card" dicts (no heavy body text).
    cards = items.list(source_type=source_type, sort=sort)

    # Attach a browser URL for each image thumbnail (the card stores a disk path).
    for card in cards:
        card["thumb_url"] = _media_url(card["thumbnail_path"])

    return render(request, "library.html", {
        "cards": cards,
        "source_types": KnowledgeItem.SourceType.choices,  # for the filter dropdown
        "sort_options": items.SORT_OPTIONS.keys(),          # for the sort dropdown
        "current_type": source_type,
        "current_sort": sort,
    })


# ── Item detail: full image / text preview panels (Phase 5b) ─────────────────

def item_detail(request, item_id):
    """Show one saved item's full record and count the open (access_count += 1).

    Images get the image panel (picture left, details right); pdf/url/note get
    the text panel (scrollable extracted text, same details column).
    """
    item = items.get(item_id)
    if item is None:
        raise Http404("No such item")

    is_image = item.source_type in ("image", "annotated_image")
    template = "item_image.html" if is_image else "item_text.html"

    links = _item_links(item)
    return render(request, template, {
        "item": item,
        "thumb_url": _media_url(item.thumbnail_path),
        "source_label": links["source_label"],
        "original_url": links["original_url"],
        "download_url": links["download_url"],
    })


def _item_links(item):
    """Work out the 'source' label and the open-original / download URLs.

    - URL items: the source is the web link itself (label = its domain).
    - File items (pdf/image/note file): the source is the uploaded file, served
      from MEDIA — so both open-original and download point at that media URL.
    - Typed notes have no external source, so those links are None.
    """
    source_path = item.source_path or ""

    # A real web link — open it directly, no download.
    if source_path.startswith("http://") or source_path.startswith("https://"):
        from urllib.parse import urlparse
        return {
            "source_label": urlparse(source_path).netloc,
            "original_url": source_path,
            "download_url": None,
        }

    # An uploaded file under MEDIA — link to its media URL for open + download.
    media_url = _media_url(source_path)
    return {
        "source_label": item.source_type,
        "original_url": media_url,
        "download_url": media_url,
    }


# ── Item JSON endpoints: edit tags, edit notes, delete (Phase 5b) ────────────

@require_POST
def item_tags(request, item_id):
    """Replace an item's tags (JSON in, JSON out). PostgreSQL only — no re-embed.

    Body: {"tags": ["a", "b", ...]}. Called from the item page via fetch with
    the X-CSRFToken header.
    """
    payload = json.loads(request.body or "{}")
    item = items.update_tags(item_id, payload.get("tags", []))
    if item is None:
        return JsonResponse({"error": "not found"}, status=404)
    return JsonResponse({"tags": item.tags})


@require_POST
def item_notes(request, item_id):
    """Replace an item's personal note (JSON in, JSON out). PostgreSQL only."""
    payload = json.loads(request.body or "{}")
    item = items.update_notes(item_id, payload.get("notes", ""))
    if item is None:
        return JsonResponse({"error": "not found"}, status=404)
    return JsonResponse({"notes": item.user_notes})


@require_POST
def item_delete(request, item_id):
    """Delete an item from BOTH stores. The page then redirects to the Library."""
    ok = items.delete(item_id)
    if not ok:
        return JsonResponse({"error": "not found"}, status=404)
    return JsonResponse({"ok": True})


# ── Ask Cortex: classify -> route -> cards-first answer (Phase 6b) ────────────

def ask(request):
    """The main search page. GET shows the box; POST runs the question.

    We always show the ground-truth cards first (workflow §6 Step 5). For
    synthesis questions (aggregate/compare/count) an LLM answer appears below.
    """
    result = None
    question = ""

    if request.method == "POST":
        question = request.POST.get("question", "").strip()
        if question:
            # retrieval.ask does the classify + route + (maybe) synthesise.
            result = retrieval.ask(question)
            # Give each card a thumbnail URL, same as the Library grid.
            for card in result["cards"]:
                card["thumb_url"] = _media_url(card["thumbnail_path"])

    return render(request, "ask.html", {"question": question, "result": result})


def _media_url(path):
    """Turn a saved file path under MEDIA_ROOT into a browser URL, or None.

    Uploaded images live under MEDIA_ROOT/uploads/..., but the DB stores the
    full disk path. To show one in an <img>, we swap the MEDIA_ROOT prefix for
    MEDIA_URL. Returns None for anything not under MEDIA_ROOT (e.g. a URL item).
    """
    if not path:
        return None
    media_root = str(settings.MEDIA_ROOT)
    if not path.startswith(media_root):
        return None
    # Strip the MEDIA_ROOT prefix and normalise Windows "\" to URL "/".
    relative = path[len(media_root):].lstrip("\\/").replace("\\", "/")
    return settings.MEDIA_URL + relative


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
