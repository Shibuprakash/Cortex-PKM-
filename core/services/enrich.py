"""
enrich.py — Cortex Ingestion Pipeline (step 2)

Runs AFTER extraction.py. Two jobs:
  1. summary_and_tags() — fill the summary + 8-10 tags.
       • image → reuse what Gemini already returned (workflow §9 image lane)
       • pdf/url/note → ONE local Ollama call over the extracted text (text lane)
  2. build_combined_text() — assemble the single string that gets embedded,
       following the per-type recipes in workflow §5 exactly.

Input/output are the same model-shaped dict extraction.py produces, so the
whole pipeline passes one dict around with no field renaming.
"""
import json
import requests
from django.conf import settings

# Cap how much body text we send to Ollama for summarising/tagging. The model's
# time grows with how much text it has to read, so we send only the opening
# chunk — enough for the gist, not the whole document. Lower = faster ingest,
# higher = the summary sees more of a long document. 3000 chars ≈ the first
# ~500 words, which is plenty for a 2-3 sentence summary + tags.
TEXT_CHAR_LIMIT = 3000

# Prompt for the text lane. `format=json` (below) forces valid JSON output,
# but we still spell out the shape so the model fills it correctly.
_OLLAMA_PROMPT = """You are tagging and summarising an item for a personal knowledge base.
Return ONLY a JSON object of the form:
{"summary": "<2-3 sentence summary>", "tags": ["<8 to 10 lowercase keyword tags>"]}

Rules:
- summary: 2-3 plain, specific sentences.
- tags: 8-10 short lowercase keywords, no punctuation, no duplicates.

CONTENT:
"""


# ── Summary + tags ──────────────────────────────────────────────────────────

def summary_and_tags(fields: dict, source_type: str) -> dict:
    """Return {"summary", "tags"} for an item. Images reuse Gemini's output;
    text types get one Ollama call."""
    if source_type in ("image", "annotated_image"):
        # Gemini already produced these during extraction — don't call the LLM.
        return {"summary": fields.get("summary", ""),
                "tags": _normalize_tags(fields.get("tags", []))}
    return _ollama_summary_and_tags(_text_for_llm(fields))


def _text_for_llm(fields: dict) -> str:
    # Give the model the title + user note as context, then the (capped) body.
    parts = []
    if fields.get("title"):
        parts.append(f"Title: {fields['title']}")
    if fields.get("user_notes"):
        parts.append(f"User note: {fields['user_notes']}")
    parts.append(fields.get("raw_text", "")[:TEXT_CHAR_LIMIT])
    return "\n\n".join(parts)


def _ollama_summary_and_tags(text: str) -> dict:
    try:
        resp = requests.post(
            f"{settings.OLLAMA_URL}/api/generate",
            json={
                "model": settings.OLLAMA_MODEL,
                "prompt": _OLLAMA_PROMPT + text,
                "stream": False,
                "format": "json",  # Ollama guarantees valid JSON in `response`
            },
            timeout=120,
        )
        resp.raise_for_status()
        parsed = json.loads(resp.json()["response"])
        return {"summary": (parsed.get("summary") or "").strip(),
                "tags": _normalize_tags(parsed.get("tags", []))}
    except Exception as e:
        # Never crash ingestion — the user can fill these in at the preview step.
        return {"summary": "", "tags": [], "error": f"tag/summary failed: {e}"}


def _normalize_tags(tags) -> list:
    # Lowercase, strip, drop blanks/dupes, cap at 10 (workflow says 8-10).
    seen, out = set(), []
    for t in tags or []:
        t = str(t).strip().lower()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out[:10]


# ── combined_text (workflow §5 recipes) ─────────────────────────────────────

def build_combined_text(item: dict) -> str:
    """Assemble the string that gets embedded, per the §5 recipe for its type."""
    st = item.get("source_type", "")
    if st in ("image", "annotated_image"):
        return _combined_image(item)
    if st == "pdf":
        return _combined_pdf(item)
    if st == "url":
        return _combined_url(item)
    return _combined_note(item)


def _combined_image(item: dict) -> str:
    # Title / Description (image_description already folds in "Text in image:")
    # / My note / Tags.
    lines = []
    if item.get("title"):
        lines.append(f"Title: {item['title']}")
    if item.get("image_description"):
        lines.append(f"Description: {item['image_description']}")
    if item.get("user_notes"):
        lines.append(f"My note: {item['user_notes']}")
    if item.get("tags"):
        lines.append(f"Tags: {', '.join(item['tags'])}")
    return "\n".join(lines).strip()


def _combined_pdf(item: dict) -> str:
    # Title / Summary header, then the body.
    header = []
    if item.get("title"):
        header.append(f"Title: {item['title']}")
    if item.get("summary"):
        header.append(f"Summary: {item['summary']}")
    return _join_header_body("\n".join(header), item.get("raw_text", ""))


def _combined_url(item: dict) -> str:
    # Title / Source / Summary header, then the body.
    header = []
    if item.get("title"):
        header.append(f"Title: {item['title']}")
    if item.get("source_path"):
        header.append(f"Source: {item['source_path']}")
    if item.get("summary"):
        header.append(f"Summary: {item['summary']}")
    return _join_header_body("\n".join(header), item.get("raw_text", ""))


def _combined_note(item: dict) -> str:
    # A note is just its own text (its first line was already lifted into title).
    return (item.get("raw_text") or "").strip()


def _join_header_body(header: str, body: str) -> str:
    # Blank line between the labelled header and the raw body.
    return "\n\n".join(p for p in (header.strip(), body.strip()) if p).strip()
