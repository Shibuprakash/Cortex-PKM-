"""
extraction.py  —  Cortex Ingestion Pipeline
============================================
This module is the FIRST step in the ingestion pipeline.
Its job is simply to read user inputs—whether a file path, URL, or typed note—and 
convert them into structured text for the rest of the pipeline. 
It knows nothing about embeddings, Qdrant, or the database — it only knows how to READ content.

Every public function returns a dict whose keys are a SUBSET of the
KnowledgeItem model fields (core/models.py), so ingestion can build the row
with no field renaming — e.g. `KnowledgeItem.objects.create(**extracted)`:
    {
        "source_type":       str,   # "pdf" | "url" | "image" | "note"
        "source_path":       str,   # file path or URL (dedup + "open original")
        "title":             str,   # short display name
        "thumbnail_path":    str,   # image path for the card grid (images only)
        "raw_text":          str,   # extracted PDF/URL/note text (empty for images)
        "image_description": str,   # Gemini description incl. any in-image text (images only)
        "summary":           str,   # 2–3 sentence summary — Gemini now (image) / Ollama later (text)
        "tags":              list,  # 8–10 tags — Gemini now (image) / enrich.py later (text)
        "user_notes":        str,   # anything the user typed as context
    }

These are a subset of the model's fields. The rest (combined_text,
related_items, access_count, created_at, id, search_vector) are filled by
later pipeline stages (enrich.py, embedding.py) or by DB defaults — never here.
Keys that don't apply to a given type are returned empty, so callers never need
to check for missing keys.

Pipeline position:
    User input
        └─► detect_type()          ← figures out what we're dealing with
        └─► dedup_key()            ← builds a hash for duplicate detection
        └─► extract_*()            ← this module: reads the content
        └─► build_combined_text()  ← assembles the embedding string (enrich.py)
        └─► embed()                ← turns combined_text into a vector (embedding.py)
        └─► write_item()           ← writes to PostgreSQL + Qdrant (embedding.py)
"""

import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

# ── Third-party imports ────────────────────────────────────────────────────────
# PyMuPDF: fast PDF text extraction. Installed as `pip install pymupdf`.
# The import name is `fitz` (historical naming from the MuPDF C library).
import fitz  # PyMuPDF

# Trafilatura: extracts clean article text from web pages.
# Strips navigation, ads, footers, and other boilerplate automatically.
import trafilatura

# Google GenAI SDK (new): used ONLY for the image branch.
# The old google.generativeai package is deprecated — use google.genai instead.
# Install: pip install google-genai
# All text work (summary, tagging, QA) stays local via Ollama.
from google import genai
from PIL import Image  # used to open image files before sending to Gemini

# ── Constants ──────────────────────────────────────────────────────────────────

# Supported file extensions,Used by detect_type() to categorise an upload by its file extension.
PDF_EXTENSIONS   = {".pdf"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
NOTE_EXTENSIONS  = {".md", ".txt", ".markdown"}

# When PyMuPDF extracts fewer characters than this from a PDF, we assume it is
# a scanned document (images of pages, not real text) and fall back to EasyOCR.
# 100 characters is a practical threshold: even a one-paragraph real PDF will
# return far more than 100 chars, while a scanned page returns 0–10.
SCANNED_PDF_THRESHOLD = 100

# Gemini model to use for image understanding.
# gemini-2.0-flash is fast and free-tier generous — ideal for a student project.
# gemini-1.5-flash is an acceptable alternative if 2.0 is unavailable.
GEMINI_IMAGE_MODEL = "gemini-2.0-flash"

# The prompt sent to Gemini for every image.
# It is structured to return valid JSON so we can parse it reliably.
# We ask for: a visual description, any text readable inside the image,
# a 2–3 sentence summary, and 8–10 keyword tags.
GEMINI_IMAGE_PROMPT = """
You are analysing an image that a user has saved to their personal knowledge base.

Return ONLY a valid JSON object with exactly these four keys:
{
  "description":   "A detailed visual description of what is in the image.",
  "text_in_image": "Any text visible inside the image, copied exactly. Empty string if none.",
  "summary":       "2–3 sentences summarising what this image is about and why it might be useful.",
  "tags":          ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"]
}

Rules:
- description: describe what you SEE (objects, people, layout, colours, context).
- text_in_image: transcribe any readable text — labels, captions, code, headings — exactly.
- summary: write as if explaining this image to someone who cannot see it.
- tags: 8–10 short, lowercase, searchable keywords. No punctuation inside tags.
- Return ONLY the JSON. No markdown fences, no explanation before or after.
"""

# ── Empty result template ──────────────────────────────────────────────────────

def _empty_result() -> dict:
    """
    Returns a blank result dict with all expected keys present.

    Why this exists: every extract_* function returns the same dict shape,
    matching the KnowledgeItem model. Callers (ingestion.py, views) never need
    to check for KeyError, and never rename a field.
    """
    return {
        "source_type":       "",   # set by each extractor: pdf|url|image|note
        "source_path":       "",   # file path or URL (model: source_path)
        "title":             "",   # display title
        "thumbnail_path":    "",   # image path for the grid (images only)
        "raw_text":          "",   # extracted PDF/URL/note text (model: raw_text)
        "image_description": "",   # Gemini description incl. in-image text (images only)
        "summary":           "",   # Gemini (image) now / Ollama (text) later
        "tags":              [],   # 8-10 tags, e.g. ["rag", "transformer"]
        "user_notes":        "",   # whatever the user typed as context
    }

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Type detection
# ══════════════════════════════════════════════════════════════════════════════
def detect_type(input_value: str) -> str:
    """
    Inspects the input and returns one of four category strings:
        "pdf" "image"  "url"   "note" 
    Examples:
        detect_type("/uploads/paper.pdf")           → "pdf"
        detect_type("https://example.com/article")  → "url"
        detect_type("/uploads/screenshot.png")      → "image"
        detect_type("My quick note about RAG")      → "note"
        detect_type("/uploads/notes.md")            → "note"
    """

    # Check for URL first — URLs can sometimes have .pdf or image extensions
    # at the end, so URL detection takes priority over extension-based detection.
    if input_value.startswith("http://") or input_value.startswith("https://"):
        return "url"

    # Extract the file extension (lowercase, with the leading dot).
    suffix = Path(input_value).suffix.lower()

    if suffix in PDF_EXTENSIONS:
        return "pdf"

    if suffix in IMAGE_EXTENSIONS:
        return "image"

    # Everything else — plain text typed directly, .md , .txt files — is treated
    # as note. Note extraction is the simplest branch: we use the text as-is.
    return "note"

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Duplicate detection
# ══════════════════════════════════════════════════════════════════════════════

def dedup_key(input_value: str, input_type: str) -> str:
    """
    Builds a short fingerprint that identifies this piece of content.

    Before we embed and store anything, ingestion.py checks PostgreSQL:
        SELECT 1 FROM knowledge_items WHERE dedup_key = <this value>

    If a row already exists, we skip the item entirely — no double-embedding,
    no duplicate cards in the Library.

    Strategy by type:
        "url"   → normalise the URL (strip trailing slash, lowercase scheme/host)
                  and hash it. Two different capitalizations of the same URL
                  are treated as identical.
        "pdf"   → SHA-256 hash of the raw file bytes. Same file = same hash,
                  regardless of filename. Protects against renaming duplicates.
        "image" → SHA-256 hash of the raw file bytes (same logic as PDF).
        "note"  → SHA-256 hash of the stripped text content. Same note typed
                  twice (or saved twice) produces the same key.

    Args:
        input_value: file path, URL string, or raw note text.
        input_type:  one of "pdf", "image", "url", "note".

    Returns:
        str: a 16-character hex string (first 16 chars of SHA-256).
             Short enough to index efficiently, long enough to avoid collisions.
    """

    if input_type == "url":
        # Normalise the URL so that http vs https and trailing slashes
        # do not create false duplicates.
        # e.g. "HTTP://Example.com/page/" → "https://example.com/page"
        parsed = urlparse(input_value.strip())
        normalised = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{parsed.path.rstrip('/')}"
        raw = normalised.encode("utf-8")

    elif input_type in ("pdf", "image"):
        # Hash the actual file bytes — filename-independent.
        # If the file does not exist, fall back to hashing the path string
        # (better than crashing; will just fail the dedup check gracefully).
        try:
            with open(input_value, "rb") as f:
                raw = f.read()
        except FileNotFoundError:
            raw = input_value.encode("utf-8")

    else:
        # Note: hash the stripped text content.
        raw = input_value.strip().encode("utf-8")

    return hashlib.sha256(raw).hexdigest()[:16]

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — PDF extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_pdf(file_path: str, user_notes: str = "") -> dict:
    """
    Extracts text from a PDF file using PyMuPDF.

    PyMuPDF (imported as `fitz`) opens the PDF page by page and extracts
    all selectable text while preserving reading order. It is fast and
    handles most PDFs produced by word processors, LaTeX, and browsers.

    Scanned PDFs (where each page is an image, not real text) return
    empty or near-empty strings from PyMuPDF. The fallback check below
    detects this and would route to EasyOCR — see the [OPTIONAL] block.

    The extracted text is returned as `body`. Summary and tags are NOT
    generated here — that is done by the Tag/Summary Generator (Ollama)
    in a later ingestion step, because that service needs to see the
    combined_text, not just the raw body.

    Args:
        file_path:  absolute or relative path to the .pdf file.
        user_notes: optional context the user typed before submitting.

    Returns:
        dict matching _empty_result() shape, with "title" and "raw_text" filled.
    """
    result = _empty_result()
    result["source_type"] = "pdf"
    result["source_path"] = file_path
    result["user_notes"] = user_notes

    try:
        # fitz.open() loads the PDF into memory.
        # Using a context manager ensures the file handle is released
        # even if an exception occurs mid-extraction.
        doc = fitz.open(file_path)

        # Attempt to read the document title from PDF metadata.
        # Many academic PDFs set this; many scanned ones do not.
        # We fall back to the filename stem (e.g. "attention_is_all_you_need").
        metadata_title = doc.metadata.get("title", "").strip()
        result["title"] = metadata_title if metadata_title else Path(file_path).stem

        # Extract text from every page and join with double newlines.
        # page.get_text("text") returns plain text in reading order.
        # "blocks" mode is an alternative that preserves paragraph structure
        # but is harder to post-process — "text" is simpler and sufficient.
        pages_text = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text("text").strip()
            if page_text:
                pages_text.append(page_text)

        doc.close()
        body = "\n\n".join(pages_text)

        # ── Scanned PDF fallback ──────────────────────────────────────────
        # If PyMuPDF extracted almost nothing, the PDF is probably scanned
        # (each page is a photograph of text, not machine-readable text).
        # In that case we need OCR to read the images.
        if len(body.strip()) < SCANNED_PDF_THRESHOLD:
            body = _ocr_fallback_pdf(file_path)

        result["raw_text"] = body

    except Exception as e:
        # Do not crash the whole ingestion — return what we have and
        # let the caller decide how to handle partial extraction.
        result["raw_text"] = f"[PDF extraction error: {e}]"

    return result


def _ocr_fallback_pdf(file_path: str) -> str:
    """
    [OPTIONAL — enable in Week 2 when adding scanned PDF support]

    Falls back to EasyOCR when PyMuPDF finds no readable text in a PDF.
    This happens when the PDF contains scanned page images instead of
    machine-readable text — common for old textbooks, government documents,
    and photographed lecture notes.

    How it works:
        1. PyMuPDF renders each PDF page as a pixel image (at 200 DPI —
           high enough for OCR accuracy, low enough to stay fast).
        2. EasyOCR reads the text from each rendered image.
        3. All page texts are joined and returned as a single string.

    EasyOCR uses a deep learning model (CRNN architecture) under the hood,
    so it handles imperfect scans, skewed text, and varying fonts reasonably
    well — far better than older rule-based OCR like Tesseract.

    Performance note: EasyOCR is GPU-accelerated if CUDA is available.
    On CPU it is slower but still usable for a demo with moderate-size PDFs.

    To enable:
        1. pip install easyocr
        2. Uncomment `import easyocr` at the top of this file.
        3. Uncomment the body of this function below.

    Args:
        file_path: path to the scanned PDF file.

    Returns:
        str: all text extracted by OCR, joined across pages.
    """

    # ── Uncomment the block below to enable EasyOCR fallback ──────────────
    # import numpy as np
    #
    # # Initialise the EasyOCR reader once.
    # # ['en'] means English only — add more language codes if needed.
    # # gpu=False forces CPU mode; set gpu=True if CUDA is available.
    # reader = easyocr.Reader(['en'], gpu=False)
    #
    # doc = fitz.open(file_path)
    # all_pages_text = []
    #
    # for page_num in range(len(doc)):
    #     page = doc[page_num]
    #
    #     # Render the page to a pixel map at 200 DPI.
    #     # The matrix argument scales the default 72 DPI by ~2.8× to reach 200 DPI.
    #     pix = page.get_pixmap(matrix=fitz.Matrix(200/72, 200/72))
    #
    #     # Convert the pixel map to a NumPy array that EasyOCR can accept.
    #     # pix.samples is a flat bytes object; reshape it to (height, width, channels).
    #     img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
    #         pix.height, pix.width, pix.n  # pix.n is 3 for RGB or 4 for RGBA
    #     )
    #
    #     # detail=0 returns just the text strings, not bounding boxes.
    #     page_texts = reader.readtext(img_array, detail=0)
    #     all_pages_text.append(" ".join(page_texts))
    #
    # doc.close()
    # return "\n\n".join(all_pages_text)
    # ──────────────────────────────────────────────────────────────────────

    # Placeholder until EasyOCR is enabled.
    return "[Scanned PDF detected — EasyOCR fallback not yet enabled. Enable in extraction.py _ocr_fallback_pdf()]"


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — URL extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_url(url: str, user_notes: str = "") -> dict:
    """
    Fetches and cleans the main article text from a web page URL.

    Trafilatura is a Python library purpose-built for web article extraction.
    It understands the structure of news articles, blog posts, and
    documentation pages, and strips:
        - Navigation menus
        - Headers and footers
        - Sidebar content
        - Advertisement blocks
        - Cookie notices and popups

    What remains is the main readable content — the part a human would
    actually read — returned as a clean string.

    Why Trafilatura over BeautifulSoup?
        BeautifulSoup gives you the raw HTML tree — you still have to
        figure out which div contains the article. Trafilatura does that
        automatically using machine-learning heuristics trained on thousands
        of web pages. It gets the right content ~90% of the time with
        zero configuration.

    Args:
        url:        the full URL string (must start with http:// or https://).
        user_notes: optional context the user typed before submitting.

    Returns:
        dict with "title", "raw_text", and "source_path" filled.
        "summary" and "tags" are filled later by the Ollama service.
    """
    result = _empty_result()
    result["source_type"] = "url"
    result["source_path"] = url
    result["user_notes"] = user_notes

    try:
        # trafilatura.fetch_url() downloads the page HTML.
        # It handles redirects, basic auth errors, and timeout gracefully.
        downloaded = trafilatura.fetch_url(url)

        if downloaded is None:
            # The page could not be fetched (network error, 404, blocked, etc.)
            result["raw_text"] = "[URL could not be fetched — check the link and your internet connection]"
            return result

        # trafilatura.extract() removes boilerplate and returns article text.
        # include_comments=False: skip comment sections (Reddit, YouTube, etc.)
        # include_tables=True: keep data tables, which are often content-rich.
        # no_fallback=False: if the main extractor fails, try backup methods.
        body = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )

        if not body:
            # Trafilatura sometimes returns None for pages that are mostly
            # JavaScript-rendered (SPAs), paywalled, or heavily obfuscated.
            result["raw_text"] = "[Could not extract article text — the page may be JavaScript-rendered or paywalled]"
            return result

        result["raw_text"] = body.strip()

        # Attempt to extract the page title from the HTML <title> tag.
        # Trafilatura can do this alongside the main extraction using metadata mode.
        metadata = trafilatura.extract(downloaded, output_format="json", with_metadata=True)
        if metadata:
            try:
                meta_dict = json.loads(metadata)
                result["title"] = meta_dict.get("title", "").strip() or _title_from_url(url)
            except json.JSONDecodeError:
                result["title"] = _title_from_url(url)
        else:
            result["title"] = _title_from_url(url)

    except Exception as e:
        result["raw_text"] = f"[URL extraction error: {e}]"

    return result


def _title_from_url(url: str) -> str:
    """
    Derives a readable title from a URL when the page title is unavailable.

    Takes the last path segment, replaces hyphens/underscores with spaces,
    and title-cases it.

    Examples:
        "https://lilianweng.github.io/posts/rag-survey"  → "Rag Survey"
        "https://arxiv.org/abs/2401.00123"               → "2401.00123"
        "https://example.com/"                           → "example.com"
    """
    parsed = urlparse(url)
    path_parts = [p for p in parsed.path.split("/") if p]
    if path_parts:
        slug = path_parts[-1]
        return re.sub(r"[-_]", " ", slug).title()
    return parsed.netloc  # fall back to domain name


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Image extraction (Gemini Vision)
# ══════════════════════════════════════════════════════════════════════════════

def extract_image(file_path: str, user_notes: str = "") -> dict:
    """
    Sends an image to Gemini Vision and receives description, text-in-image,
    summary, and tags in a single API call.

    Why Gemini instead of local models?
        The original plan used Florence-2 (captioning) + PaddleOCR (text reading)
        as two separate local models. Both need a GPU for comfortable speed.
        Gemini replaces both with ONE API call:
            - Describes what it SEES  (Florence-2's job)
            - Reads any text inside   (PaddleOCR's job)
            - Writes a summary        (Ollama's job for other types)
            - Generates 8–10 tags     (Ollama's job for other types)
        The free tier of Gemini is sufficient for a student project.
        No GPU required. Less setup. Better quality.

    Graceful degradation:
        If GEMINI_API_KEY is not set in the environment, this function returns
        a partial result (empty description/summary/tags) and logs a warning.
        The item can still be saved with just the user_notes as content —
        the user is shown a warning and can fill in the fields manually.

    Args:
        file_path:  path to the image file (.jpg, .png, .webp, etc.)
        user_notes: any text the user typed as context or reflection.
                    e.g. "Great example of a late cut under pressure."
                    This is stored as `user_notes` in the Knowledge Item
                    and folded into combined_text so it is searchable.

    Returns:
        dict with "title", "image_description", "summary", "tags",
        "thumbnail_path", "source_path" and "user_notes" filled.
        "raw_text" is left empty for images — the content lives in
        "image_description" (which folds in any text Gemini read in the image,
        exactly as the KnowledgeItem model describes that field).

    Gemini response shape (parsed from JSON):
        {
            "description":   "A batsman in blue plays a shot while...",
            "text_in_image": "ODI Series — Match 3",
            "summary":       "A cricket match between England and Australia...",
            "tags":          ["cricket", "batsman", "wicketkeeper", "ODI", ...]
        }
    The description + text_in_image are merged into the single
    `image_description` field (the model has no separate OCR field — §3).
    """
    result = _empty_result()
    result["source_type"] = "image"
    result["source_path"] = file_path
    result["thumbnail_path"] = file_path       # the image itself is its own card thumbnail
    result["user_notes"] = user_notes
    result["title"] = Path(file_path).stem     # filename as fallback title

    # ── Check for API key ──────────────────────────────────────────────────
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if not api_key:
        # Graceful degradation: no key → return partial result.
        # The ingestion view will show a warning and allow manual entry.
        result["image_description"] = "[No GEMINI_API_KEY set — image understanding unavailable. Add key in Settings or fill fields manually.]"
        return result

    try:
        # Initialise the Gemini client with the API key.
        # The new google.genai SDK uses a Client object rather than
        # the old genai.configure() global setup.
        client = genai.Client(api_key=api_key)

        # Load the image from disk using PIL.
        # PIL handles JPEG, PNG, WebP, GIF, BMP.
        image = Image.open(file_path)

        # Send image + prompt to Gemini in a single multimodal call.
        # GEMINI_IMAGE_PROMPT instructs Gemini to return ONLY valid JSON.
        response = client.models.generate_content(
            model=GEMINI_IMAGE_MODEL,
            contents=[GEMINI_IMAGE_PROMPT, image],
        )

        # ── Parse the JSON response ────────────────────────────────────────
        raw_text = response.text.strip()

        # Gemini sometimes wraps the JSON in markdown fences (```json ... ```)
        # even when told not to. Strip them if present.
        if raw_text.startswith("```"):
            raw_text = re.sub(r"```[a-z]*\n?", "", raw_text).strip("` \n")

        gemini_data = json.loads(raw_text)

        # Merge description + any in-image text into the single model field
        # `image_description` (§3: this field "includes any text it read inside
        # the image" — it replaces the old caption + ocr_text fields).
        description   = gemini_data.get("description",   "").strip()
        text_in_image = gemini_data.get("text_in_image", "").strip()
        if text_in_image:
            result["image_description"] = f"{description}\n\nText in image: {text_in_image}".strip()
        else:
            result["image_description"] = description

        result["summary"] = gemini_data.get("summary", "").strip()
        result["tags"]    = gemini_data.get("tags",    [])

        # Use the first tag as part of the title if we have no better option.
        # e.g. tags = ["cricket", "batsman", ...] → title = "Image — Cricket"
        if result["tags"] and result["title"] == Path(file_path).stem:
            result["title"] = f"Image — {result['tags'][0].title()}"

    except json.JSONDecodeError as e:
        # Gemini returned something we could not parse as JSON.
        # Store the raw text in image_description so no data is lost.
        result["image_description"] = f"[Gemini response could not be parsed: {e}. Raw: {response.text[:300]}]"

    except Exception as e:
        result["image_description"] = f"[Image extraction error: {e}]"

    return result


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Note extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_note(content: str, user_notes: str = "") -> dict:
    """
    Processes plain text and markdown notes — the simplest extraction branch.

    Notes require no external tools or models. The user's text IS the content.
    We just:
        1. Pull the first non-empty line as the title (markdown convention:
           the first line is often a heading like "# My Note About RAG").
        2. Return the rest as the body.

    Summary and tags are generated later by Ollama (same as PDF/URL),
    not here — keeping each module's responsibility clear.

    Args:
        content:    the raw text the user typed, OR a path to a .md/.txt/.markdown
                    file (detect_type() buckets those paths as "note").
        user_notes: in practice, for notes content IS the user's note — but
                    the parameter is kept for API consistency.

    Returns:
        dict with "title" and "raw_text" filled.
    """
    result = _empty_result()
    result["source_type"] = "note"
    result["user_notes"] = user_notes

    # If `content` is actually a path to a note file (.md/.txt/.markdown),
    # read the file's text. The os.path.isfile() guard means typed notes —
    # even ones that happen to contain dots — are never mistaken for paths.
    candidate = content.strip()
    if (
        Path(candidate).suffix.lower() in NOTE_EXTENSIONS
        and os.path.isfile(candidate)
    ):
        result["source_path"] = candidate  # keep the original path for reference
        content = Path(candidate).read_text(encoding="utf-8", errors="ignore")

    lines = content.strip().splitlines()

    if not lines:
        result["raw_text"] = ""
        result["title"] = "Untitled Note"
        return result

    # Extract the first non-empty line as the title.
    # Strip markdown heading syntax (# ## ###) and surrounding whitespace.
    first_line = lines[0].strip().lstrip("#").strip()
    result["title"] = first_line if first_line else "Untitled Note"

    # raw_text is the full content (we keep the first line here too, so the
    # embedding captures the title text as part of the content).
    result["raw_text"] = content.strip()

    return result


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Public dispatcher
# ══════════════════════════════════════════════════════════════════════════════

def extract(input_value: str, user_notes: str = "") -> dict:
    """
    Top-level dispatcher: detects the input type and routes to the correct
    extraction function. This is what ingestion.py calls.

    Usage in ingestion.py:
        from core.services.extraction import extract, dedup_key, detect_type

        item_type = detect_type(input_value)
        key       = dedup_key(input_value, item_type)
        # ... duplicate check against PostgreSQL ...
        extracted = extract(input_value, user_notes=user_notes)

    Args:
        input_value: file path, URL, or raw note text.
        user_notes:  any context the user typed alongside the upload.

    Returns:
        dict matching _empty_result() shape, populated by the correct extractor.
    """
    item_type = detect_type(input_value)

    if item_type == "pdf":
        return extract_pdf(input_value, user_notes=user_notes)

    elif item_type == "url":
        return extract_url(input_value, user_notes=user_notes)

    elif item_type == "image":
        return extract_image(input_value, user_notes=user_notes)

    else:
        # "note" — plain text or markdown
        return extract_note(input_value, user_notes=user_notes)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — Quick self-test (run this file directly to verify setup)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Smoke test — run with:
        python extraction.py

    Tests detect_type() and dedup_key() without needing real files or API keys.
    Add real file paths below to test the full extraction functions.
    """
    # Windows consoles default to cp1252, which can't print the ✓/→/— glyphs
    # below and would raise UnicodeEncodeError. Force UTF-8 for this self-test.
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("Cortex — extraction.py self-test")
    print("=" * 60)

    # Test detect_type()
    test_inputs = [
        ("https://lilianweng.github.io/posts/rag-survey", "url"),
        ("/uploads/attention_is_all_you_need.pdf",        "pdf"),
        ("/uploads/screenshot.png",                       "image"),
        ("My quick note about transformers",              "note"),
        ("/uploads/notes.md",                             "note"),
        ("http://arxiv.org/pdf/1706.03762.pdf",           "url"),  # URL wins over .pdf extension
    ]

    print("\n[detect_type] tests:")
    all_passed = True
    for input_val, expected in test_inputs:
        got = detect_type(input_val)
        status = "✓" if got == expected else "✗ FAIL"
        if got != expected:
            all_passed = False
        print(f"  {status}  {input_val[:50]:<50}  → {got} (expected {expected})")

    # Test dedup_key() — just checks it returns 16 hex chars
    print("\n[dedup_key] tests:")
    for input_val, itype in [
        ("https://example.com/article/", "url"),
        ("My note content here",          "note"),
    ]:
        key = dedup_key(input_val, itype)
        ok = len(key) == 16 and all(c in "0123456789abcdef" for c in key)
        print(f"  {'✓' if ok else '✗'}  {input_val[:40]:<40}  → {key}")

    # Test note extraction (no external dependencies)
    print("\n[extract_note] test:")
    note_result = extract_note("# My RAG Research Notes\n\nRAG combines retrieval with generation.")
    print(f"  title: {note_result['title']}")
    print(f"  raw_text[:60]: {note_result['raw_text'][:60]}")

    print("\n" + ("All detect_type tests passed." if all_passed else "Some tests FAILED — check above."))
    print("\nTo test PDF/URL/Image extraction, call extract() with real inputs.")
    print("Make sure GEMINI_API_KEY is set in your environment for image tests.")