"""
Django forms for Cortex.

Right now there's just the "add knowledge" form used by the ingest page. A
Django Form validates and cleans the submitted data for us, and pairs with
{% csrf_token %} in the template for CSRF protection.
"""
from django import forms


class IngestForm(forms.Form):
    """The add-knowledge form: paste a URL / type a note, OR upload a file.

    Both inputs are optional on their own, but clean() below requires at least
    one of them so we always have something to ingest.
    """

    # A URL or a typed note. One text box handles both — detect_type() figures
    # out which it is later from the "http(s)://" prefix.
    source_input = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={
            "rows": 4,
            "placeholder": "Paste a URL, or type a note here...",
        }),
        label="URL or note",
    )

    # A file to upload: a PDF, an image, or a .md/.txt note file.
    upload = forms.FileField(required=False, label="...or upload a file")

    # Optional personal context saved with the item and folded into the search
    # text, e.g. "Great example of a late cut under pressure."
    user_notes = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={
            "rows": 3,
            "placeholder": "Optional: your own note / why you saved this.",
        }),
        label="Your notes",
    )

    def clean(self):
        # Make sure the user gave us SOMETHING — either text or a file.
        cleaned = super().clean()
        text = (cleaned.get("source_input") or "").strip()
        file = cleaned.get("upload")
        if not text and not file:
            raise forms.ValidationError("Enter a URL or note, or upload a file.")
        return cleaned
