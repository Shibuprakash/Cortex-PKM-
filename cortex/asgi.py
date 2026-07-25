"""ASGI entrypoint (async servers). Not required for the local dev server."""
import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "cortex.settings")
application = get_asgi_application()
