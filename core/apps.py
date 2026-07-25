import os
import sys

from django.apps import AppConfig


class CoreConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "core"

    def ready(self):
        # `ready()` fires for EVERY management command (migrate, makemigrations,
        # test, shell, ...). We only want to hit external services and load the
        # ~90 MB embedding model when we're actually serving the app — otherwise
        # `migrate` would need Qdrant/torch just to create tables.
        running_server = "runserver" in sys.argv
        # Under `runserver`, Django spawns a reloader parent + a worker child.
        # RUN_MAIN is only "true" in the worker, so this warms the model once.
        worker_process = os.environ.get("RUN_MAIN") == "true"
        if not (running_server and worker_process):
            return

        # Warm up so the first user request isn't slowed by cold-loading.
        from core import qdrant
        from core.services import embedding

        try:
            qdrant.bootstrap()        # create the vector collection if missing
            embedding.get_embedder()  # load all-MiniLM-L6-v2 into memory
        except Exception as exc:      # never let warm-up crash startup
            print(f"[cortex] startup warm-up skipped: {exc}", file=sys.stderr)
