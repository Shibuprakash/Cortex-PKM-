"""
Embedding service — turns text into a 384-dim vector with all-MiniLM-L6-v2.

Runs locally via sentence-transformers, fully independent of Ollama/Gemini, so
the embedding space stays stable no matter which chat backend is selected.
"""
from functools import lru_cache

from django.conf import settings


@lru_cache(maxsize=1)
def get_embedder():
    # Lazy singleton: the ~90 MB model loads on first use and is cached for the
    # life of the process. The import is inside the function so management
    # commands that never embed (migrate, makemigrations) don't pay for it.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.EMBEDDING_MODEL)


def encode(text: str) -> list[float]:
    # One string -> one normalized 384-dim vector as a plain list (JSON/Qdrant
    # friendly). Normalizing means cosine similarity == dot product downstream.
    vector = get_embedder().encode(text, normalize_embeddings=True)
    return vector.tolist()
