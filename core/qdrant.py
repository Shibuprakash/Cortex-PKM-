"""
Qdrant access for the vector (semantic) side of storage.

PostgreSQL holds the full record; Qdrant holds only the embedding vector plus
a tiny payload (item_id, source_type, created_at) for filtered search.
"""
from functools import lru_cache

from django.conf import settings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    # One shared client per process (lru_cache = lazy singleton).
    return QdrantClient(url=settings.QDRANT_URL)


def bootstrap() -> None:
    # Create the vector collection once if it doesn't exist. Idempotent, so it's
    # safe to call on every startup / health check.
    client = get_client()
    existing = {c.name for c in client.get_collections().collections}
    if settings.QDRANT_COLLECTION not in existing:
        client.create_collection(
            collection_name=settings.QDRANT_COLLECTION,
            # 384-dim cosine space — matches all-MiniLM-L6-v2.
            vectors_config=VectorParams(
                size=settings.EMBEDDING_DIM, distance=Distance.COSINE
            ),
        )


def collection_exists() -> bool:
    client = get_client()
    return settings.QDRANT_COLLECTION in {
        c.name for c in client.get_collections().collections
    }
