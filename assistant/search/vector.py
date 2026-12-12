"""
Vector (semantic) search: embed the question and return the chunks whose
embeddings are closest. Good at meaning ("how are refunds calculated?"),
weak at exact identifiers ("FRAUD_REVIEW_THRESHOLD_CENTS").
"""
import threading

import chromadb
from chromadb.errors import NotFoundError

from assistant.settings import get_settings

_collection = None
_collection_lock = threading.Lock()


class IndexNotFoundError(RuntimeError):
    """The Chroma collection doesn't exist yet: index.py hasn't been run."""


def get_collection():
    """Open the Chroma collection once and reuse it.

    Creating PersistentClients from several threads at once fails inside
    Chroma, so the first caller opens it under a lock and the rest share it.
    """
    global _collection
    with _collection_lock:
        if _collection is None:
            settings = get_settings()
            client = chromadb.PersistentClient(path=str(settings.chroma_path))
            try:
                _collection = client.get_collection(settings.collection)
            except NotFoundError as error:
                raise IndexNotFoundError(
                    f"No '{settings.collection}' collection in {settings.chroma_path}. "
                    "Run `python -m assistant.index <repo_dir>` first."
                ) from error
        return _collection


def vector_search(question: str, k: int) -> list[dict]:
    """Return the k chunks closest to the question, best match first.

    Each result has the chunk's metadata plus:
      distance  Chroma's raw distance (lower = closer)
      score     1 / (1 + distance), so higher = better like the other searches
    """
    # Chroma embeds the question with the same default model used for indexing.
    results = get_collection().query(
        query_texts=[question],
        n_results=k,
        include=["metadatas", "distances"],
    )

    # Results are lists of lists (one inner list per query); we sent one query.
    return [
        {**metadata, "distance": distance, "score": 1 / (1 + distance)}
        for metadata, distance in zip(results["metadatas"][0], results["distances"][0])
    ]
