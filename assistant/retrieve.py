"""
Stage 2, step 3: find the chunks most relevant to a question.

Usage (after running index.py):
    python -m assistant.retrieve "How does the payment retry logic work?"
"""
import sys
import threading

import chromadb
from chromadb.errors import NotFoundError

from assistant.rag_config import DEFAULT_CONFIG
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


def retrieve(question: str, k: int = DEFAULT_CONFIG.top_k) -> list[dict]:
    """Return the k chunks closest to the question, best match first."""
    collection = get_collection()

    # Chroma embeds the question with the same default model used for indexing.
    results = collection.query(
        query_texts=[question],
        n_results=k,
        include=["metadatas", "distances"],
    )

    # Results are lists of lists (one inner list per query); we sent one query.
    return [
        {**metadata, "distance": distance}
        for metadata, distance in zip(results["metadatas"][0], results["distances"][0])
    ]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('usage: python -m assistant.retrieve "<question>"')

    try:
        chunks = retrieve(sys.argv[1])
    except IndexNotFoundError as error:
        sys.exit(str(error))

    for rank, chunk in enumerate(chunks, 1):
        print(
            f"{rank}. {chunk['distance']:.3f}  {chunk['name']:<28} "
            f"L{chunk['start_line']}-{chunk['end_line']}  {chunk['path']}"
        )