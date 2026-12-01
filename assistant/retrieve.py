"""
Stage 2, step 3: find the chunks most relevant to a question.

Usage (after running index.py):
    python -m assistant.retrieve "How does the payment retry logic work?"
"""
import sys
import threading

import chromadb
from chromadb.errors import NotFoundError

from assistant.index import COLLECTION_NAME, DB_PATH

TOP_K = 5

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
            client = chromadb.PersistentClient(path=DB_PATH)
            try:
                _collection = client.get_collection(COLLECTION_NAME)
            except NotFoundError as error:
                raise IndexNotFoundError(
                    f"No '{COLLECTION_NAME}' collection in {DB_PATH}. Run index.py first."
                ) from error
        return _collection


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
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