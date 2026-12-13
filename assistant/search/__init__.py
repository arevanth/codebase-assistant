"""
Search over the indexed chunks. Callers use retrieve() and pick a strategy;
they don't import the individual search modules.

    vector  semantic similarity (search/vector.py)
    bm25    keyword matching (search/bm25.py)
    hybrid  both, merged with Reciprocal Rank Fusion (search/hybrid.py)
    hybrid_rerank  hybrid shortlist re-scored by a cross-encoder (search/rerank.py)

Every strategy returns chunks best-first, each with the chunk's metadata and
a "score" where higher is better (scores aren't comparable across strategies).
"""
from typing import Literal

from assistant.search.bm25 import bm25_search
from assistant.search.hybrid import hybrid_search
from assistant.search.rerank import hybrid_rerank_search
from assistant.search.vector import IndexNotFoundError, vector_search

Strategy = Literal["vector", "bm25", "hybrid", "hybrid_rerank"]

_STRATEGIES = {
    "vector": vector_search,
    "bm25": bm25_search,
    "hybrid": hybrid_search,
    "hybrid_rerank": hybrid_rerank_search,
}


def retrieve(question: str, k: int, strategy: Strategy = "vector") -> list[dict]:
    """Return up to k chunks for the question using the given strategy."""
    try:
        search = _STRATEGIES[strategy]
    except KeyError:
        raise ValueError(f"Unknown search strategy {strategy!r}; use one of {list(_STRATEGIES)}") from None
    return search(question, k)


STRATEGIES = list(_STRATEGIES)  # for CLI choices

__all__ = ["STRATEGIES", "IndexNotFoundError", "Strategy", "retrieve"]
