"""
Hybrid search: run vector and BM25 search, then merge the two rankings with
Reciprocal Rank Fusion (RRF).

RRF scores each chunk by its rank positions only:
    score = sum over lists of 1 / (RRF_K + rank)
so the two searches' incompatible score scales (distances vs BM25 scores)
never have to be compared. A chunk ranked well by both lists wins; a chunk
ranked first by just one list still scores well.
"""
from assistant.search.bm25 import bm25_search
from assistant.search.vector import vector_search

# Standard constant from the original RRF paper. Larger values flatten the
# difference between rank 1 and rank 10.
RRF_K = 60

# How many candidates to take from each search before fusing. Larger than k,
# so a chunk ranked 8th by one search can still make the final top k.
CANDIDATES = 20


def chunk_id(chunk: dict) -> str:
    """Same identity as the Chroma ids written by index.py."""
    return f"{chunk['path']}::{chunk['name']}"


def hybrid_search(question: str, k: int) -> list[dict]:
    """Return the top k chunks by RRF over vector and BM25 rankings.

    Each result has the chunk's metadata plus:
      score        the RRF score (higher = better)
      vector_rank  rank in the vector list, or None if it wasn't a candidate
      bm25_rank    rank in the BM25 list, or None
    """
    rankings = {
        "vector_rank": vector_search(question, CANDIDATES),
        "bm25_rank": bm25_search(question, CANDIDATES),
    }

    fused: dict[str, dict] = {}
    for rank_field, results in rankings.items():
        for rank, chunk in enumerate(results, 1):
            entry = fused.setdefault(chunk_id(chunk), {
                **{key: value for key, value in chunk.items() if key not in ("score", "distance")},
                "score": 0.0, "vector_rank": None, "bm25_rank": None,
            })
            entry["score"] += 1 / (RRF_K + rank)
            entry[rank_field] = rank

    return sorted(fused.values(), key=lambda c: c["score"], reverse=True)[:k]
