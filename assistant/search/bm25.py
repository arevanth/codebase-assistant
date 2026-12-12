"""
BM25 (keyword) search: score chunks by exact word matches, weighting words
that are rare across the codebase. Good at identifiers
("FRAUD_REVIEW_THRESHOLD_CENTS"), weak at meaning ("refund" vs "cancel_order").

The BM25 index is built in memory from the chunk text already stored in
Chroma, on first use. Fine for a small codebase; production systems usually
run keyword search in a search engine (OpenSearch, Postgres full-text search).
Note: it isn't rebuilt if you re-index while the process is running.
"""
import re
import threading

from rank_bm25 import BM25Okapi

from assistant.search.vector import get_collection

_index: tuple[BM25Okapi, list[dict]] | None = None
_index_lock = threading.Lock()

_WORD = re.compile(r"[A-Za-z0-9_]+")
# Splits identifiers into parts: "OrderService" -> Order, Service;
# "FRAUD_REVIEW" -> FRAUD, REVIEW; "parseHTTPResponse" -> parse, HTTP, Response.
_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def tokenize(text: str) -> list[str]:
    """Lowercase words, plus the parts of snake_case / CamelCase identifiers.

    Keeping the full identifier rewards exact matches; adding its parts lets
    "fraud threshold" match FRAUD_REVIEW_THRESHOLD_CENTS.
    """
    tokens = []
    for word in _WORD.findall(text):
        tokens.append(word.lower())
        parts = [p.lower() for p in _PART.findall(word)]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def _get_index() -> tuple[BM25Okapi, list[dict]]:
    """Build the BM25 index from Chroma's stored chunk text, once per process."""
    global _index
    with _index_lock:
        if _index is None:
            stored = get_collection().get(include=["documents", "metadatas"])
            corpus = [tokenize(doc) for doc in stored["documents"]]
            _index = (BM25Okapi(corpus), stored["metadatas"])
        return _index


def bm25_search(question: str, k: int) -> list[dict]:
    """Return up to k chunks with the highest BM25 score, the best first.

    Chunks sharing no words with the question (score 0) are left out, so this
    can return fewer than k results.
    """
    bm25, metadatas = _get_index()
    scores = bm25.get_scores(tokenize(question))
    ranked = sorted(zip(scores, metadatas), key=lambda pair: pair[0], reverse=True)
    return [{**metadata, "score": float(score)} for score, metadata in ranked[:k] if score > 0]
