"""
Reranking: re-score a shortlist of chunks with a cross-encoder.

Vector search embeds the question and each chunk separately and compares the
vectors: fast enough for the whole index, but rough. A cross-encoder reads the
question and one chunk together and outputs how relevant that chunk is: more
accurate, but it runs once per chunk, so it only scores a shortlist.

    hybrid search -> CANDIDATES chunks -> cross-encoder scores each -> top k

The model (ms-marco-MiniLM-L-6-v2, ~80 MB) runs locally on CPU via fastembed
(ONNX, no PyTorch). It's downloaded on first use. It was trained on web search
(MS MARCO), not code, so measure it with evals/retrieval/eval.py.
"""
import math
import re
import threading

from fastembed.rerank.cross_encoder import TextCrossEncoder

from assistant.search.hybrid import hybrid_search

MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# How many hybrid results the cross-encoder re-scores. More candidates can
# recover a chunk hybrid ranked low, but each one adds a model run.
CANDIDATES = 20

_LINE_NUMBER = re.compile(r"^ *\d+ \| ", re.MULTILINE)  # " 143 | " prefixes in prompt_text

_model: TextCrossEncoder | None = None
_model_lock = threading.Lock()


def _get_model() -> TextCrossEncoder:
    """Load the model once; evals call this from several threads."""
    global _model
    with _model_lock:
        if _model is None:
            _model = TextCrossEncoder(MODEL)
        return _model


def rerank(question: str, chunks: list[dict], k: int) -> list[dict]:
    """Return the k chunks the cross-encoder rates most relevant, best first.

    Each result keeps its fields, with "score" replaced by the cross-encoder's
    relevance (0-1) and the previous rank kept as "hybrid_rank".
    """
    if not chunks:
        return []
    # Score the code without line numbers: they're noise to a text model.
    texts = [_LINE_NUMBER.sub("", c["prompt_text"]) for c in chunks]
    logits = _get_model().rerank(question, texts)
    scored = [
        {**chunk, "hybrid_rank": rank, "score": 1 / (1 + math.exp(-logit))}
        for rank, (chunk, logit) in enumerate(zip(chunks, logits), 1)
    ]
    return sorted(scored, key=lambda c: c["score"], reverse=True)[:k]


def hybrid_rerank_search(question: str, k: int) -> list[dict]:
    """Hybrid search for CANDIDATES chunks, then keep the cross-encoder's top k."""
    return rerank(question, hybrid_search(question, CANDIDATES), k)
