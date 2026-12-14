# codebase-assistant

Ask questions about a codebase in plain English and get answers that cite the file and lines they
come from. A RAG system over code, built with Claude, Chroma and Langfuse, with evals for every
version.

```
$ python -m assistant.rag "Can a shipped order be cancelled?"     # example output, shortened
No. cancel_order raises OrderError for shipped orders; the customer has to use the
returns process (orders/service.py L148-149).
```

The sample codebase is `codebases/shopkart`, a small e-commerce backend (orders, payments, auth).
[QUESTIONS.md](QUESTIONS.md) has test questions with an answer key.

![RAG pipeline](diagrams/RAG%20Pipeline.jpg)

## How it works

**Indexing** (`assistant/index.py`, `assistant/chunking.py`): code is split into chunks along its
structure (one per function, class or module-level block), each with a header naming its file and
class, and stored in Chroma with its line numbers.

**Search** (`assistant/search/`): four strategies behind one `retrieve()`:

| Strategy | How |
|---|---|
| `vector` | Embedding similarity (all-MiniLM-L6-v2) |
| `bm25` | Keyword matching with a code-aware tokenizer (`apply_discount` → `apply`, `discount`) |
| `hybrid` | Both, merged with Reciprocal Rank Fusion |
| `hybrid_rerank` | Hybrid's top 20 re-scored by a cross-encoder (ms-marco-MiniLM, local via fastembed) |

**Answering** (`assistant/rag.py`): two modes.
- *Pipeline*: retrieve once, then one Claude call that returns a structured `Answer`
  (answer, answerable, citations).
- *Agentic* (`assistant/agentic_rag/`): Claude searches with tools (`search_code`, `read_lines`)
  in a loop, deciding what to look up next from what it has read. The loop comes from
  [agent-core](https://github.com/arevanth/agent-core).

**Configs** (`assistant/config.py`): each version of the system is a frozen `RagConfig`. The CLI and
the evals run the same config, and each eval run records the config with hashes of its prompt and
answer schema.

| Config | Change from the previous version |
|---|---|
| `rag-v1` | Pipeline, vector search, top 5 |
| `rag-v2-hybrid` | Hybrid search |
| `rag-v3-agentic` | Agentic, on hybrid search |
| `rag-v4-rerank` | Pipeline with hybrid search + cross-encoder reranking |

## Evals

Retrieval and answers are evaluated separately, so a wrong answer can be traced to search or to
generation. Both run as Langfuse experiments.

| Eval | Measures | Cost |
|---|---|---|
| `evals/retrieval/` | recall@k and hit rate@k against the chunks each of 10 questions needs | Free |
| `evals/answer/` | 15 questions (12 answerable, 3 traps the code can't answer): answer rate, trap refusal, retrieval recall, citation coverage, and an LLM judge (Claude Opus) grading against key facts | Paid |

Results so far:

| Strategy | recall@3 | recall@5 |
|---|---|---|
| vector | 0.90 | 0.90 |
| bm25 | – | 0.90 |
| hybrid | 0.85 | 0.95 |
| hybrid_rerank | 0.90 | 0.95 |

| Config | Answer rate | Judge (answerable) | Note |
|---|---|---|---|
| rag-v1 | 0.67 | ~0.77 | |
| rag-v2-hybrid | 0.58 | 0.71 | Better retrieval didn't mean better answers |
| rag-v3-agentic | 1.00 | 1.00 | ~15x the tokens and ~5x the latency of the pipeline |

With 10–15 questions, one question moves a score by 0.07–0.10, so small differences aren't
significant yet.

## Run it

Needs Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create `.env` in the project root:

```
ANTHROPIC_API_KEY=...
LANGFUSE_PUBLIC_KEY=...      # optional: tracing and evals
LANGFUSE_SECRET_KEY=...
LANGFUSE_BASE_URL=...
```

```bash
uv run python -m assistant.index codebases/shopkart                       # build the index
uv run python -m assistant.rag "How are refunds calculated?"              # ask (rag-v1)
uv run python -m assistant.rag "How are refunds calculated?" --config rag-v3-agentic
uv run python -m assistant.search "refund" --strategy all                 # compare search strategies

uv run python -m evals.retrieval.eval --strategy all -k 3                 # retrieval eval (free)
uv run python -m evals.answer.eval --config rag-v2-hybrid                 # answer eval (paid)
```

Settings (Chroma path, collection name) can be overridden with `CODEBASE_ASSISTANT_*` environment
variables; see `assistant/settings.py`.

## Layout

```
assistant/
├── index.py, chunking.py     build the Chroma index
├── search/                   vector, bm25, hybrid, rerank
├── rag.py                    pipeline answering + CLI
├── agentic_rag/              agentic answering and its tools
├── config.py                 versioned RagConfigs, prompts, Answer schema
└── settings.py               deployment settings (env vars)
evals/
├── retrieval/                recall@k / hit rate@k
└── answer/                   answer eval + LLM judge
codebases/shopkart/           the sample codebase
```

## Known gaps

- Exact names get diluted in embeddings.
- Multi-hop questions (like the retry bug) miss one of the chunks they need.
- Results depend on how the question is worded.
  - We found it by comparing two of your runs that were about the same topic. 
  - Run 1 (retrieve.py): “How are refunds calculated when an order is cancelled?” → config.py’s <module> was not in the top 5.
  - Run 2 (rag.py): “A customer cancels a paid $100 order 45 minutes after placing it. How much is refunded?”
- Search always returns k results, even for unanswerable questions.
- The <module> chunk’s line range is misleading, and comments between statements are lost.
- Very large functions aren’t split.
- The index can go stale when code changes.
- rag.py handles one question at a time (no follow-ups, no caching yet).
