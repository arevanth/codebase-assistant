### Known gaps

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
