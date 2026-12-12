"""
Stage 2, step 2: chunk every Python file in a repo, embed the chunks, and
store them in a local Chroma database.

Usage:
    python -m assistant.index codebases/shopkart

Where the index is written comes from assistant/settings.py
(CODEBASE_ASSISTANT_CHROMA_PATH). The first run downloads Chroma's default
embedding model (~80 MB).
"""
import sys
from pathlib import Path

import chromadb

from assistant.chunking import chunk_file
from assistant.settings import get_settings


def index_repo(repo: Path) -> None:
    settings = get_settings()
    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    # No embedding_function given, so Chroma uses its default local model.
    collection = client.get_or_create_collection(settings.collection)

    total = 0
    for file in sorted(repo.rglob("*.py")):
        if "__pycache__" in file.parts:
            continue

        try:
            chunks = chunk_file(file)
        except SyntaxError as error:
            print(f"skip  {file}: {error}")
            continue

        if not chunks:  # e.g. an empty __init__.py
            continue

        # upsert = insert, or replace if the id already exists,
        # so re-running the indexer doesn't create duplicates.
        collection.upsert(
            ids=[f"{c.path}::{c.name}" for c in chunks],
            documents=[c.embed_text for c in chunks],  # this text gets embedded
            metadatas=[
                {
                    "path": c.path,
                    "name": c.name,
                    "kind": c.kind,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "prompt_text": c.prompt_text,  # what we'll send to the model later
                }
                for c in chunks
            ],
        )
        print(f"{len(chunks):>4} chunks  {file}")
        total += len(chunks)

    print(f"\nIndexed {total} chunks. Collection now holds {collection.count()}.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m assistant.index <repo_dir>")
    index_repo(Path(sys.argv[1]))