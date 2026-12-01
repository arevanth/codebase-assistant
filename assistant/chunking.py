"""
Stage 2, step 1: split a Python file into meaningful chunks for retrieval.

Rules:
  - Small class (under SMALL_CLASS_LINES): one chunk for the whole class.
  - Large class: one chunk per method, named ClassName.method.
  - Top-level function: one chunk.
  - Everything else (imports, constants, module docstring): one <module> chunk.

Each chunk has two text forms:
  - embed_text:  context header + plain code   -> used for embedding/search
  - prompt_text: context header + numbered code -> sent to the model, so it
                 can cite the real line numbers of the original file

Usage:
    python chunking.py shopkart/shopkart/orders/service.py
"""
import ast
import sys
from dataclasses import dataclass
from pathlib import Path

SMALL_CLASS_LINES = 40


@dataclass
class Chunk:
    path: str                     # file the chunk came from
    name: str                     # e.g. "OrderService.pay" or "<module>"
    kind: str                     # "function" | "method" | "class" | "module"
    lines: list[tuple[int, str]]  # (original line number, line text)
    class_name: str | None = None

    @property
    def start_line(self) -> int:
        return self.lines[0][0]

    @property
    def end_line(self) -> int:
        return self.lines[-1][0]

    @property
    def header(self) -> str:
        header = f"# File: {self.path}"
        if self.class_name:
            header += f" | Class: {self.class_name}"
        return header

    @property
    def embed_text(self) -> str:
        code = "\n".join(text for _, text in self.lines)
        return f"{self.header}\n{code}"

    @property
    def prompt_text(self) -> str:
        code = "\n".join(f"{n:>4} | {text}" for n, text in self.lines)
        return f"{self.header}\n{code}"


def _start_line(node: ast.AST) -> int:
    """First line of a def/class, including any decorators above it."""
    decorators = getattr(node, "decorator_list", [])
    return min([d.lineno for d in decorators] + [node.lineno])


def _slice(source_lines: list[str], start: int, end: int) -> list[tuple[int, str]]:
    """Lines start..end (1-based, inclusive), paired with their line numbers."""
    return [(n, source_lines[n - 1]) for n in range(start, end + 1)]


def chunk_file(path: Path) -> list[Chunk]:
    source = path.read_text()
    source_lines = source.splitlines()
    tree = ast.parse(source)
    file = str(path)

    chunks: list[Chunk] = []
    module_lines: list[tuple[int, str]] = []

    for node in tree.body:
        start, end = _start_line(node), node.end_lineno

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            chunks.append(Chunk(file, node.name, "function", _slice(source_lines, start, end)))

        elif isinstance(node, ast.ClassDef):
            if end - start + 1 < SMALL_CLASS_LINES:
                chunks.append(Chunk(file, node.name, "class", _slice(source_lines, start, end)))
            else:
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        chunks.append(Chunk(
                            file, f"{node.name}.{item.name}", "method",
                            _slice(source_lines, _start_line(item), item.end_lineno),
                            class_name=node.name,
                        ))
                # Note: class-level attributes in a large class aren't chunked yet.

        else:
            # Imports, assignments, docstring: collect into the <module> chunk.
            module_lines.extend(_slice(source_lines, start, end))

    if module_lines:
        chunks.insert(0, Chunk(file, "<module>", "module", module_lines))

    return chunks


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python chunking.py <file.py>")

    for chunk in chunk_file(Path(sys.argv[1])):
        print(f"{chunk.kind:<8} {chunk.name:<28} L{chunk.start_line}-{chunk.end_line}")