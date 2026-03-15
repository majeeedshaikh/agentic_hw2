"""
Basic RAG: query -> retrieve top-k from global index -> generate answer.
Do not remove or rename this file.
"""

from __future__ import annotations

from typing import Any

from src.generation import generate
from src.retrieval import retrieve


def run(
	query: str,
	index: Any,
	embedder: Any,
	top_k: int,
	generator: Any = None,
) -> tuple[list[dict[str, Any]], str]:
	retrieved = retrieve(index=index, query=query, embedder=embedder, top_k=top_k)
	answer = generate(query=query, retrieved_passages=retrieved, generator=generator, require_citations=False)
	return retrieved, answer
