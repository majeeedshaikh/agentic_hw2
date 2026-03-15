"""
Rewrite-Retrieve-Read: rewrite query for clarity, then retrieve from global index, then generate answer.
Do not remove or rename this file.
"""

from __future__ import annotations

from typing import Any

from src.generation import generate
from src.retrieval import retrieve


def _rewrite(query: str) -> str:
	return f"Answer this factual question with precise entities and numbers: {query.strip()}"


def run(
	query: str,
	index: Any,
	embedder: Any,
	top_k: int,
	generator: Any = None,
) -> tuple[str, list[dict[str, Any]], str]:
	rewritten_query = _rewrite(query)
	retrieved = retrieve(index=index, query=rewritten_query, embedder=embedder, top_k=top_k)
	answer = generate(query=query, retrieved_passages=retrieved, generator=generator, require_citations=False)
	return rewritten_query, retrieved, answer
