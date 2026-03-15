"""
Multi-Query RAG: generate multiple queries, retrieve from global index for each, merge results, generate answer.
Do not remove or rename this file.
"""

from __future__ import annotations

from typing import Any

from src.generation import generate
from src.retrieval import retrieve


def _variants(query: str) -> list[str]:
	return [
		query.strip(),
		f"{query.strip()} key facts",
		f"{query.strip()} short factual answer",
	]


def run(
	query: str,
	index: Any,
	embedder: Any,
	top_k: int,
	generator: Any = None,
) -> tuple[list[str], list[dict[str, Any]], str]:
	queries = [q for q in _variants(query) if q]

	merged: dict[Any, dict[str, Any]] = {}
	for q in queries:
		for item in retrieve(index=index, query=q, embedder=embedder, top_k=max(top_k, 3)):
			key = item.get("chunk_id")
			prev = merged.get(key)
			if prev is None or float(item.get("score", 0.0)) > float(prev.get("score", 0.0)):
				merged[key] = item

	retrieved = sorted(merged.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)[:top_k]
	answer = generate(query=query, retrieved_passages=retrieved, generator=generator, require_citations=False)
	return queries, retrieved, answer
