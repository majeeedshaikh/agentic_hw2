"""
CRAG (Corrective RAG): assess retrieval confidence; use or correct retrieval based on it, then generate.
Do not remove or rename this file.
"""

from __future__ import annotations

from typing import Any

from src.generation import generate
from src.retrieval import retrieve


def _confidence_score(results: list[dict[str, Any]]) -> float:
	if not results:
		return 0.0
	top1 = float(results[0].get("score", 0.0))
	top2 = float(results[1].get("score", top1)) if len(results) > 1 else top1
	avg_top3 = sum(float(r.get("score", 0.0)) for r in results[:3]) / min(3, len(results))
	margin = max(0.0, top1 - top2)
	return 0.6 * top1 + 0.25 * avg_top3 + 0.15 * margin


def run(
	query: str,
	index: Any,
	embedder: Any,
	top_k: int,
	generator: Any = None,
) -> tuple[list[dict[str, Any]], str]:
	"""
	Returns:
	  (retrieved_passages, answer)
	"""
	initial = retrieve(index=index, query=query, embedder=embedder, top_k=max(top_k, 3))
	conf = _confidence_score(initial)

	# Simple corrective gate. Adjust threshold if needed after validation.
	if conf >= 0.43:
		context = initial[:top_k]
	else:
		# Corrective fallback: restrict context to most reliable item.
		context = initial[:1] if initial else []

	answer = generate(
		query=query,
		retrieved_passages=context,
		generator=generator,
		require_citations=True,
	)
	return context, answer
