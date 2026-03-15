"""
RAG Fusion: multiple queries, retrieve from global index for each, merge ranked lists (e.g. RRF), generate answer.
Do not remove or rename this file.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.generation import generate
from src.retrieval import retrieve


def _query_variants(query: str) -> list[str]:
	q = query.strip()
	variants = [
		q,
		f"{q} factual answer",
		f"{q} key facts",
		f"{q} concise explanation",
	]
	seen = set()
	deduped: list[str] = []
	for item in variants:
		key = item.lower().strip()
		if key and key not in seen:
			seen.add(key)
			deduped.append(item)
	return deduped


def _rrf_fuse(rank_lists: list[list[dict[str, Any]]], rrf_k: int = 60) -> list[dict[str, Any]]:
	acc: dict[Any, float] = defaultdict(float)
	best_item: dict[Any, dict[str, Any]] = {}

	for results in rank_lists:
		for rank, item in enumerate(results, start=1):
			key = item.get("chunk_id")
			if key is None:
				key = item.get("text", "")
			acc[key] += 1.0 / (rrf_k + rank)

			if key not in best_item or item.get("score", -1.0) > best_item[key].get("score", -1.0):
				best_item[key] = item

	fused: list[dict[str, Any]] = []
	for key, rrf_score in acc.items():
		entry = dict(best_item[key])
		entry["fusion_score"] = float(rrf_score)
		fused.append(entry)

	fused.sort(key=lambda x: x.get("fusion_score", 0.0), reverse=True)
	return fused


def run(
	query: str,
	index: Any,
	embedder: Any,
	top_k: int,
	generator: Any = None,
) -> tuple[list[dict[str, Any]], str]:
	"""
	Returns:
	  (fused_ranked_passages, answer)
	"""
	variants = _query_variants(query)

	rank_lists: list[list[dict[str, Any]]] = []
	per_query_k = max(3, top_k)
	for v in variants:
		rank_lists.append(retrieve(index=index, query=v, embedder=embedder, top_k=per_query_k))

	fused = _rrf_fuse(rank_lists)
	final_context = fused[:top_k]
	answer = generate(query=query, retrieved_passages=final_context, generator=generator, require_citations=False)
	return final_context, answer
