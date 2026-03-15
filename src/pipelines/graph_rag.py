"""
Graph RAG: graph-augmented retrieval over the corpus (e.g. entity/relation graph or similarity graph), then generate.
Do not remove or rename this file.
"""

from __future__ import annotations

from typing import Any

from src.generation import generate
from src.retrieval import embed_query, retrieve


def _neighbor_ids(index: Any, seed_id: int, neighbor_k: int = 6) -> list[int]:
	if seed_id < 0 or seed_id >= len(index.embeddings):
		return []

	seed_vec = index.embeddings[seed_id]
	sims = index.embeddings @ seed_vec
	sims[seed_id] = -1.0
	k = min(neighbor_k, len(sims) - 1)
	if k <= 0:
		return []
	ids = sims.argsort()[-k:][::-1]
	return [int(x) for x in ids.tolist()]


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
	seed_results = retrieve(index=index, query=query, embedder=embedder, top_k=max(top_k, 3))
	if not seed_results:
		answer = generate(query=query, retrieved_passages=[], generator=generator, require_citations=False)
		return [], answer

	query_vec = embed_query(query, embedder)
	candidates: dict[int, dict[str, Any]] = {}

	for rank, seed in enumerate(seed_results, start=1):
		seed_id = int(seed["chunk_id"])
		seed_bonus = 1.0 / rank
		seed_score = float(seed.get("score", 0.0)) + 0.08 * seed_bonus

		base_entry = dict(seed)
		base_entry["graph_score"] = seed_score
		candidates[seed_id] = base_entry

		for nid in _neighbor_ids(index, seed_id=seed_id, neighbor_k=6):
			n_text = index.texts[nid]
			n_meta = index.metadata[nid]
			n_vec = index.embeddings[nid]
			q_sim = float(n_vec @ query_vec)
			graph_score = q_sim + 0.04 * seed_bonus

			prev = candidates.get(nid)
			if prev is None or graph_score > float(prev.get("graph_score", -1.0)):
				candidates[nid] = {
					"chunk_id": nid,
					"text": n_text,
					"score": q_sim,
					"graph_score": graph_score,
					"meta": n_meta,
				}

	reranked = sorted(candidates.values(), key=lambda x: float(x.get("graph_score", 0.0)), reverse=True)
	final_context = reranked[:top_k]
	answer = generate(query=query, retrieved_passages=final_context, generator=generator, require_citations=False)
	return final_context, answer
