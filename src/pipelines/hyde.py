"""
HyDE: generate hypothetical document, retrieve from global index by similarity to it, generate final answer.
Do not remove or rename this file.
"""

from __future__ import annotations

from typing import Any

from src.generation import generate
from src.retrieval import retrieve_by_embedding


def _fallback_hypothetical_doc(query: str) -> str:
	return (
		"This is a hypothetical reference passage that likely contains the answer. "
		f"Question: {query}. "
		"It should include key entities, dates, and factual relations relevant to the query."
	)


def _make_hypothetical_doc(query: str, generator: Any = None) -> str:
	if generator is None:
		return _fallback_hypothetical_doc(query)

	prompt = (
		"Write a short factual passage (4-6 sentences) that could answer the user query. "
		"Do not include uncertainty language.\n\n"
		f"Query: {query}"
	)
	try:
		out = generator(
			query=query,
			context=prompt,
			retrieved_passages=[],
			require_citations=False,
		)
		out = (out or "").strip()
		return out if out else _fallback_hypothetical_doc(query)
	except Exception:
		return _fallback_hypothetical_doc(query)


def run(
	query: str,
	index: Any,
	embedder: Any,
	top_k: int,
	generator: Any = None,
) -> tuple[str, list[dict[str, Any]], str]:
	"""
	Returns:
	  (hypothetical_doc, retrieved_passages, answer)
	"""
	hypothetical_doc = _make_hypothetical_doc(query, generator=generator)
	hyp_vec = embedder.encode(hypothetical_doc, convert_to_numpy=True)
	retrieved = retrieve_by_embedding(index=index, query_embedding=hyp_vec, top_k=top_k)
	answer = generate(query=query, retrieved_passages=retrieved, generator=generator, require_citations=False)
	return hypothetical_doc, retrieved, answer
