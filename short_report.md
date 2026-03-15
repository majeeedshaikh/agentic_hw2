# Short Report — RAG in the Wild (Recommendation Draft)

## 1) Pipeline summaries

**RAG Fusion** combines retrieval results from multiple query reformulations using Reciprocal Rank Fusion (RRF). In this project, it improves robustness against noisy snippets by reducing dependence on one query wording. It generally helps when relevant evidence is distributed across multiple sources.

**HyDE** first generates a hypothetical answer-like document, embeds it, and then retrieves context using that embedding. This tends to help semantic alignment when user queries are underspecified or phrased differently from corpus text.

**CRAG (Corrective RAG)** adds a confidence gate after retrieval. If confidence is high, it uses full retrieved context; if low, it switches to a corrective fallback (reduced context). This reduces hallucination risk when top retrieval is weak. In this implementation, CRAG also enforces answer citations.

**Graph RAG** augments vector retrieval by expanding from seed chunks to nearest-neighbor chunks in an embedding-similarity graph, then re-ranking with a graph-aware score. This helps include related evidence that pure top-k might miss.

## 2) Current results snapshot

A quick run on the first 4 examples produced:

- RAG Fusion: 0.25
- HyDE: 0.25
- CRAG: 0.25
- Graph RAG: 0.25

(See `evaluation_results_limit4.json`.)

These are small-sample numbers and not statistically reliable. Full-run evaluation is required for final conclusions.

## 3) Recommendation to team

Based on architecture and behavior under noisy retrieval, I would currently recommend **CRAG** for production preference because:

1. It is explicitly designed for noisy-retrieval settings.
2. Confidence gating prevents over-trusting weak context.
3. It can provide auditable citation output in final responses.

As a secondary candidate, **RAG Fusion** is a strong baseline due to improved retrieval stability from multi-query fusion with low additional complexity.

## 4) Next step for final submission

Run full dev-set evaluation (not small-limit sampling), compare per-domain/per-question-type behavior, and finalize the shipping recommendation with full metrics.
