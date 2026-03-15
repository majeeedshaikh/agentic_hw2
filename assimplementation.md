# Assignment 2 Implementation Plan (Step-by-Step)

This document explains **how I would solve Assignment 2** from `Assignment2.pdf`, in a practical order, while respecting all constraints:
- keep folder structure unchanged,
- build **one global corpus/index** shared by all pipelines,
- implement and compare exactly these 4 pipelines: **RAG Fusion, HyDE, CRAG, Graph RAG**,
- expose retrieval scores and report per-pipeline accuracy.

---

## 0) Read constraints once before coding

1. Do **not** rename/remove required files and folders.
2. Use `dataset/crag_task_1_and_2_dev_v4.jsonl` as the source.
3. Retrieval must use one global index (not per-query/per-pipeline indexes).
4. The final evaluator must run all 4 required pipelines on the same dev examples.
5. CRAG answers must include source citation text at the end.

---

## 1) Environment + project bootstrap

### 1.1 Install dependencies
- `pip install -r requirements.txt`
- `cd frontend && npm install`

### 1.2 Add missing Python packages (if needed)
Since assignment allows extra libraries, I would use:
- `numpy` (vector math)
- `pyyaml` (config loading)
- optional: `faiss-cpu` (if available), else pure numpy index
- optional: `beautifulsoup4` (if using `page_result` HTML text extraction)

### 1.3 Config strategy
Use `config/config.yaml` (copied from `config/config.example.yaml`) for:
- `dataset_path`
- `embedding_model`
- `generation_model`
- `top_k`
- optional `index_path`

---

## 2) Shared architecture I would implement

I would keep the runtime flow as:
1. Load config.
2. Build/load global index once.
3. For each query:
   - pipeline-specific retrieval logic,
   - shared generation call,
   - returned answer + retrieved chunks + scores.
4. For evaluation mode:
   - compare prediction against `answer` and `alt_ans`,
   - aggregate accuracy per pipeline.

I would keep all pipelines interoperable with a common retrieval item shape:

```text
{
  "chunk_id": int,
  "text": str,
  "score": float,
  "meta": {"interaction_id": ..., "page_url": ..., "page_name": ...}
}
```

This makes frontend rendering + evaluation logs consistent.

---

## 3) Implement missing core modules first

## 3.1 `src/corpus.py`

### Goal
Create and persist a **single global retrieval index** from all examples.

### Steps
1. Iterate examples from `data_loader.load_examples()`.
2. Build corpus units from `search_results`:
   - default: `page_snippet` per result (simple, fast, assignment-aligned),
   - include metadata (`interaction_id`, `domain`, `question_type`, `page_url`, `page_name`).
3. Embed all chunk texts with sentence-transformers model.
4. Store normalized embeddings (for cosine similarity).
5. Save index to disk (`index_path`) using simple `.npz` + `.json` metadata.

### Public API
- `build_index(dataset_path, embedding_model, index_path=None, use_snippet=True)`
- `load_index(index_path)`
- index object with method: `retrieve(query_embedding, top_k)` returning `(chunk, score)` list.

### Why this first?
All 4 pipelines depend on the same index; once this is stable, remaining work is modular.

---

## 3.2 `src/retrieval.py`

### Goal
Centralize vector retrieval from global index.

### Steps
1. Build helper to embed query text.
2. Call `index.retrieve(...)`.
3. Return top-k chunks with scores + metadata.

### Public API
- `retrieve(index, query, embedder, top_k)`
- optional: `retrieve_by_embedding(index, query_embedding, top_k)`

### Notes
- Keep score semantics consistent (cosine similarity).
- Always return score because assignment requires score visibility.

---

## 3.3 `src/generation.py`

### Goal
Generate answer from query + retrieved context.

### Steps
1. Build prompt template:
   - include user query,
   - include context chunks with source numbering,
   - ask concise factual answer.
2. Add provider abstraction (Groq/Gemini/local). Keep one interface.
3. Return generated text only (or plus prompt debug if needed).

### Public API
- `generate_answer(query, retrieved_chunks, model_name, provider_client, require_citations=False)`

### CRAG support
If `require_citations=True`, prompt should enforce citation style in output tail.

---

## 4) Implement required pipelines

All pipeline `run(...)` functions should return structured output:

```text
{
  "pipeline": "hyde",
  "query": "...",
  "retrieved": [...chunks with scores...],
  "answer": "...",
  "debug": {...pipeline-specific diagnostics...}
}
```

## 4.1 `src/pipelines/rag_fusion.py`

### Steps
1. Generate multiple query variants (3–5):
   - original,
   - expanded,
   - keyword-focused,
   - paraphrase.
2. Retrieve top-k for each variant.
3. Fuse rankings using Reciprocal Rank Fusion:
   - `RRF(d) = Σ 1/(k + rank_d_q)`.
4. Select final top-k fused chunks.
5. Generate final answer from fused context.

### Diagnostics to log
- generated variants,
- pre-fusion ranks,
- fused scores.

---

## 4.2 `src/pipelines/hyde.py`

### Steps
1. Prompt LLM to create a short hypothetical answer document (1–2 paragraphs).
2. Embed the hypothetical document (not original query).
3. Retrieve top-k chunks from global index by this embedding.
4. Generate final answer from retrieved context.

### Diagnostics to log
- hypothetical document text,
- retrieval scores.

---

## 4.3 `src/pipelines/crag.py`

### Steps
1. Retrieve top-k from global index (normal path).
2. Compute retrieval confidence (simple and robust baseline):
   - top-1 score threshold,
   - margin (`top1 - top2`),
   - optional average top-k score.
3. If confidence high: generate with retrieved context.
4. If confidence low: corrective mode:
   - fallback A: reduce noisy context (e.g., top-1 only), or
   - fallback B: answer query with limited/no retrieval + explicit uncertainty.
5. Ensure final answer includes source citation block (IEEE/APA-like format).

### Diagnostics to log
- confidence score,
- mode selected (`high_confidence` / `corrective_fallback`),
- cited source list.

---

## 4.4 `src/pipelines/graph_rag.py`

### Practical graph approach (lightweight, assignment-friendly)
1. Build chunk similarity graph from embeddings:
   - node = chunk,
   - edge if cosine similarity > threshold (or top-N neighbors).
2. Query-time retrieval:
   - get seed nodes via normal retrieval,
   - expand to neighbors (1-hop),
   - re-rank expanded set by combined score:
     - seed similarity + graph proximity bonus.
3. Take top-k from expanded/reranked set.
4. Generate final answer from graph-augmented context.

### Diagnostics to log
- seed node ids,
- expanded neighbors count,
- final rerank scores.

---

## 5) Implement evaluation correctly

## 5.1 `src/evaluation.py`

### Steps
1. Implement text normalization:
   - lowercase,
   - trim spaces,
   - remove punctuation/articles if desired (document your choice).
2. Match predicted answer against:
   - primary `answer`, and
   - every item in `alt_ans`.
3. Return boolean correctness + helper metrics.

### Public API
- `is_correct(pred, answer, alt_ans)`
- `compute_accuracy(records)`

---

## 5.2 `run_evaluation.py`

### Steps
1. Load config and dataset examples (support `limit` for quick experiments).
2. Build/load index once at start.
3. Initialize embedder + generator client once.
4. For each example, run all 4 required pipelines.
5. Evaluate each prediction via `evaluation.py`.
6. Aggregate and print:
   - total examples,
   - per-pipeline accuracy,
   - optional per-domain/per-question-type breakdown.
7. Save detailed results JSON/CSV for report writing.

### Output must include
- predicted answer,
- retrieved chunks with scores,
- correctness flags.

---

## 6) Backend API for frontend (minimal)

`backend/` is currently empty; I would add a tiny FastAPI or Flask service.

### Endpoints
1. `POST /query`
   - input: `{ query, pipeline, top_k? }`
   - output: `{ answer, retrieved: [{text, score, source}], debug }`
2. `GET /health`
3. optional: `GET /sample-queries`

### Startup behavior
- load config,
- load/build global index once,
- keep embedder/model clients in memory.

---

## 7) Frontend implementation (`frontend/src/App.jsx`)

### Required UI
1. Query textbox.
2. Pipeline dropdown (RAG Fusion, HyDE, CRAG, Graph RAG).
3. Run button.
4. Results panel:
   - generated answer,
   - retrieved chunks list,
   - score per chunk,
   - optional debug info toggle.

### Nice-to-have
- sample query selector from dataset.
- loading and error states.

---

## 8) Validation checklist before submission

1. `python run_evaluation.py` runs end-to-end with no import errors.
2. All 4 required pipeline files are implemented and used in evaluation.
3. Retrieval uses one shared index object.
4. Scores are shown in evaluation output or frontend.
5. CRAG output includes citation section.
6. Frontend can call backend and render answer + chunks.
7. No secrets committed (`config/config.yaml`, `.env` excluded).

---

## 9) Suggested implementation order (day plan)

1. Implement `corpus.py` + `retrieval.py` + local retrieval test.
2. Implement `generation.py` with one provider.
3. Implement `rag_fusion.py` and `hyde.py`.
4. Implement `crag.py` (confidence gate + citations).
5. Implement `graph_rag.py` (light similarity graph).
6. Implement `evaluation.py` and `run_evaluation.py`.
7. Add backend endpoint and wire `App.jsx`.
8. Run full evaluation and write 1–2 page recommendation report.

---

## 10) Common pitfalls to avoid

1. Building per-query index (violates assignment intent).
2. Returning chunks without scores.
3. Using only `answer` and forgetting `alt_ans` in evaluation.
4. Reinitializing embedding/generation clients per query (slow).
5. Overcomplicating Graph RAG with heavy KG extraction; lightweight similarity graph is acceptable and robust for this scaffold.

---

## 11) Report-writing template (final deliverable)

In final 1–2 page report:
1. One paragraph each for RAG Fusion, HyDE, CRAG, Graph RAG.
2. Table of accuracies.
3. Short error analysis by question type/domain.
4. Recommendation: which pipeline to ship and why (accuracy + reliability + complexity tradeoff).

This gives a clear, evidence-based submission aligned with the PDF requirements.
