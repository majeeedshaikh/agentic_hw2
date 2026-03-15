"""
Run all 4 pipelines on the dev set (or a subset), compute accuracy per pipeline, print or save results.
Do not remove or rename this file.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer

from src import corpus
from src.data_loader import load_examples
from src.evaluation import accuracy, is_correct
from src.generation import make_gemini_generator, make_groq_generator
from src.pipelines import crag, graph_rag, hyde, rag_fusion


def _load_yaml_if_available(path: Path) -> dict[str, Any]:
	if not path.exists():
		return {}
	try:
		import yaml  # type: ignore

		data = yaml.safe_load(path.read_text(encoding="utf-8"))
		return data or {}
	except Exception:
		return {}


def _load_config() -> dict[str, Any]:
	local = Path("config/config.yaml")
	example = Path("config/config.example.yaml")
	base = _load_yaml_if_available(example)
	override = _load_yaml_if_available(local)
	merged = {**base, **override}

	merged.setdefault("dataset_path", "dataset/crag_task_1_and_2_dev_v4.jsonl")
	merged.setdefault("embedding_model", "all-MiniLM-L6-v2")
	merged.setdefault("top_k", 5)
	merged.setdefault("index_path", "index/crag_index")
	return merged


def _build_or_load_index(cfg: dict[str, Any], limit: int | None = None):
	base_index_path = Path(cfg.get("index_path", "index/crag_index"))
	index_path = base_index_path if limit is None else Path(f"{base_index_path}_limit_{limit}")
	emb_file = index_path / "embeddings.npy"
	rec_file = index_path / "records.json"

	if emb_file.exists() and rec_file.exists():
		print(f"[Index] Loading existing index from {index_path}")
		return corpus.load_index(index_path)

	print("[Index] Building global index (this may take time on first run)...")
	index_path.parent.mkdir(parents=True, exist_ok=True)
	return corpus.build_index(
		dataset_path=cfg["dataset_path"],
		embedding_model=cfg["embedding_model"],
		index_path=str(index_path),
		use_snippet=True,
		limit=limit,
	)


def _run_pipeline(
	name: str,
	query: str,
	index: Any,
	embedder: Any,
	top_k: int,
	generator: Any = None,
) -> tuple[list[dict[str, Any]], str]:
	if name == "rag_fusion":
		retrieved, answer = rag_fusion.run(query=query, index=index, embedder=embedder, top_k=top_k, generator=generator)
		return retrieved, answer
	if name == "hyde":
		_hyp_doc, retrieved, answer = hyde.run(query=query, index=index, embedder=embedder, top_k=top_k, generator=generator)
		return retrieved, answer
	if name == "crag":
		retrieved, answer = crag.run(query=query, index=index, embedder=embedder, top_k=top_k, generator=generator)
		return retrieved, answer
	if name == "graph_rag":
		retrieved, answer = graph_rag.run(query=query, index=index, embedder=embedder, top_k=top_k, generator=generator)
		return retrieved, answer
	raise ValueError(f"Unknown pipeline: {name}")


def main() -> None:
	parser = argparse.ArgumentParser(description="Evaluate required RAG pipelines on CRAG dev data.")
	parser.add_argument("--limit", type=int, default=None, help="Optional number of examples for quick evaluation.")
	parser.add_argument("--save", type=str, default="evaluation_results.json", help="Path to save detailed results JSON.")
	args = parser.parse_args()

	cfg = _load_config()
	try:
		from dotenv import load_dotenv  # type: ignore

		load_dotenv()
	except Exception:
		pass

	top_k = int(cfg.get("top_k", 3))
	embedder = SentenceTransformer(cfg["embedding_model"])
	model_name = cfg.get("generation_model", "llama-3.1-8b-instant")
	generator = make_groq_generator(model_name=model_name)
	if generator is None:
		generator = make_gemini_generator(model_name=model_name)
	if generator is None:
		print("[LLM] No Groq/Gemini generator available. Using deterministic fallback generation.")
	else:
		print("[LLM] External LLM generator enabled.")
	index = _build_or_load_index(cfg, limit=args.limit)

	pipeline_names = ["rag_fusion", "hyde", "crag", "graph_rag"]
	by_pipeline: dict[str, list[dict[str, Any]]] = {p: [] for p in pipeline_names}

	print("[Eval] Running pipelines...")
	for i, ex in enumerate(load_examples(path=cfg["dataset_path"], limit=args.limit), start=1):
		query = ex.get("query", "")
		answer = ex.get("answer", "")
		alt_ans = ex.get("alt_ans", [])

		for p in pipeline_names:
			try:
				retrieved, pred = _run_pipeline(
					p,
					query=query,
					index=index,
					embedder=embedder,
					top_k=top_k,
					generator=generator,
				)
			except Exception as exc:
				print(f"  [WARN] {p} failed on example {i}: {exc}")
				retrieved, pred = [], f"[Pipeline error: {exc}]"
			corr = is_correct(prediction=pred, answer=answer, alt_ans=alt_ans)
			by_pipeline[p].append(
				{
					"interaction_id": ex.get("interaction_id"),
					"query": query,
					"gold_answer": answer,
					"gold_alt_ans": alt_ans,
					"prediction": pred,
					"correct": corr,
					"top_retrieval_score": float(retrieved[0]["score"]) if retrieved else None,
					"retrieved": retrieved,
				}
			)
			# Brief pause between LLM calls to avoid Groq rate-limit (429)
			if generator is not None:
				time.sleep(0.4)

		if i % 5 == 0:
			print(f"  processed {i} examples")
			# Print rolling accuracy
			for p in pipeline_names:
				acc_so_far = sum(1 for r in by_pipeline[p] if r["correct"]) / len(by_pipeline[p])
				print(f"    {p}: {acc_so_far:.2%} ({len(by_pipeline[p])} examples)")

	print("\n=== Accuracy by Pipeline ===")
	summary: dict[str, Any] = {}
	for p in pipeline_names:
		acc = accuracy(by_pipeline[p])
		summary[p] = {
			"accuracy": acc,
			"n": len(by_pipeline[p]),
		}
		print(f"{p:12s}  acc={acc:.4f}  n={len(by_pipeline[p])}")

	payload = {
		"config": cfg,
		"summary": summary,
		"details": by_pipeline,
	}
	out_path = Path(args.save)
	out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
	print(f"\nSaved detailed results to: {out_path}")


if __name__ == "__main__":
	main()
