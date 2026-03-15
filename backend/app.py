"""
Minimal backend API for Assignment 2 frontend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
from sentence_transformers import SentenceTransformer

from src import corpus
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
    cfg = {**base, **override}

    cfg.setdefault("dataset_path", "dataset/crag_task_1_and_2_dev_v4.jsonl")
    cfg.setdefault("embedding_model", "all-MiniLM-L6-v2")
    cfg.setdefault("generation_model", "llama-3.1-8b-instant")
    cfg.setdefault("top_k", 5)
    cfg.setdefault("index_path", "index/crag_index")
    return cfg


def _build_or_load_index(cfg: dict[str, Any]):
    index_path = Path(cfg.get("index_path", "index/crag_index"))
    if (index_path / "embeddings.npy").exists() and (index_path / "records.json").exists():
        return corpus.load_index(index_path)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    return corpus.build_index(
        dataset_path=cfg["dataset_path"],
        embedding_model=cfg["embedding_model"],
        index_path=str(index_path),
        use_snippet=True,
    )


def create_app() -> Flask:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        pass

    cfg = _load_config()
    app = Flask(__name__)

    app.config["RAG_CFG"] = cfg
    app.config["EMBEDDER"] = SentenceTransformer(cfg["embedding_model"])
    app.config["INDEX"] = _build_or_load_index(cfg)
    model_name = cfg.get("generation_model", "llama-3.1-8b-instant")
    app.config["GENERATOR"] = make_groq_generator(model_name) or make_gemini_generator(model_name)

    @app.get("/health")
    def health():
        return jsonify({"ok": True})

    @app.post("/query")
    def query_api():
        body = request.get_json(force=True, silent=True) or {}
        query = (body.get("query") or "").strip()
        pipeline = (body.get("pipeline") or "rag_fusion").strip()
        top_k = int(body.get("top_k") or app.config["RAG_CFG"].get("top_k", 3))

        if not query:
            return jsonify({"error": "query is required"}), 400

        index = app.config["INDEX"]
        embedder = app.config["EMBEDDER"]
        generator = app.config["GENERATOR"]

        if pipeline == "rag_fusion":
            retrieved, answer = rag_fusion.run(query, index, embedder, top_k, generator)
            debug = {}
        elif pipeline == "hyde":
            hypothetical_doc, retrieved, answer = hyde.run(query, index, embedder, top_k, generator)
            debug = {"hypothetical_doc": hypothetical_doc}
        elif pipeline == "crag":
            retrieved, answer = crag.run(query, index, embedder, top_k, generator)
            debug = {}
        elif pipeline == "graph_rag":
            retrieved, answer = graph_rag.run(query, index, embedder, top_k, generator)
            debug = {}
        else:
            return jsonify({"error": f"unknown pipeline '{pipeline}'"}), 400

        return jsonify(
            {
                "pipeline": pipeline,
                "query": query,
                "answer": answer,
                "retrieved": retrieved,
                "debug": debug,
            }
        )

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=8000, debug=False)
