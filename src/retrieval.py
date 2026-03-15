"""
Shared retrieval functions for querying the global corpus index.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _normalize(vec: np.ndarray) -> np.ndarray:
    if vec.ndim == 2:
        vec = vec[0]
    norm = np.linalg.norm(vec)
    if norm == 0:
        norm = 1e-12
    return (vec / norm).astype(np.float32)


def embed_query(query: str, embedder: Any) -> np.ndarray:
    """
    Embed a query using a SentenceTransformer-like embedder.
    """
    vec = embedder.encode(query, convert_to_numpy=True)
    return _normalize(np.asarray(vec, dtype=np.float32))


def retrieve(index: Any, query: str, embedder: Any, top_k: int = 3) -> list[dict[str, Any]]:
    """
    Embed query and retrieve top-k chunks from index.
    """
    query_vec = embed_query(query, embedder)
    return index.retrieve(query_vec, top_k=top_k)


def retrieve_by_embedding(index: Any, query_embedding: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
    """
    Retrieve top-k chunks from index using a precomputed query embedding.
    """
    return index.retrieve(_normalize(query_embedding), top_k=top_k)
