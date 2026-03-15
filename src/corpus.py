"""
Build/load a global retrieval corpus and vector index for the CRAG assignment.

Data strategy (per dataset.md):
  - page_snippet : short 1-2 sentence description -> always indexed
  - page_result  : full HTML of the page          -> text extracted and indexed as a
                   second chunk (first 800 chars of visible text after tag stripping)
Using both ensures the snippet helps match queries semantically, while the richer
HTML chunk carries the actual factual content the LLM needs to answer correctly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from src.data_loader import load_examples


# ---------------------------------------------------------------------------
# HTML -> plain-text extraction
# ---------------------------------------------------------------------------

def _html_to_text(html: str, max_chars: int = 2000) -> str:
    """
    Extract readable plain text from an HTML string.
    Strategy: strip <script>, <style>, <head> blocks first, then all remaining tags.
    Capped at max_chars to keep embeddings focused on the most relevant content.
    """
    if not html:
        return ""
    # Remove entire <script>, <style>, <head> blocks (including content)
    text = re.sub(r"<(script|style|head)[^>]*>.*?</\1>", " ", html, flags=re.IGNORECASE | re.DOTALL)
    # Remove all remaining HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Decode common HTML entities
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">") \
               .replace("&nbsp;", " ").replace("&quot;", '"').replace("&#39;", "'")
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    head = (max_chars * 2) // 3
    tail = max_chars - head
    return text[:head] + " ... " + text[-tail:]


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-12, norms)
    return arr / norms


@dataclass
class GlobalVectorIndex:
    """Simple cosine-similarity index over corpus chunks."""

    texts: list[str]
    metadata: list[dict[str, Any]]
    embeddings: np.ndarray
    embedding_model: str

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
        if query_embedding.ndim == 2:
            query_embedding = query_embedding[0]

        q = query_embedding.astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            q_norm = 1e-12
        q = q / q_norm

        scores = self.embeddings @ q
        if len(scores) == 0:
            return []

        k = max(1, min(top_k, len(scores)))
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results: list[dict[str, Any]] = []
        for idx in top_indices.tolist():
            results.append(
                {
                    "chunk_id": int(idx),
                    "text": self.texts[idx],
                    "score": float(scores[idx]),
                    "meta": self.metadata[idx],
                }
            )
        return results

    def save(self, index_path: str | Path) -> None:
        path = Path(index_path)
        path.mkdir(parents=True, exist_ok=True)

        np.save(path / "embeddings.npy", self.embeddings)
        payload = {
            "embedding_model": self.embedding_model,
            "texts": self.texts,
            "metadata": self.metadata,
        }
        (path / "records.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_index(index_path: str | Path) -> GlobalVectorIndex:
    path = Path(index_path)
    if not path.exists():
        raise FileNotFoundError(f"Index path does not exist: {path}")

    embeddings = np.load(path / "embeddings.npy")
    payload = json.loads((path / "records.json").read_text(encoding="utf-8"))
    return GlobalVectorIndex(
        texts=payload["texts"],
        metadata=payload["metadata"],
        embeddings=embeddings.astype(np.float32),
        embedding_model=payload["embedding_model"],
    )


def build_index(
    dataset_path: Optional[str] = None,
    embedding_model: str = "all-MiniLM-L6-v2",
    index_path: Optional[str] = None,
    use_snippet: bool = True,
    limit: Optional[int] = None,
    batch_size: int = 128,
) -> GlobalVectorIndex:
    """
    Build one global index from all rows in the dataset.

    Per the dataset schema (docs/dataset.md) each search result has:
      - page_snippet : short summary (always indexed as a retrieval unit)
      - page_result  : full HTML page (text extracted and indexed as a second chunk)
    Using both greatly increases the chance that the answer appears in retrieved context.
    """
    texts: list[str] = []
    metadata: list[dict[str, Any]] = []

    for ex in load_examples(path=dataset_path, limit=limit):
        interaction_id = ex.get("interaction_id")
        domain = ex.get("domain")
        question_type = ex.get("question_type")

        for sr in ex.get("search_results", []):
            base_meta = {
                "interaction_id": interaction_id,
                "domain": domain,
                "question_type": question_type,
                "page_name": sr.get("page_name"),
                "page_url": sr.get("page_url"),
                "page_last_modified": sr.get("page_last_modified"),
            }

            # -- Chunk 1: page_snippet (short, high-precision for retrieval) --
            snippet = (sr.get("page_snippet") or "").strip()
            if snippet:
                texts.append(snippet)
                metadata.append({**base_meta, "chunk_type": "snippet"})

            # -- Chunk 2: page_result HTML -> stripped plain text -------------
            # Only add when extracted text carries NEW info beyond snippet.
            html = sr.get("page_result") or ""
            if html:
                html_text = _html_to_text(html, max_chars=800)
                # Skip if nearly identical to snippet (dedup heuristic)
                if html_text and html_text[:120].strip() != snippet[:120].strip():
                    texts.append(html_text)
                    metadata.append({**base_meta, "chunk_type": "html"})

    if not texts:
        raise ValueError("No passages found while building corpus index.")

    model = SentenceTransformer(embedding_model)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    vectors = _l2_normalize(vectors)
    index = GlobalVectorIndex(
        texts=texts,
        metadata=metadata,
        embeddings=vectors,
        embedding_model=embedding_model,
    )

    if index_path:
        index.save(index_path)

    return index
