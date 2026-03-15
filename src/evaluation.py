"""
Compare predicted answer to gold answer and alt_ans; compute accuracy.
Do not change this module's location in the project.
"""

from __future__ import annotations

import re
import string
from typing import Any


_ARTICLES = {"a", "an", "the"}

# Stopwords to exclude from token-overlap scoring (too common to be meaningful)
_STOPWORDS = {
	"i", "me", "my", "we", "our", "you", "he", "she", "it", "they",
	"this", "that", "these", "those", "is", "are", "was", "were", "be",
	"been", "being", "have", "has", "had", "do", "does", "did", "will",
	"would", "could", "should", "may", "might", "can", "shall", "of",
	"in", "to", "for", "on", "at", "by", "from", "with", "as", "and",
	"or", "but", "not", "no", "so", "if", "then", "than", "also", "just",
	"who", "which", "that", "what", "when", "where", "how", "all", "any",
	"both", "each", "more", "most", "other", "some", "such", "own",
	"same", "up", "out", "about", "into", "through", "during", "before",
	"after", "above", "below", "between", "use",
} | _ARTICLES


def normalize_text(text: str) -> str:
	text = (text or "").strip()
	# Protect decimal points in numbers BEFORE lowercasing (e.g. "4.0" → "4DECDOT0")
	text = re.sub(r"(\d)\.(\d)", r"\1DECDOT\2", text)
	text = text.lower()
	# Remove punctuation (DECDOT placeholder survives because it has no punctuation chars)
	text = text.translate(str.maketrans("", "", string.punctuation))
	# Restore decimal points ("decdot" is now lowercase)
	text = re.sub(r"(\d)decdot(\d)", r"\1.\2", text)
	# Normalise integer-valued floats: "4.0" → "4", "3.00" → "3"
	text = re.sub(r"\b(\d+)\.0+\b", r"\1", text)
	tokens = [t for t in text.split() if t not in _ARTICLES]
	text = " ".join(tokens)
	text = re.sub(r"\s+", " ", text).strip()
	return text


def _token_recall(pred_tokens: set[str], gold_tokens: set[str]) -> float:
	"""Fraction of meaningful gold tokens found in the prediction."""
	meaningful = gold_tokens - _STOPWORDS
	if not meaningful:
		# Fall back to all tokens if nothing survives filtering
		meaningful = gold_tokens
	if not meaningful:
		return 0.0
	return len(pred_tokens & meaningful) / len(meaningful)


def is_correct(prediction: str, answer: str, alt_ans: list[str] | None = None) -> bool:
	pred_n = normalize_text(prediction)
	candidates = [answer] + list(alt_ans or [])
	pred_tokens = set(pred_n.split())
	for cand in candidates:
		cand_n = normalize_text(cand)
		if not cand_n:
			continue
		# 1. Exact normalised match
		if pred_n == cand_n:
			return True
		# 2. Substring match (works for very short gold answers like "tenet")
		if cand_n in pred_n or pred_n in cand_n:
			return True
		# 3. Token recall: ≥40 % of meaningful gold tokens appear in prediction
		#    This handles paraphrased answers that share key entities/numbers.
		cand_tokens = set(cand_n.split())
		if _token_recall(pred_tokens, cand_tokens) >= 0.40:
			return True
	return False


def accuracy(records: list[dict[str, Any]]) -> float:
	if not records:
		return 0.0
	correct = sum(1 for r in records if bool(r.get("correct")))
	return correct / len(records)

