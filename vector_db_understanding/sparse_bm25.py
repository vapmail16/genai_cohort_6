"""
sparse_bm25.py — Dependency-free sparse (keyword) vectors for hybrid search
===========================================================================
What students learn:
  - A *sparse* vector is a keyword fingerprint: most dimensions are zero,
    only the words that appear in the text get a value.
  - Dense vectors (MiniLM, OpenAI, Qwen3...) capture MEANING.
    Sparse vectors capture EXACT TERMS (product codes, clause numbers, names).
  - Hybrid search = dense + sparse, fused with Reciprocal Rank Fusion (RRF).

How it works:
  1. Tokenise text → lowercase words (stop-words removed).
  2. Hash each word to a stable integer id (crc32) → the "dimension".
  3. Value = BM25 term-frequency saturation:  tf * (k1 + 1) / (tf + k1)
  4. Qdrant applies the IDF part server-side when the sparse vector is created
     with `modifier=IDF`, so together we get a BM25-style score.

NOTE: this file is intentionally identical in vector_db_understanding/ and
rag_understanding/ — ingestion and querying MUST use the same encoder.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

STOP_WORDS = frozenset(
    """a an and are as at be but by for from has have if in into is it its of on or
    such that the their then there these they this to was were will with what which
    who whom how when where why do does did not no can could should would may might
    shall i you he she we our your his her them than so also any all""".split()
)

K1 = 1.2  # BM25 term-frequency saturation constant


def tokenize(text: str) -> list[str]:
    """Lowercase, split into word tokens, drop stop-words and 1-char tokens."""
    return [
        t for t in _TOKEN_RE.findall((text or "").lower())
        if len(t) > 1 and t not in STOP_WORDS
    ]


def token_id(token: str) -> int:
    """Stable hash of a token → sparse dimension index (fits in uint32)."""
    return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF


def sparse_encode(text: str) -> tuple[list[int], list[float]]:
    """
    Encode text as (indices, values) for a Qdrant SparseVector.
    Returns empty lists for empty / stop-word-only text.
    """
    counts = Counter(tokenize(text))
    if not counts:
        return [], []
    merged: dict[int, float] = {}
    for tok, tf in counts.items():
        idx = token_id(tok)
        # Sum on (very rare) hash collisions so indices stay unique
        merged[idx] = merged.get(idx, 0.0) + tf * (K1 + 1) / (tf + K1)
    indices = sorted(merged)
    return indices, [merged[i] for i in indices]
