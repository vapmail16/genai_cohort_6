"""Offline end-to-end ingestion tests: real PDF → in-memory Qdrant (no network)."""

import hashlib
import math
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from qdrant_pdf_pipeline import (
    chunk_text_sentences,
    collection_is_hybrid,
    ingest_pdf_to_qdrant,
    scroll_points_with_vectors,
)
from sparse_bm25 import sparse_encode, tokenize

PDF = Path(__file__).resolve().parent.parent / "GDPR_FINAL_EPSU.pdf"


def fake_embed(texts, dim=128):
    """Deterministic hashed bag-of-words embedding (stand-in for MiniLM offline)."""
    out = []
    for t in texts:
        v = [0.0] * dim
        for tok in tokenize(t):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


fake_embed.model_name = "fake-hash-128"


def test_sentence_chunker_keeps_sentences_whole():
    text = "First sentence here. Second one is a bit longer than the first. Third!"
    chunks = chunk_text_sentences(text, chunk_size=45, overlap_sentences=0)
    assert all(c.endswith((".", "!")) for c in chunks)
    assert " ".join(chunks).count("Second one") == 1


def test_sparse_encode_unique_sorted_indices():
    idx, vals = sparse_encode("GDPR article 17 article erasure the of")
    assert idx == sorted(set(idx))
    assert len(idx) == len(vals) == 4  # gdpr, article(x2 → one dim), 17, erasure
    assert sparse_encode("the of and") == ([], [])


@pytest.mark.skipif(not PDF.exists(), reason="sample PDF missing")
@pytest.mark.parametrize("hybrid", [False, True])
def test_ingest_real_pdf_into_memory_qdrant(hybrid):
    client = QdrantClient(":memory:")
    res = ingest_pdf_to_qdrant(
        PDF, collection_name="t", client=client, embed_fn=fake_embed,
        chunking="sentence", hybrid=hybrid, quantization="int8", contextual=True,
    )
    assert res.points_upserted > 10
    assert collection_is_hybrid(client, "t") is hybrid
    rows = scroll_points_with_vectors(client, "t", limit=5)
    p = rows[0]["payload"]
    assert p["source_file"] == PDF.name and p["page"] >= 1
    assert len(p["text"]) == p["char_len"]          # full text stored
    assert rows[0]["dimensions"] == 128


def test_layout_mismatch_raises():
    client = QdrantClient(":memory:")
    from qdrant_pdf_pipeline import ensure_collection
    ensure_collection(client, "c", 8, hybrid=False)
    with pytest.raises(ValueError, match="different layout"):
        ensure_collection(client, "c", 8, hybrid=True)
