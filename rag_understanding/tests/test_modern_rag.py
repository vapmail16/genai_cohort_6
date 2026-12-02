"""
Offline end-to-end tests for the 2026 additions:
  real PDF → vector-app ingestion → in-memory Qdrant → dense / hybrid / rerank-free
  retrieval → generation (LLM stubbed) ; retrieval metrics ; vectorless RAG.
No network: embeddings use a hashed bag-of-words stand-in, the LLM is a stub.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient

import rag_pipeline as rp
import vectorless_rag as vr
from sparse_bm25 import tokenize

ROOT = Path(__file__).resolve().parents[2]
VEC_DIR = ROOT / "vector_db_understanding"
PDF = VEC_DIR / "GDPR_FINAL_EPSU.pdf"


def fake_embed_one(text, dim=128):
    v = [0.0] * dim
    for tok in tokenize(text):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def fake_embed(texts):
    return [fake_embed_one(t) for t in texts]


def fake_chat_response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


@pytest.fixture(scope="module")
def loaded_client():
    if not PDF.exists():
        pytest.skip("sample PDF missing")
    sys.path.insert(0, str(VEC_DIR))
    try:
        from qdrant_pdf_pipeline import ingest_pdf_to_qdrant
    finally:
        sys.path.remove(str(VEC_DIR))
    client = QdrantClient(":memory:")
    for name, hybrid in (("dense_c", False), ("hybrid_c", True)):
        ingest_pdf_to_qdrant(PDF, collection_name=name, client=client, embed_fn=fake_embed,
                             chunking="sentence", hybrid=hybrid)
    return client


# ── retrieval ────────────────────────────────────────────────────────────────

def test_dense_retrieval_returns_full_text_and_page(loaded_client):
    chunks = rp.retrieve_chunks(loaded_client, "dense_c", fake_embed_one("right to erasure"), top_k=3)
    assert len(chunks) == 3
    assert all(c.page and c.page >= 1 for c in chunks)
    assert all(c.source_file == PDF.name for c in chunks)
    assert any(len(c.text) > 200 for c in chunks)   # not truncated to the 200-char preview


def test_named_vector_detection(loaded_client):
    assert rp._dense_using(loaded_client, "dense_c") is None
    assert rp._dense_using(loaded_client, "hybrid_c") == "dense"
    # dense search on a hybrid collection must work (uses named vector)
    assert rp.retrieve_chunks(loaded_client, "hybrid_c", fake_embed_one("consent"), top_k=2)


def test_hybrid_and_sparse_retrieval(loaded_client):
    q = "notification of a personal data breach to the supervisory authority"
    hy = rp.retrieve_hybrid(loaded_client, "hybrid_c", q, fake_embed_one(q), top_k=5)
    sp = rp.retrieve_sparse(loaded_client, "hybrid_c", q, top_k=5)
    assert len(hy) == 5 and len(sp) == 5
    assert all("breach" in c.text.lower() for c in sp[:2])


def test_hybrid_with_filter(loaded_client):
    q = "consent"
    hy = rp.retrieve_hybrid(loaded_client, "hybrid_c", q, fake_embed_one(q), top_k=3,
                            filter_by={"source_file": "other.pdf"})
    assert hy == []


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_run_rag_end_to_end(loaded_client, mode):
    coll = "dense_c" if mode == "dense" else "hybrid_c"
    seen = {}

    def chat(messages, model="gpt-4o-mini", api_key=None):
        seen["prompt"] = messages[-1]["content"]
        return fake_chat_response("Breaches must be notified within 72 hours [1].")

    with patch.object(rp, "embed_query", side_effect=lambda q, model_name=None: fake_embed_one(q)), \
         patch.object(rp, "openai_chat", side_effect=chat):
        res = rp.run_rag("When must a data breach be notified?", qdrant_url=":memory:", api_key=None,
                         openai_api_key="sk-test", collection=coll, top_k=4, retrieval=mode,
                         client=loaded_client)
    assert not res.retrieval_empty and len(res.chunks) == 4
    assert "72 hours" in res.answer
    assert "page" in seen["prompt"] and res.chunks[0].text[:50] in seen["prompt"]


def test_run_rag_rejects_bad_mode():
    with pytest.raises(ValueError):
        rp.run_rag("q", qdrant_url=":memory:", api_key=None, openai_api_key="k", retrieval="magic")


# ── retrieval metrics ────────────────────────────────────────────────────────

def test_metrics_math():
    assert rp.recall_at_k([1, 2, 3], {3, 9}, 3) == 0.5
    assert rp.reciprocal_rank([5, 7, 3], {3}) == pytest.approx(1 / 3)
    assert rp.ndcg_at_k([3, 1], {3}, 2) == 1.0
    assert rp.ndcg_at_k([1, 2], {9}, 2) == 0.0
    # duplicate page ids (several chunks from one relevant page) must not push nDCG above 1
    assert rp.ndcg_at_k([3, 3, 3], {3}, 3) == 1.0


def test_evaluate_retriever(loaded_client):
    def fn(q):
        return rp.retrieve_hybrid(loaded_client, "hybrid_c", q, fake_embed_one(q), top_k=5)
    target = fn("personal data breach notification")[0].page
    res = rp.evaluate_retriever([{"question": "personal data breach notification", "relevant": [target]}],
                                fn, k=5, key="page")
    assert res["mrr"] == 1.0 and res["recall@k"] == 1.0


# ── vectorless RAG ───────────────────────────────────────────────────────────

PAGES = [
    (1, "1. Definitions\nBorrower means ACME Ltd. Leverage means Net Debt to EBITDA."),
    (2, "2. Financial Covenants\n2.1 Leverage Ratio\nLeverage shall not exceed 3.5x on any test date."),
    (3, "2.2 Interest Cover\nInterest cover shall be at least 4.0x.\n3. Events of Default\nNon-payment is an event of default."),
]


def test_build_tree_detects_headings():
    nodes = vr.build_doc_tree(PAGES, min_node_chars=0)
    titles = [n.title for n in nodes]
    assert "2.1 Leverage Ratio" in titles and "3. Events of Default" in titles
    assert nodes[0].node_id == "N001"


def test_build_tree_falls_back_to_pages():
    nodes = vr.build_doc_tree([(1, "plain text with no headings at all"), (2, "more plain text")])
    assert [n.title for n in nodes] == ["Page 1", "Page 2"]


def test_bm25_mode_no_llm_retrieval():
    nodes = vr.build_doc_tree(PAGES, min_node_chars=0)
    res = vr.run_vectorless_rag("maximum leverage ratio", nodes, lambda m: "3.5x [N003, p.2]", mode="bm25")
    assert res.nodes[0].title == "2.1 Leverage Ratio"
    assert res.scores and res.answer.startswith("3.5x")


def test_tree_mode_uses_llm_selection():
    nodes = vr.build_doc_tree(PAGES, min_node_chars=0)
    target = next(n for n in nodes if n.title == "2.2 Interest Cover")
    calls = []

    def llm(messages):
        calls.append(messages[0]["content"])
        if len(calls) == 1:
            assert "Table of contents" in messages[0]["content"]
            return json.dumps({"reasoning": "Interest cover lives in 2.2", "node_ids": [target.node_id]})
        return "At least 4.0x [%s, p.3]" % target.node_id

    res = vr.run_vectorless_rag("minimum interest cover?", nodes, llm, mode="tree")
    assert [n.node_id for n in res.nodes] == [target.node_id]
    assert "4.0x" in res.answer and "Interest cover" in res.reasoning


def test_tree_mode_falls_back_on_bad_json():
    nodes = vr.build_doc_tree(PAGES, min_node_chars=0)
    res = vr.run_vectorless_rag("events of default non-payment", nodes,
                                lambda m: "not json", mode="tree", top_k=1)
    assert "fell back" in res.reasoning and res.nodes[0].title == "3. Events of Default"


@pytest.mark.skipif(not PDF.exists(), reason="sample PDF missing")
def test_vectorless_on_real_pdf():
    nodes = vr.pdf_to_tree(PDF)
    assert len(nodes) > 5
    hits = vr.BM25Index(nodes).search("data breach notification", top_k=3)
    assert hits and "breach" in hits[0][0].text.lower()
