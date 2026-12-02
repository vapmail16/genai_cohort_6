"""Code samples shown on the 🧭 Evolution era pages must actually run and print what the page claims."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolution_databases as db  # noqa: E402
import evolution_embeddings as emb  # noqa: E402
import evolution_indexes as idx  # noqa: E402


def _run(code: str) -> dict:
    ns: dict = {}
    exec(compile(code, "<snippet>", "exec"), ns)
    return ns


def test_tfidf_snippet_gives_zero_for_synonym():
    ns = _run(emb.TFIDF_CODE)
    from sklearn.metrics.pairwise import cosine_similarity
    scores = cosine_similarity(ns["query"], ns["X"])[0]
    assert scores[1] == 0 and scores[0] > 0


def test_brute_force_snippet():
    ns = _run(idx.BRUTE_CODE)
    assert ns["brute_force_search"](ns["vectors"], ns["query"])[0] == 42 and ns["hits"][0].id == 42


def test_lsh_snippet_finds_query_itself():
    ns = _run(idx.LSH_CODE)
    assert ns["lsh_search"](ns["vectors"], ns["planes"], ns["buckets"], ns["vectors"][7])[0] == 7


def test_ivf_snippet_finds_query_itself():
    ns = _run(idx.IVF_CODE)
    assert ns["ivf_search"](ns["X"], ns["C"], ns["assign"], ns["X"][3])[0] == 3


def test_hnsw_and_disk_snippets_run():
    assert _run(idx.HNSW_CODE)["client"].collection_exists("docs")
    assert _run(idx.DISK_CODE)["client"].collection_exists("big_docs")


def test_qdrant_crud_snippet():
    ns = _run(db.QDRANT_CRUD_CODE)
    assert [h.payload["name"] for h in ns["hits"]] == ["Road running shoe"]
    assert ns["client"].count("products").count == 2


def test_multistage_snippet_ranks_query_first():
    assert _run(db.MULTISTAGE_CODE)["hits"][0].id == 5


def test_edge_snippet_persists():
    assert _run(db.EDGE_CODE)["client"].count("notes").count == 1


def test_ivf_demo_recall_rises_with_nprobe():
    X, Q = idx.make_data(2000, 32)
    truth = [idx.exact_topk(X, q, 10) for q in Q]
    C, asg = idx._kmeans(X, 40)
    def run(npb):
        out = []
        for q in Q:
            cand = np.where(np.isin(asg, np.argsort(-(C @ q))[:npb]))[0]
            out.append(cand[np.argsort(-(X[cand] @ q))[:10]])
        return idx.recall(out, truth)
    assert run(8) >= run(1) and run(40) == 1.0


def test_greedy_walk_reaches_nearest_with_enough_links():
    rng = np.random.default_rng(7)
    pts = rng.uniform(0, 10, size=(150, 2))
    d2 = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nbrs = np.argsort(d2, axis=1)[:, :8]
    q = np.array([8.5, 8.0])
    path = idx._greedy_walk(pts, nbrs, 0, q)
    assert len(path) > 1 and np.sum((pts[path[-1]] - q) ** 2) <= np.sum((pts[path[0]] - q) ** 2)


@pytest.mark.slow
def test_sbert_and_bert_snippets():
    ns = _run(emb.SBERT_CODE)
    sims = ns["emb"] @ ns["emb"].T
    assert sims[0, 1] > sims[0, 2]
    ns = _run(emb.BERT_CODE)
    assert float(ns["cos"]) < 0.95
