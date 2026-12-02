"""The code shown on the 📡 What's new pages must actually run, and the demos must compute sensible numbers."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import whats_new_2026 as wn  # noqa: E402


def _run(code: str) -> dict:
    ns: dict = {}
    exec(compile(code, "<snippet>", "exec"), ns)
    return ns


def test_quantization_snippet_runs():
    ns = _run(wn.QUANT_CODE)
    assert ns["client"].collection_exists("docs_int8") and ns["client"].collection_exists("docs_binary")


def test_late_interaction_snippet_runs():
    ns = _run(wn.LATE_CODE)
    assert len(ns["hits"]) == 1


def test_relevance_feedback_snippet_prefers_positive_example():
    ns = _run(wn.FEEDBACK_CODE)
    names = [h.payload["name"] for h in ns["hits"]]
    assert names[0] == "Django engineer"          # closest to the 👍 Python backend dev
    assert "Graphic designer" not in names[:2]    # pushed away by 👎


def test_enterprise_snippet_runs_against_memory_client():
    code = wn.ENTERPRISE_CODE.replace(
        'client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"])',
        'client = QdrantClient(":memory:")',
    ).replace('client.create_snapshot(collection_name="contracts")', "")  # snapshots need a server
    ns = _run(code)
    assert ns["hits"] == []


def test_vectorless_snippet_with_fake_llm():
    ns = _run(wn.VECTORLESS_CODE)
    calls = []

    def fake_llm(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps({"node_ids": ["7.3"], "reasoning": "margin table"})
        return "2.25% (7.3)"

    out = ns["answer"]("margin below 3.0x?", ns["tree"], {"7.3": "Below 3.0x: 2.25%"}, fake_llm)
    assert out == "2.25% (7.3)" and "Below 3.0x" in calls[1]


def test_rrf_rewards_items_in_both_lists():
    fused = wn._rrf([["a", "b", "c"], ["c", "d", "a"]])
    assert fused[0][0] in {"a", "c"} and round(fused[0][1], 4) == round(1 / 61 + 1 / 63, 4)


def test_quant_experiment_rescoring_helps():
    df = wn._quant_experiment(2000, 128, 3).set_index("format")
    assert df.loc["float32 (exact)", "recall@10"] == 1.0
    assert df.loc["int8", "recall@10"] > 0.8
    assert df.loc["binary + rescore (3× candidates)", "recall@10"] >= df.loc["binary", "recall@10"]


@pytest.mark.slow
def test_hybrid_snippet_runs():
    ns = _run(wn.HYBRID_CODE)
    assert ns["hits"] and "E1042" in ns["hits"][0].payload["text"]
