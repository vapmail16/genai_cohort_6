"""
vectorless_rag.py — RAG WITHOUT embeddings or a vector database
================================================================
What students learn:
  - Retrieval does not have to mean "vectors". Two vectorless families:

    1. LEXICAL (BM25) — classic search-engine ranking over keyword statistics.
       Zero GPUs, zero embedding model, fully explainable ("matched: 'Article 17'").

    2. REASONING-BASED / TREE SEARCH (PageIndex-style, 2025) — build a
       table-of-contents tree of the document, show the TREE (titles + short
       summaries) to the LLM, and let the LLM *reason* about which sections to
       open — the way a human analyst uses a contents page. Then read those
       sections in full and answer with section/page citations.

  - Why it matters: long, structured documents (credit agreements, prospectuses,
    regulations, 10-Ks) are organised by sections; similarity ≠ relevance.
    "What is the margin step-down after leverage < 3.0x?" lives in ONE clause
    that a chunk-similarity search may rank below 20 near-duplicates.

  - Trade-offs (be honest with stakeholders):
      + explainable retrieval path, no chunking artefacts, no re-embedding on
        model change, no vector infra
      - extra LLM call(s) per query (latency + cost), weaker on huge corpora
        of many small unrelated docs, depends on a good document structure

Pipeline (tree mode):
    PDF pages → build_doc_tree() → [node: id, title, pages, summary, text]
        → llm_select_nodes(query, tree)   (LLM reads TOC, returns node ids + reasoning)
            → answer_from_nodes()         (LLM answers from FULL section text)

Everything LLM-related goes through an injectable `llm(messages) -> str`
so tests and offline demos can run without an API key.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from sparse_bm25 import tokenize

LLM = Callable[[list[dict]], str]


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class DocNode:
    node_id: str
    title: str
    page_start: int
    page_end: int
    text: str
    level: int = 1
    summary: str = ""

    def toc_line(self) -> str:
        pages = f"p.{self.page_start}" if self.page_start == self.page_end else f"pp.{self.page_start}-{self.page_end}"
        return f"[{self.node_id}] {'  ' * (self.level - 1)}{self.title} ({pages}) — {self.summary}"


@dataclass
class VectorlessResult:
    query: str
    mode: str                       # "tree" | "bm25"
    nodes: list[DocNode]
    reasoning: str
    answer: str
    scores: dict[str, float] = field(default_factory=dict)


# ── Step 1: Build a document tree from page text ─────────────────────────────

# Headings typical of legal / regulatory / financial documents
_HEADING_PATTERNS = [
    (1, re.compile(r"^(chapter|part|section|schedule|annex|appendix)\s+[\dIVXLC]+[A-Z]?\b.{0,90}$", re.I)),
    (1, re.compile(r"^article\s+\d+[a-z]?\b.{0,50}$", re.I)),
    (1, re.compile(r"^\d{1,2}\.\s+[A-Z][^.]{2,80}$")),             # "4. Financial Covenants"
    (2, re.compile(r"^\d{1,2}\.\d{1,2}\.?\s+[A-Z][^.]{2,80}$")),    # "4.2 Leverage Ratio"
    (1, re.compile(r"^[A-Z][A-Z0-9 ,&()'\-]{5,80}$")),              # "DEFINITIONS AND INTERPRETATION"
]


def _heading_level(line: str) -> int | None:
    line = line.strip()
    if len(line) < 4 or len(line) > 100 or line.endswith((",", ";")):
        return None
    for level, pat in _HEADING_PATTERNS:
        if pat.match(line):
            return level
    return None


def _summarize(text: str, max_chars: int = 160) -> str:
    """Cheap extractive summary: first sentence(s) up to max_chars."""
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= max_chars:
        return flat
    cut = flat[:max_chars]
    return cut[: cut.rfind(" ")] + "…" if " " in cut else cut + "…"


def build_doc_tree(
    pages: list[tuple[int, str]],
    *,
    max_node_chars: int = 6000,
    min_node_chars: int = 200,
) -> list[DocNode]:
    """
    Walk the pages line by line; every detected heading starts a new node.
    Falls back to one node per page when the document has no detectable headings.
    Long sections are split into "(cont.)" parts, each with its OWN page range,
    so page citations stay accurate.
    """
    nodes: list[DocNode] = []
    state = {"title": "Front matter", "level": 1, "lines": []}  # lines: [(page, text)]

    def flush() -> None:
        lines = state["lines"]
        if not lines:
            return
        text = "\n".join(t for _, t in lines).strip()
        if nodes and len(text) < min_node_chars:
            prev = nodes[-1]  # merge tiny fragments into the previous node
            prev.text += "\n" + state["title"] + "\n" + text
            prev.page_end = max(prev.page_end, lines[-1][0])
            return
        part: list[tuple[int, str]] = []
        size, n_part = 0, 0

        def emit() -> None:
            nonlocal part, size, n_part
            if not part:
                return
            n_part += 1
            nodes.append(DocNode(
                node_id="",
                title=state["title"] if n_part == 1 else f"{state['title']} (cont. {n_part})",
                page_start=part[0][0], page_end=part[-1][0],
                text="\n".join(t for _, t in part), level=state["level"],
            ))
            part, size = [], 0

        for pg, line in lines:
            if size + len(line) > max_node_chars:
                emit()
            part.append((pg, line))
            size += len(line) + 1
        emit()

    found_heading = False
    for page_no, page_text in pages:
        for raw in page_text.splitlines():
            line = raw.strip()
            if not line:
                continue
            level = _heading_level(line)
            if level is not None:
                found_heading = True
                flush()
                state.update(title=line, level=level, lines=[])
                continue
            state["lines"].append((page_no, line))
    flush()

    if not found_heading:  # unstructured doc → one node per page
        nodes = [DocNode("", f"Page {p}", p, p, t.strip()) for p, t in pages if t.strip()]

    for i, n in enumerate(nodes, start=1):
        n.node_id = f"N{i:03d}"
        n.summary = _summarize(n.text)
    return nodes


def render_toc(nodes: list[DocNode], max_lines: int = 400) -> str:
    """The 'map' the LLM navigates — titles, page ranges, one-line summaries."""
    return "\n".join(n.toc_line() for n in nodes[:max_lines])


# ── Step 2a: Lexical vectorless retrieval — BM25 (Okapi) ─────────────────────

class BM25Index:
    """Pure-Python BM25 over DocNodes (k1=1.5, b=0.75). No embeddings anywhere."""

    def __init__(self, nodes: list[DocNode], k1: float = 1.5, b: float = 0.75):
        self.nodes, self.k1, self.b = nodes, k1, b
        self.docs = [Counter(tokenize(n.title + " " + n.text)) for n in nodes]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[DocNode, float]]:
        q = tokenize(query)
        scored = []
        for node, tf, dl in zip(self.nodes, self.docs, self.lengths):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            if s > 0:
                scored.append((node, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


# ── Step 2b: Reasoning-based tree search (PageIndex-style) ───────────────────

_SELECT_PROMPT = """You are an expert analyst navigating a long document using its table of contents.

Table of contents (node id, title, pages, short summary):
{toc}

Question: {query}

Think about which sections a careful human expert would open to answer the question
(definitions, the main clause, and any exceptions or cross-referenced sections).
Pick at most {max_nodes} node ids.

Return ONLY valid JSON, no markdown:
{{"reasoning": "<2-3 sentences on why these sections>", "node_ids": ["N001", "N002"]}}"""

_ANSWER_PROMPT = """Answer the question using ONLY the document sections below.
Cite sections as [node id, page] after each claim. If the sections do not contain
the answer, say so plainly.

{sections}

Question: {query}
Answer:"""


def _parse_json(content: str) -> dict:
    content = (content or "").strip()
    if content.startswith("```"):
        content = content.strip("`")
        content = content[4:] if content.lower().startswith("json") else content
    m = re.search(r"\{.*\}", content, re.S)
    return json.loads(m.group(0) if m else content)


def llm_select_nodes(
    query: str,
    nodes: list[DocNode],
    llm: LLM,
    max_nodes: int = 3,
) -> tuple[list[DocNode], str]:
    """
    Ask the LLM to pick sections from the TOC. Falls back to BM25 if the LLM
    returns something unparseable or ids that don't exist (robustness matters
    in production — never let a bad JSON blob kill the request).
    """
    by_id = {n.node_id: n for n in nodes}
    try:
        parsed = _parse_json(llm([{"role": "user", "content": _SELECT_PROMPT.format(
            toc=render_toc(nodes), query=query, max_nodes=max_nodes)}]))
        chosen = [by_id[i] for i in parsed.get("node_ids", []) if i in by_id][:max_nodes]
        reasoning = str(parsed.get("reasoning", ""))
        if chosen:
            return chosen, reasoning
    except Exception:
        pass
    hits = BM25Index(nodes).search(query, top_k=max_nodes)
    return [n for n, _ in hits], "LLM selection failed — fell back to BM25 keyword ranking."


def answer_from_nodes(query: str, nodes: list[DocNode], llm: LLM) -> str:
    sections = "\n\n---\n\n".join(
        f"[{n.node_id}, p.{n.page_start}] {n.title}\n{n.text}" for n in nodes
    )
    return llm([{"role": "user", "content": _ANSWER_PROMPT.format(sections=sections, query=query)}])


# ── Step 3: One-call entry point ─────────────────────────────────────────────

def run_vectorless_rag(
    query: str,
    nodes: list[DocNode],
    llm: LLM,
    *,
    mode: str = "tree",
    top_k: int = 3,
) -> VectorlessResult:
    """mode="tree" (LLM navigates the TOC) or mode="bm25" (keyword ranking)."""
    if not query.strip():
        raise ValueError("Query cannot be empty")
    if not nodes:
        raise ValueError("Document tree is empty — build it from a PDF first")
    if mode == "tree":
        chosen, reasoning = llm_select_nodes(query, nodes, llm, max_nodes=top_k)
        scores: dict[str, float] = {}
    elif mode == "bm25":
        hits = BM25Index(nodes).search(query, top_k=top_k)
        chosen = [n for n, _ in hits]
        scores = {n.node_id: round(s, 3) for n, s in hits}
        reasoning = "BM25 keyword ranking (no LLM used for retrieval)."
    else:
        raise ValueError("mode must be 'tree' or 'bm25'")
    answer = answer_from_nodes(query, chosen, llm) if chosen else \
        "No section matched the question."
    return VectorlessResult(query, mode, chosen, reasoning, answer, scores)


def openai_llm(api_key: str | None = None, model: str = "gpt-4o-mini") -> LLM:
    """Adapter: rag_pipeline.openai_chat → simple llm(messages) -> str."""
    from rag_pipeline import openai_chat

    def _call(messages: list[dict]) -> str:
        return openai_chat(messages, model=model, api_key=api_key).choices[0].message.content
    return _call


def pdf_to_tree(source) -> list[DocNode]:
    """Convenience: PDF path/bytes → document tree."""
    from io import BytesIO
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(source) if isinstance(source, bytes) else str(source)) \
        if isinstance(source, (bytes, str)) else PdfReader(source)
    pages = [(i, p.extract_text() or "") for i, p in enumerate(reader.pages, start=1)]
    return build_doc_tree([(i, t) for i, t in pages if t.strip()])
