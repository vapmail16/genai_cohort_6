"""
modern_rag_pages.py — 2026 additions to the RAG tutorial
=========================================================
Three Streamlit pages:
  show_rag_evolution()     🧭 RAG evolution journey (2020 → 2026) + tech radar + decision guide
  show_modern_retrieval()  🔀 Hybrid search + retrieval evaluation (live, Qdrant)
  show_vectorless_rag()    🌳 Vectorless RAG — BM25 and reasoning-based tree search (live, OpenAI)
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from teaching_helpers import plain_english


# ═══════════════════════════════════════════════════════════════════════════════
# 🧭 EVOLUTION JOURNEY
# ═══════════════════════════════════════════════════════════════════════════════

RAG_TIMELINE = [
    # (year, stage, what changed, why it mattered)
    ("1994–2010s", "Keyword search", "TF-IDF → BM25 ranking in Lucene / Elasticsearch",
     "Exact-term matching; still unbeaten for IDs, clause numbers, codes"),
    ("2018–2019", "Neural embeddings", "BERT (2018), Sentence-BERT (2019)",
     "Text → dense vectors that capture meaning, not just words"),
    ("2020", "RAG is named", "Lewis et al. (Facebook AI) 'Retrieval-Augmented Generation'; DPR; ColBERT",
     "Retriever + generator trained together; late interaction appears"),
    ("2022", "HyDE", "Gao et al. — embed a hypothetical answer instead of the question",
     "First popular 'query transformation' trick"),
    ("2023", "Naive RAG boom", "ChatGPT era: chunk → embed → top-k → stuff prompt (LangChain, LlamaIndex)",
     "Fast to build; brittle on real enterprise documents"),
    ("2023", "Advanced RAG", "Query rewriting, hybrid search, cross-encoder re-ranking, Self-RAG",
     "Retrieval quality becomes the main lever"),
    ("2024", "Corrective & Graph RAG", "CRAG (grade then re-retrieve); Microsoft GraphRAG (entity graph + community summaries)",
     "Self-checking retrieval; 'global' questions across a whole corpus"),
    ("2024", "Contextual retrieval & multimodal", "Anthropic Contextual Retrieval (chunk + situating context); ColPali (retrieve page images)",
     "Fewer retrieval failures; tables/charts searchable without OCR"),
    ("2024–2025", "Agentic RAG", "LLM plans, calls retrieval as a TOOL (MCP, Nov 2024), iterates, verifies",
     "Multi-hop questions; retrieval becomes one tool among many"),
    ("2025", "Vectorless / reasoning RAG", "PageIndex-style: LLM navigates a document's table of contents",
     "No embeddings for long structured docs; explainable path"),
    ("2026", "Production-grade retrieval", "Hybrid + rerank by default; multimodal embeddings; relevance feedback; quantization; GPU indexing; eval-driven tuning",
     "Focus shifts to governance, cost, latency, measurable quality"),
]

TECH_RADAR = [
    # (technique, ring, layer, one-liner)
    ("Hybrid search (dense + BM25, RRF)", "Adopt", "Retrieval", "Default for enterprise docs — catches exact terms dense misses"),
    ("Cross-encoder re-ranking", "Adopt", "Retrieval", "Over-fetch 20–50, re-score, keep 5"),
    ("Metadata filters / entitlements", "Adopt", "Governance", "Filter BEFORE similarity — access control, tenant, date"),
    ("Retrieval eval set (recall@k, MRR)", "Adopt", "Quality", "20–50 labelled questions; re-run on every change"),
    ("Sentence/structure-aware chunking", "Adopt", "Ingestion", "Whole sentences/sections; keep page + section metadata"),
    ("Contextual chunk enrichment", "Trial", "Ingestion", "Prepend doc/section context before embedding"),
    ("Quantization (int8 / binary / Qdrant TurboQuant)", "Trial", "Infra", "2–32× less memory; rescore with originals"),
    ("Matryoshka embeddings (shortened dims)", "Trial", "Embeddings", "Trade a little quality for big storage savings"),
    ("Late interaction (ColBERT / ColPali multi-vector)", "Trial", "Retrieval", "Token-level matching; page-image retrieval"),
    ("Multimodal embeddings (text+image+PDF)", "Trial", "Embeddings", "e.g. Gemini Embedding 2 — one space for all media"),
    ("Vectorless tree-search RAG", "Trial", "Retrieval", "Long structured docs: agreements, prospectuses, regulation"),
    ("Agentic RAG over MCP tools", "Trial", "Orchestration", "Retrieval as a tool; multi-hop; needs guardrails + tracing"),
    ("GraphRAG", "Assess", "Retrieval", "Powerful for cross-document 'global' questions; costly to build"),
    ("Relevance feedback queries", "Assess", "Retrieval", "Steer results with liked/disliked examples (Qdrant 1.17+)"),
    ("Long-context 'stuff everything'", "Assess", "Generation", "Fine for one doc; cost/latency/recall issues at scale"),
]


def show_rag_evolution() -> None:
    st.markdown("## 🧭 RAG Evolution Journey — 2020 → 2026")
    plain_english(
        "Each step in RAG's history fixed the previous step's biggest weakness: keyword search missed meaning → "
        "embeddings; embeddings missed exact terms → hybrid search; retrieved chunks were noisy → reranking; "
        "single searches weren't enough → agents that decide what to search next.",
    )
    with st.expander("📖 Glossary for this page"):
        st.markdown("""
- **BM25** — classic keyword search scoring (smart Ctrl+F)
- **Dense / sparse vectors** — meaning-based embedding vs keyword-based vector
- **RRF (Reciprocal Rank Fusion)** — merges ranked lists by position: items near the top of several lists win
- **Reranker / cross-encoder** — a slower model that reads question + passage together to re-order results
- **HyDE** — search with a hypothetical answer written by the LLM instead of the short question
- **GraphRAG** — builds a graph of entities and relationships to answer "big picture" questions
- **Late interaction (ColBERT) / ColPali** — one vector per token or per page-image patch for precise matching
- **Matryoshka** — embeddings that can be shortened (e.g. 3072 → 512 numbers) with little quality loss
- **MCP** — Model Context Protocol: a standard way to plug tools and data sources into an LLM
""")
    st.markdown(
        "How retrieval-augmented generation evolved, what each stage fixed, and what a "
        "**production** RAG system looks like today."
    )

    tabs = st.tabs(["📈 Timeline", "🧱 Naive → Advanced → Agentic", "📡 2026 Tech Radar",
                    "🧭 Which approach when?", "🏦 Enterprise / banking lens"])

    with tabs[0]:
        df = pd.DataFrame(RAG_TIMELINE, columns=["When", "Stage", "What changed", "Why it mattered"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(len(df))), y=[0] * len(df), mode="markers+text",
            marker=dict(size=18, color=list(range(len(df))), colorscale="Viridis"),
            text=df["Stage"], textposition=["top center" if i % 2 == 0 else "bottom center" for i in range(len(df))],
            hovertext=df["When"] + " — " + df["What changed"], hoverinfo="text",
        ))
        fig.update_layout(height=300, showlegend=False, xaxis=dict(visible=False),
                          yaxis=dict(visible=False, range=[-1, 1]), margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df, use_container_width=True, hide_index=True)

    with tabs[1]:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("#### 1️⃣ Naive RAG (2023)")
            st.code("chunk(400 chars)\n→ embed\n→ top-k cosine\n→ stuff into prompt\n→ answer", language="text")
            st.error("Cut sentences, missed exact terms, no citations, no eval.")
        with c2:
            st.markdown("#### 2️⃣ Advanced RAG (2023–24)")
            st.code("structure-aware chunks + metadata\n→ query rewrite / HyDE\n→ hybrid (dense+BM25, RRF)\n"
                    "→ cross-encoder rerank\n→ grounded prompt + citations\n→ eval (recall@k, faithfulness)",
                    language="text")
            st.success("What this repo's Live RAG Demo now implements.")
        with c3:
            st.markdown("#### 3️⃣ Agentic RAG (2025–26)")
            st.code("LLM plans\n→ chooses tools (vector search, SQL,\n   tree search, web, MCP servers)\n"
                    "→ reads, checks gaps, re-queries\n→ answers with evidence trail", language="text")
            st.warning("Most capable; needs tracing, budgets and guardrails.")
        st.info("This tutorial: **Live RAG Demo** = advanced RAG; **🔀 Hybrid search & eval** = retrieval "
                "quality; **🌳 Vectorless RAG** = reasoning-based retrieval; **🚀 Advanced RAG** = production patterns.")

    with tabs[2]:
        radar = pd.DataFrame(TECH_RADAR, columns=["Technique", "Ring", "Layer", "Why"])
        ring = st.multiselect("Show rings", ["Adopt", "Trial", "Assess"], default=["Adopt", "Trial", "Assess"])
        st.dataframe(radar[radar["Ring"].isin(ring)], use_container_width=True, hide_index=True)
        st.caption("Adopt = default for new builds · Trial = use where it fits, measure · Assess = watch / prototype")

    with tabs[3]:
        need = st.selectbox("What does the use case look like?", [
            "Many short documents (FAQs, tickets, emails)",
            "A few long structured documents (credit agreements, prospectuses, regulation)",
            "Exact identifiers matter (ISINs, clause numbers, product codes)",
            "Questions span the whole corpus ('what themes recur across all reports?')",
            "Multi-step questions needing several sources / systems",
            "Scanned PDFs, tables and charts",
        ])
        guide = {
            "Many short documents (FAQs, tickets, emails)":
                ("Vector RAG (dense or hybrid) + rerank", "Embeddings shine on many small, varied texts."),
            "A few long structured documents (credit agreements, prospectuses, regulation)":
                ("Vectorless tree-search RAG (or hybrid + section metadata)",
                 "The table of contents IS the index; the LLM reasons like an analyst."),
            "Exact identifiers matter (ISINs, clause numbers, product codes)":
                ("Hybrid search (dense + BM25)", "Sparse vectors match exact tokens dense vectors blur."),
            "Questions span the whole corpus ('what themes recur across all reports?')":
                ("GraphRAG / map-reduce summaries", "Top-k chunks can't answer global questions."),
            "Multi-step questions needing several sources / systems":
                ("Agentic RAG (retrieval as tools, e.g. via MCP)", "Plan → retrieve → check → re-retrieve."),
            "Scanned PDFs, tables and charts":
                ("Multimodal / late-interaction retrieval (ColPali-style) or OCR + layout parsing",
                 "Text extraction loses table structure."),
        }
        pick, why = guide[need]
        st.success(f"**Recommended:** {pick}")
        st.write(why)
        st.markdown("""
        **Do we need vectorless RAG?** Yes — as a *tool in the kit*, not a replacement.
        - Use it for **long, well-structured documents** where an expert would use the contents page.
        - Keep vector/hybrid RAG for **large collections of small documents**.
        - Many 2026 systems are **hybrid-agentic**: the agent picks vector search, keyword search
          or tree navigation per question.
        """)

    with tabs[4]:
        st.markdown("""
        **What a bank's model-risk / CIO office asks about RAG — and the control for each:**

        | Concern | Control in a RAG system |
        |---|---|
        | Who can see what? | Entitlement-aware retrieval: payload filters on user/desk/legal-entity **before** search |
        | Where did the answer come from? | Store source_file + page + version; show citations; log retrieved chunk ids |
        | Is it accurate? | Retrieval eval set (recall@k, MRR) + answer eval (faithfulness) on every release |
        | Is it stable over time? | Pin embedding model version; re-embed via controlled migration; monitor drift |
        | PII / confidential data | Redact at ingestion; tenant isolation; no PII in vectors' payload |
        | Auditability | Trace every query (LangSmith / OpenTelemetry); immutable logs |
        | Model risk (SR 11-7 / PRA SS1/23 style) | Document retriever + generator as model components; challenger tests |
        | Cost & latency | Quantization, caching, smaller rerankers, routing easy questions to cheap models |
        """)


# ═══════════════════════════════════════════════════════════════════════════════
# 🔀 HYBRID SEARCH + RETRIEVAL EVALUATION (live)
# ═══════════════════════════════════════════════════════════════════════════════

def _render_hits(title: str, chunks) -> None:
    st.markdown(f"**{title}**")
    if not chunks:
        st.caption("No results")
        return
    st.dataframe(pd.DataFrame([{
        "rank": i, "score": round(c.score, 4), "page": c.page, "chunk": c.chunk_index,
        "text": (c.text[:160] + "…") if len(c.text) > 160 else c.text,
    } for i, c in enumerate(chunks, start=1)]), use_container_width=True, hide_index=True)


def show_modern_retrieval() -> None:
    import rag_pipeline as rp
    from rag_env import get_qdrant_api_key, get_qdrant_url

    st.markdown("## 🔀 Hybrid Search & Retrieval Evaluation")
    plain_english(
        "Run a **keyword** search and a **meaning** search, then merge the two ranked lists. Keywords catch exact "
        "terms (*\"Article 17\"*, error codes, product IDs); meaning catches paraphrases (*\"right to be forgotten\"*). "
        "Then **measure** which retriever puts the right page near the top.",
        analogy="RRF is like combining judges' rankings at a talent show instead of their raw marks: an act ranked "
        "high by several judges wins.",
    )
    st.markdown("**🧪 Try first:** search *Article 17* — watch **Sparse** find it while **Dense** may drift, "
                "and **Hybrid** keep both. **Metrics:** *recall@5* = did the right page appear in the top 5? "
                "*MRR* = how high was it (1st → 1.0, 2nd → 0.5, 3rd → 0.33)?")
    st.markdown("""
    **Dense** vectors find *meaning*; **sparse (BM25)** vectors find *exact words*.
    **Hybrid** runs both inside Qdrant and fuses the two ranked lists with
    **Reciprocal Rank Fusion**: `score = Σ 1 / (60 + rank)`.

    > Needs a **hybrid collection**: in the vector app's 📦 Qdrant PDF lab tick
    > *Hybrid (dense + sparse BM25 vectors)* and use a new name such as `cohort_pdf_hybrid`.
    """)

    c1, c2, c3 = st.columns(3)
    url = c1.text_input("Qdrant URL", value=get_qdrant_url(), key="hy_url")
    key = c2.text_input("Qdrant API key", value=get_qdrant_api_key() or "", type="password", key="hy_key")
    coll = c3.text_input("Hybrid collection", value="cohort_pdf_hybrid", key="hy_coll")
    top_k = st.slider("Top-K", 1, 10, 5, key="hy_k")

    tab_cmp, tab_eval = st.tabs(["⚖️ Dense vs Sparse vs Hybrid", "📏 Retrieval evaluation (recall@k / MRR / nDCG)"])

    with tab_cmp:
        q = st.text_input("Query", placeholder="Try one with an exact term, e.g. 'Article 17 right to erasure'",
                          key="hy_q")
        if st.button("Compare retrievers", type="primary", key="hy_go"):
            if not (url and q.strip()):
                st.error("Need a Qdrant URL and a query.")
                st.stop()
            try:
                client = rp.make_client(url, key or None)
                if not client.collection_exists(coll):  # also surfaces a wrong URL / API key as a clear error
                    st.error(f"Collection `{coll}` doesn't exist on this Qdrant. Ingest a PDF in the vector app's "
                             "📦 Qdrant PDF lab with **Hybrid** ticked, using this collection name.")
                    st.stop()
                if not rp._dense_using(client, coll):
                    st.error(f"`{coll}` is not a hybrid collection (no named 'dense' vector). Re-ingest with Hybrid ticked.")
                    st.stop()
                qv = rp.embed_query(q)
                dense = rp.retrieve_chunks(client, coll, qv, top_k=top_k)
                sparse = rp.retrieve_sparse(client, coll, q, top_k=top_k)
                hybrid = rp.retrieve_hybrid(client, coll, q, qv, top_k=top_k)
            except Exception as exc:
                st.error(f"Retrieval failed: {exc}")
                st.stop()
            a, b, c = st.columns(3)
            with a:
                _render_hits("🧠 Dense (cosine)", dense)
            with b:
                _render_hits("🔤 Sparse (BM25-style)", sparse)
            with c:
                _render_hits("🔀 Hybrid (RRF)", hybrid)
            st.caption("Note: RRF scores are rank-based (roughly 0.3–1.0 with Qdrant's built-in RRF), not cosine similarities — compare ranks, not score magnitudes.")

    with tab_eval:
        st.markdown("""
        LLM-as-judge scores the **answer**. These metrics score the **retriever** against a small
        labelled set — cheap, deterministic, and the first thing to automate in CI.
        One line per question: `question | relevant page numbers`.
        """)
        default = ("Who can ask for their data to be erased (right to be forgotten)? | 19\n"
                   "When must a personal data breach be notified, and within how many hours? | 26\n"
                   "What does purpose limitation mean? | 10 11")
        raw = st.text_area("Labelled questions", value=default, height=130, key="ev_raw")
        modes = st.multiselect("Retrievers to compare", ["dense", "sparse", "hybrid", "hybrid + rerank"],
                               default=["dense", "hybrid"], key="ev_modes")
        if st.button("Run evaluation", type="primary", key="ev_go"):
            dataset = []
            for line in raw.splitlines():
                if "|" in line:
                    qtext, rel = line.split("|", 1)
                    pages = [int(x) for x in rel.replace(",", " ").split() if x.strip().isdigit()]
                    if qtext.strip() and pages:
                        dataset.append({"question": qtext.strip(), "relevant": pages})
            if not dataset:
                st.error("Add at least one 'question | page' line.")
                st.stop()
            try:
                client = rp.make_client(url, key or None)
                is_hybrid = bool(rp._dense_using(client, coll))

                def make_fn(mode):
                    def fn(question):
                        qv = rp.embed_query(question)
                        if mode == "dense":
                            return rp.retrieve_chunks(client, coll, qv, top_k=top_k)
                        if mode == "sparse":
                            return rp.retrieve_sparse(client, coll, question, top_k=top_k)
                        if mode == "hybrid":
                            return rp.retrieve_hybrid(client, coll, question, qv, top_k=top_k)
                        cands = rp.retrieve_hybrid(client, coll, question, qv, top_k=20)
                        return rp.rerank_chunks(question, cands)[:top_k]
                    return fn

                rows = []
                for m in modes:
                    if m != "dense" and not is_hybrid:
                        st.warning(f"Skipping {m}: collection is not hybrid.")
                        continue
                    res = rp.evaluate_retriever(dataset, make_fn(m), k=top_k, key="page")
                    rows.append({"retriever": m, "recall@k": round(res["recall@k"], 3),
                                 "MRR": round(res["mrr"], 3), "nDCG@k": round(res["ndcg@k"], 3)})
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")
                st.stop()
            if rows:
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True, hide_index=True)
                fig = go.Figure([go.Bar(name=mcol, x=df["retriever"], y=df[mcol])
                                 for mcol in ["recall@k", "MRR", "nDCG@k"]])
                fig.update_layout(barmode="group", height=320, yaxis=dict(range=[0, 1]))
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Page numbers in the default set refer to the GDPR PDF shipped in "
                           "vector_db_understanding/ — edit them for your own document.")


# ═══════════════════════════════════════════════════════════════════════════════
# 🌳 VECTORLESS RAG (live)
# ═══════════════════════════════════════════════════════════════════════════════

def show_vectorless_rag() -> None:
    import vectorless_rag as vr
    from rag_env import get_openai_api_key

    st.markdown("## 🌳 Vectorless RAG — no embeddings, no vector DB")
    plain_english(
        "Instead of cutting a document into chunks and searching by similarity, show the LLM the document's "
        "**table of contents** and let it decide which section to open — like a person flipping to the right "
        "chapter. Works best for long, well-structured documents (contracts, manuals, regulations).",
    )
    st.caption("🚫 Not ideal for thousands of short, unstructured documents — there's no table of contents to navigate, "
               "and each question costs extra LLM calls.")
    st.markdown("""
    Two ways to retrieve **without vectors**:
    - **BM25** — classic keyword ranking. Instant, free, explainable.
    - **Tree search (reasoning-based, PageIndex-style)** — build the document's table of contents,
      let the LLM *read the TOC and choose sections* like an analyst, then answer from the
      **full sections** with `[node, page]` citations.
    """)

    with st.expander("Vector RAG vs Vectorless RAG — when to use which"):
        st.table(pd.DataFrame({
            "": ["Index", "Retrieval unit", "Explainability", "Infra", "Per-query cost",
                 "Best for", "Weak at"],
            "Vector RAG": ["Embeddings in a vector DB", "Fixed chunks", "Similarity score only",
                           "Embedding model + vector DB", "Low (1 embed + search)",
                           "Many short/varied docs", "Exact terms, long structured docs, cross-refs"],
            "Vectorless (tree)": ["Document structure (TOC tree)", "Whole sections",
                                  "LLM states WHY it opened each section", "Just an LLM",
                                  "Higher (extra LLM call)", "Long structured docs (agreements, regs)",
                                  "Huge corpora of unrelated docs, flat unstructured text"],
        }))

    up = st.file_uploader("PDF (structured documents work best — e.g. the GDPR PDF in vector_db_understanding/)",
                          type=["pdf"], key="vl_pdf")
    if up is not None and st.session_state.get("vl_name") != up.name:
        with st.spinner("Building document tree…"):
            st.session_state["vl_tree"] = vr.pdf_to_tree(up.getvalue())
            st.session_state["vl_name"] = up.name
    nodes = st.session_state.get("vl_tree")
    if not nodes:
        st.info("Upload a PDF to build its tree.")
        return

    st.success(f"Built a tree with **{len(nodes)} nodes** from `{st.session_state['vl_name']}`.")
    with st.expander("🗺️ Table of contents the LLM will navigate"):
        st.code(vr.render_toc(nodes[:150]), language="text")

    c1, c2, c3 = st.columns([3, 1, 1])
    q = c1.text_input("Question", key="vl_q", placeholder="e.g. When must a personal data breach be notified?")
    mode = c2.radio("Mode", ["tree", "bm25"], key="vl_mode")
    top_k = c3.slider("Sections", 1, 5, 3, key="vl_k")
    key = st.text_input("OpenAI API key", value=get_openai_api_key() or "", type="password", key="vl_key")

    if st.button("🌳 Ask (vectorless)", type="primary", key="vl_go"):
        if not q.strip():
            st.error("Enter a question.")
            st.stop()
        if not key:
            st.error("OPENAI_API_KEY is needed to generate the answer (BM25 retrieval itself needs no key).")
            st.stop()
        try:
            with st.spinner("Navigating the document…"):
                res = vr.run_vectorless_rag(q, nodes, vr.openai_llm(api_key=key), mode=mode, top_k=top_k)
        except Exception as exc:
            st.error(f"Vectorless RAG failed: {exc}")
            st.stop()
        st.markdown("#### 🧭 Retrieval path")
        st.info(res.reasoning)
        for n in res.nodes:
            label = f"[{n.node_id}] {n.title} — p.{n.page_start}" + (
                f"  (BM25 {res.scores[n.node_id]})" if n.node_id in res.scores else "")
            with st.expander(label):
                st.write(n.text[:3000])
        st.markdown("#### ✅ Answer")
        st.markdown(res.answer)
