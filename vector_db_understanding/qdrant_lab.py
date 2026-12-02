"""
qdrant_lab.py — Streamlit UI for the PDF → Qdrant ingestion demo
================================================================
What students learn:
  - How the full ingestion pipeline connects to a UI (no LLM, no RAG)
  - That embeddings are produced locally by Sentence-Transformers,
    not by calling an LLM API
  - What a Qdrant "collection" is and what a "point" looks like (id + vector + payload)
  - How to inspect the actual float values stored in a vector database

This file is a pure UI layer — all pipeline logic lives in qdrant_pdf_pipeline.py.
Connection settings (URL, API key, collection name) come from vector_db_env.py
which reads repo-level env files plus vector_db_understanding/.env.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from qdrant_client import QdrantClient

# ── Import pipeline functions from the sibling module ────────────────────────
from qdrant_pdf_pipeline import (
    DENSE_NAME,
    collection_is_hybrid,
    delete_qdrant_collection,
    embed_texts,
    ingest_pdf_to_qdrant,
    scroll_points_with_vectors,
    summarize_vector,
)
from teaching_helpers import key_takeaways, plain_english

OFFLINE = "In-memory (offline, no account needed)"
SERVER = "Qdrant server / Qdrant Cloud"


def _memory_client() -> QdrantClient:
    """One in-process Qdrant per browser session — survives reruns, vanishes on restart."""
    if "qdrant_mem_client" not in st.session_state:
        st.session_state.qdrant_mem_client = QdrantClient(":memory:")
    return st.session_state.qdrant_mem_client

# ── Import env helpers — URL / key / collection from .env ────────────────────
from vector_db_env import (
    get_qdrant_api_key,
    get_qdrant_collection,
    get_qdrant_url,
    load_vector_db_env,
    resolve_api_key,
)


def show_qdrant_pdf_lab() -> None:
    # ── Load .env on every page visit (idempotent — only reads file once) ─────
    load_vector_db_env()

    st.markdown("### 📦 Qdrant PDF ingestion lab")
    plain_english(
        "Upload a PDF and watch the whole vector-database pipeline happen: the text is cut into chunks, "
        "each chunk becomes 384 numbers, and Qdrant stores them. Then **search it by meaning** at the bottom "
        "of the page — no exact keywords needed.",
    )
    st.markdown("""
    **Steps:** ① pick *In-memory* in the sidebar (no account needed) → ② upload a PDF → ③ **Ingest** →
    ④ **Scroll** to see the stored vectors → ⑤ type a question under **🔎 Search your PDF**.
    """)
    st.markdown(
        """
        **What this is (and is not)**
        - **Is:** extract text from a PDF → chunk → **Sentence-Transformers** embeddings on your machine → **upsert** to Qdrant → **scroll** points and show **dimensions + vector components**.
        - **Is not:** no LLM and no answering here — ask questions over this collection in the **RAG app** (`rag_understanding`, "🤖 Live RAG Demo").

        **Connection:** set **`QDRANT_URL`** and **`QDRANT_API_KEY`** in repo root `.env` (preferred) or `vector_db_understanding/.env` (see `.env.example`). Values below default from env files; you can override in the UI for demos.
        """
    )

    # ── Read defaults from .env — these pre-fill the sidebar inputs ───────────
    env_url = get_qdrant_url()
    env_collection = get_qdrant_collection()
    has_env_url = bool(env_url)
    has_env_key = get_qdrant_api_key() is not None

    with st.sidebar:
        st.header("Where to store vectors")
        mode = st.radio(
            "Storage", [OFFLINE, SERVER], index=0 if not has_env_url else 1,
            help="In-memory runs Qdrant inside this app — perfect for learning. "
                 "Server/Cloud persists data and is what you'd use for real.",
        )
    offline = mode == OFFLINE

    # Warn early if critical config is missing so students know what to fix
    if not offline and not has_env_url:
        st.warning(
            "Add **`QDRANT_URL`** to repo root `.env` (or `vector_db_understanding/.env`) "
            "or paste your cluster URL below."
        )
    if not offline and not has_env_key:
        st.info(
            "Optional: set **`QDRANT_API_KEY`** in `.env` for Qdrant Cloud, or paste a key below when ingesting."
        )

    # ── Sidebar: connection settings + chunking parameters ───────────────────
    with st.sidebar:
        st.header("Qdrant connection")
        if offline:
            st.caption("Not used in in-memory mode.")
        qdrant_url = st.text_input(
            "Qdrant URL (HTTPS REST)",
            value=env_url,
            placeholder="https://xxxx.cloud.qdrant.io:6333",
            help="From `.env`: QDRANT_URL",
        )
        api_key_input = st.text_input(
            "API key",
            type="password",                   # masked — not shown on screen
            placeholder="Uses QDRANT_API_KEY from .env when left empty",
            help="Qdrant Cloud API key; optional if set in .env",
        )
        collection_name = st.text_input(
            "Collection name",
            value=env_collection,
            help="From .env: QDRANT_COLLECTION",
        )
        # chunk_size controls how much text goes into each embedding
        chunk_size = st.number_input("Chunk size (chars)", min_value=50, value=400, step=50)
        # overlap keeps context across chunk boundaries
        overlap = st.number_input("Overlap (chars)", min_value=0, value=50, step=10)
        # how many float values to show in the UI (full vector is 384 values)
        preview_dims = st.number_input("Show first N dimensions", min_value=4, value=12, step=2)

        st.header("2026 ingestion options")
        chunking = st.radio(
            "Chunking", ["fixed", "sentence"],
            help="fixed = character windows (can cut sentences); sentence = whole sentences packed to ~chunk size",
        )
        hybrid = st.checkbox(
            "Hybrid (dense + sparse BM25 vectors)", value=False,
            help="Stores a keyword (sparse) vector next to the dense one so the RAG app can run "
                 "hybrid search. Use a NEW collection name, e.g. cohort_pdf_hybrid.",
        )
        quantization = st.selectbox(
            "Quantization", ["none", "int8"],
            help="int8 scalar quantization: ~4x less RAM for vectors, tiny recall loss",
        )
        contextual = st.checkbox(
            "Contextual chunking (prefix doc + page before embedding)", value=False,
        )

    # ── Resolve final API key: UI input beats .env ───────────────────────────
    effective_key = resolve_api_key(api_key_input)

    # ── File uploader ─────────────────────────────────────────────────────────
    uploaded = st.file_uploader("PDF file", type=["pdf"])

    # ── Action buttons ────────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        # Disabled until a file is uploaded — avoids confusing errors
        run_ingest = st.button("Ingest PDF into Qdrant", type="primary", disabled=uploaded is None)
    with col_b:
        load_vectors = st.button("Scroll & show vectors from collection")

    # ── Clear collection — guarded by a checkbox to prevent accidents ─────────
    with st.expander("Clear collection (reset for a fresh ingest)"):
        st.caption(
            "Deletes the **entire** collection named in the sidebar from your Qdrant cluster "
            "(all vectors and payloads). Your next ingest recreates the collection."
        )
        confirm_clear = st.checkbox("I understand this deletes the collection and all its points")
        clear_collection = st.button(
            "Delete this collection",
            disabled=not confirm_clear,    # button is greyed out until confirmed
            help="Requires the checkbox above",
        )

        if clear_collection and confirm_clear and offline:
            name = (collection_name or "").strip() or env_collection
            mem = _memory_client()
            if mem.collection_exists(name):
                mem.delete_collection(name)
                st.success(f"Deleted in-memory collection {name!r}.")
            else:
                st.info(f"Collection {name!r} does not exist — nothing to delete.")
        elif clear_collection and confirm_clear:
            if not (qdrant_url or "").strip():
                st.error("Set **QDRANT_URL** in `.env` or enter a URL above.")
            else:
                with st.spinner("Deleting collection…"):
                    try:
                        msg = delete_qdrant_collection(
                            qdrant_url=(qdrant_url or "").strip(),
                            api_key=effective_key,
                            collection_name=(collection_name or "").strip() or env_collection,
                        )
                    except Exception as e:
                        st.error(f"Clear failed: {e}")
                        st.stop()
                st.success(msg)

    # ── Ingest action ─────────────────────────────────────────────────────────
    if run_ingest and uploaded is not None:
        if not offline and not (qdrant_url or "").strip():
            st.error("Set **QDRANT_URL** in `.env` or enter a URL above.")
            st.stop()
        with st.spinner("Extracting text, embedding locally, upserting to Qdrant…"):
            try:
                result = ingest_pdf_to_qdrant(
                    uploaded.getvalue(),           # bytes from Streamlit uploader
                    qdrant_url=(qdrant_url or "").strip(),
                    api_key=effective_key,
                    collection_name=(collection_name or "").strip() or env_collection,
                    chunk_size=int(chunk_size),
                    overlap=int(overlap),
                    preview_dims=int(preview_dims),
                    source_name=uploaded.name,          # stored for citations / filtering
                    chunking=chunking,
                    hybrid=hybrid,
                    quantization=None if quantization == "none" else quantization,
                    contextual=contextual,
                    client=_memory_client() if offline else None,
                )
            except Exception as e:
                st.error(f"Ingest failed: {e}")
                st.stop()

        # Show summary banner then the per-chunk preview table
        st.success(
            f"Upserted **{result.points_upserted}** points into `{result.collection_name}` "
            f"— **{result.vector_dim}**-dimensional vectors (`{result.model_name}`), "
            f"chunking=`{result.chunking}`, hybrid=`{result.hybrid}`."
        )
        st.caption("Each point's payload now stores the FULL chunk text, source_file and page "
                   "— the RAG app uses these for grounded answers and page-level citations.")
        # DataFrame columns: id, chunk_index, dimensions, vector_first_k, text_preview
        df = pd.DataFrame(result.points_preview)
        st.dataframe(df, use_container_width=True)
        st.caption("Each row is one **point**: an id, a vector (first few of its numbers shown) and a payload "
                   "(the text). The numbers on their own mean nothing to a human — only distances between them matter.")

    # ── Scroll action — fetch + display stored points with raw vectors ────────
    if load_vectors:
        if not offline and not (qdrant_url or "").strip():
            st.error("Set **QDRANT_URL** in `.env` or enter a URL above.")
            st.stop()
        try:
            # Open a fresh client to scroll (separate from any ingest above)
            client = _memory_client() if offline else QdrantClient(url=(qdrant_url or "").strip(), api_key=effective_key)
            rows = scroll_points_with_vectors(
                client, (collection_name or "").strip() or env_collection, limit=50
            )
        except Exception as e:
            st.error(f"Scroll failed: {e}")
            st.stop()

        if not rows:
            st.warning("No points found (empty collection or wrong name).")
        else:
            st.subheader("Raw vectors from Qdrant")
            enriched = []
            for r in rows:
                vec = r.get("vector") or []
                # summarize_vector returns head floats + l2_norm for display
                summ = summarize_vector(vec, head=int(preview_dims))
                enriched.append(
                    {
                        "id": r["id"],
                        "dimensions": r.get("dimensions"),   # e.g. 384
                        "l2_norm": summ["l2_norm"],           # ≈ 1.0 for normalized vectors
                        "vector_head": summ["head"],          # first N floats
                        "source_file": (r.get("payload") or {}).get("source_file", ""),
                        "page": (r.get("payload") or {}).get("page"),
                        "text_preview": (r.get("payload") or {}).get("text_preview", ""),
                    }
                )
            st.dataframe(pd.DataFrame(enriched), use_container_width=True)
            st.caption("**l2_norm ≈ 1.0** for every row: the model normalizes vectors to length 1, "
                       "so cosine similarity and dot product give the same ranking.")

    # ── Search — the reason vector databases exist ─────────────────────────────
    st.divider()
    st.subheader("🔎 Search your PDF by meaning")
    st.caption("Your question is embedded with the same model, and Qdrant returns the chunks whose vectors are "
               "closest. Try wording that does NOT appear in the PDF — it still works.")
    query = st.text_input("Question", placeholder="e.g. What rights do workers have over their data?",
                          key="lab_query")
    top_k = st.slider("Results (top K)", 1, 10, 3, key="lab_topk")
    if st.button("Search", disabled=not query.strip()):
        name = (collection_name or "").strip() or env_collection
        try:
            client = _memory_client() if offline else QdrantClient(
                url=(qdrant_url or "").strip(), api_key=effective_key)
            if not client.collection_exists(name):
                st.warning(f"Collection {name!r} doesn't exist yet — ingest a PDF first.")
                st.stop()
            qvec, _, _ = embed_texts([query])
            hits = client.query_points(
                collection_name=name,
                query=qvec[0],
                using=DENSE_NAME if collection_is_hybrid(client, name) else None,
                limit=top_k,
                with_payload=True,
            ).points
        except Exception as e:
            st.error(f"Search failed: {e}")
            st.stop()
        if not hits:
            st.info("No results.")
        for rank, h in enumerate(hits, 1):
            pl = h.payload or {}
            st.markdown(f"**#{rank} · score {h.score:.3f} · page {pl.get('page', '?')}**")
            st.write(pl.get("text") or pl.get("text_preview", ""))
        if hits:
            st.caption("Score = cosine similarity (1.0 = same meaning). Above ~0.5 is usually relevant for this model. "
                       "Handing these chunks to an LLM to write an answer is **RAG** — see the RAG app.")

    key_takeaways([
        "Ingest = extract text → chunk → embed → upsert points (id + vector + payload).",
        "Search = embed the question with the **same** model → nearest vectors → return their payload text.",
        "In-memory Qdrant is perfect for learning; a server/Cloud keeps your data between restarts.",
    ])
