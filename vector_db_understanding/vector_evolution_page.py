"""
vector_evolution_page.py — 🧭 Evolution of vectors, indexes and vector databases
=================================================================================
Tabs:
  📈 Embeddings      keyword counts → word2vec → BERT → SBERT → OpenAI → open SOTA → multimodal (2026)
  🏗️ Indexes         brute force → LSH → PQ/IVF → HNSW → DiskANN → quantization → GPU indexing
  🗄️ Databases       libraries → dedicated vector DBs → "vectors everywhere" → hybrid/enterprise
  🧮 Memory calculator  REAL arithmetic: float32 vs int8 vs binary vs Matryoshka-shortened
  📡 What's new (2026)   the changes worth teaching this year
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

EMBEDDINGS = [
    ("1970s–2000s", "Bag-of-words / TF-IDF", "Sparse, vocab-sized", "Counts words; no meaning ('car' ≠ 'automobile')"),
    ("2013–2014", "word2vec, GloVe", "100–300", "One vector per WORD; 'king − man + woman ≈ queen'"),
    ("2018", "ELMo, BERT", "768 / 1024", "Context-aware: 'bank' (river) ≠ 'bank' (finance)"),
    ("2019", "Sentence-BERT", "384–768", "One vector per SENTENCE, trained for similarity — the basis of this repo's MiniLM"),
    ("2020", "DPR, ColBERT", "768 / per-token", "Retrieval-trained bi-encoders; late interaction (multi-vector)"),
    ("Dec 2022", "OpenAI text-embedding-ada-002", "1536", "Cheap API embeddings → mass adoption"),
    ("2023", "E5, BGE, GTE (open)", "384–1024", "Open models match/beat paid APIs on MTEB"),
    ("Jan 2024", "OpenAI text-embedding-3 small/large", "1536 / 3072", "Matryoshka: shorten dims via `dimensions=`"),
    ("2024", "BGE-M3, ColPali", "dense + sparse + multi-vector", "One model, three representations; retrieve page IMAGES"),
    ("2025", "Qwen3-Embedding, EmbeddingGemma", "up to 4096 / 768", "LLM-based open embedders top MTEB; small on-device models"),
    ("2026", "Voyage 4 (MoE), Gemini Embedding 2 (multimodal)", "varies", "Mixture-of-experts embedders; text+image+video+audio+PDF in one space"),
]

INDEXES = [
    ("Exact", "Brute force / flat", "100% recall, O(N) per query", "≤ ~100k vectors, ground truth for evals"),
    ("1998", "LSH", "Hash similar vectors into same bucket", "Historic; low recall at high dims"),
    ("2011", "Product Quantization (PQ)", "Compress vectors into codebooks", "Billions of vectors in RAM (FAISS IVF-PQ)"),
    ("2016", "HNSW", "Multi-layer proximity graph", "Most common index in Qdrant, pgvector, Weaviate, Milvus…"),
    ("2019", "DiskANN / Vamana", "Graph on SSD", "Huge indexes beyond RAM"),
    ("2020", "ScaNN", "Anisotropic quantization", "Google-scale MIPS"),
    ("2023–24", "Scalar / binary quantization + rescoring", "int8 (4×) / 1-bit (32×) + rescore", "Standard memory saver in production"),
    ("2025–26", "GPU-built HNSW (Qdrant 1.13+), TurboQuant (Qdrant 1.18+)", "GPU index builds; lower-error low-bit types", "Faster (re)indexing, cheaper RAM"),
]

DATABASES = [
    ("2013–2017", "Libraries", "Annoy, FAISS", "In-process; no server, few filters, limited updates (indexes can be saved to disk)"),
    ("2019–2021", "Dedicated vector DBs", "Milvus, Weaviate, Qdrant, Pinecone", "CRUD, payload filters, persistence, APIs"),
    ("2021–2023", "Vectors everywhere", "pgvector, Elasticsearch, OpenSearch, MongoDB Atlas, Redis", "Use the DB you already run"),
    ("2024–2025", "Hybrid-native", "Sparse + dense + multi-vector, server-side fusion (Qdrant Query API)", "Hybrid search in one call"),
    ("2026", "Enterprise & edge", "Multi-AZ, audit logs, GPU indexing, relevance feedback, Qdrant Edge (on-device)",
     "Production controls banks ask for"),
]

WHATS_NEW = [
    ("Hybrid by default", "Store dense + sparse per point; fuse with RRF server-side. Try it: Qdrant PDF lab → 'Hybrid'."),
    ("Quantization everywhere", "int8 is a safe default; Qdrant added TurboQuant types in 2026 (e.g. turbo16 halves float32 storage)."),
    ("Matryoshka dimensions", "Truncate 3072 → 512 dims for ~6× smaller indexes — only for models trained for it (OpenAI text-embedding-3, Nomic, Qwen3-Embedding…); truncating other models destroys quality. Validate recall on your eval set."),
    ("Multimodal embeddings", "One vector space for text, images, PDFs (Gemini Embedding 2, Mar 2026) — charts and scans become searchable."),
    ("Late interaction / multi-vector", "ColBERT/ColPali-style token vectors for precise matching and re-ranking."),
    ("Relevance feedback", "Qdrant 1.17 (Feb 2026) Relevance Feedback Query: steer results with positive/negative examples."),
    ("Leaderboards move fast", "OpenAI text-embedding-3 is now mid-table on MTEB; open Qwen3/Gemma-based models lead. Benchmark on YOUR data."),
    ("Enterprise ops", "Qdrant Cloud added GPU indexing, Multi-AZ clusters and audit logging (Apr 2026)."),
    ("Vectorless retrieval", "For long structured documents, LLM tree navigation can beat chunk similarity — see the RAG app's 🌳 page."),
]


def _timeline(df: pd.DataFrame, label_col: str) -> None:
    fig = go.Figure(go.Scatter(
        x=list(range(len(df))), y=[0] * len(df), mode="markers+text",
        marker=dict(size=16, color=list(range(len(df))), colorscale="Blues"),
        text=df[label_col], textposition=["top center" if i % 2 == 0 else "bottom center" for i in range(len(df))],
        hovertext=df.iloc[:, 0].astype(str) + " — " + df.iloc[:, -1].astype(str), hoverinfo="text",
    ))
    fig.update_layout(height=260, showlegend=False, xaxis=dict(visible=False),
                      yaxis=dict(visible=False, range=[-1, 1]), margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)


def memory_bytes(n_vectors: int, dims: int, bits_per_dim: float, graph_m: int = 16) -> dict:
    """Raw vector bytes + approximate HNSW graph overhead (layer 0 keeps up to 2·M neighbour ids of 4 bytes each)."""
    vec = n_vectors * dims * bits_per_dim / 8
    graph = n_vectors * graph_m * 2 * 4
    return {"vectors": vec, "graph": graph, "total": vec + graph}


def show_vector_evolution() -> None:
    st.markdown("## 🧭 Evolution of Vectors & Vector Databases")
    st.markdown("From counting words to multimodal, quantized, hybrid vector search — and what changed in 2026.")
    st.info("**🗣️ In plain English:** each era solved the previous era's biggest problem. Word counts couldn't "
            "see meaning → word vectors. Word vectors ignored context → BERT. Exact search got too slow → indexes. "
            "Indexes used too much RAM → quantization. Read each tab left to right as a story.")
    with st.expander("📖 Glossary for this page"):
        st.markdown("""
- **MTEB** — public leaderboard that scores embedding models on many tasks
- **Recall** — share of the true nearest neighbours a search actually returns
- **Quantization** — storing each number with fewer bits (int8, binary) to save memory
- **Rescoring** — search the small compressed vectors, then re-rank the top hits with the full-precision originals
- **RRF (Reciprocal Rank Fusion)** — merges two ranked lists (e.g. keyword + vector) by rank position
- **Matryoshka** — a model trained so the first N numbers of its vector are a usable smaller vector
- **Late interaction / multi-vector** — one vector per token instead of per passage; more precise, more storage
- **MIPS** — maximum inner product search (nearest neighbours by dot product)
- **MoE** — mixture of experts: a model that routes each input to a few specialised sub-networks
- **Multi-AZ** — copies in several data-centre "availability zones" so one outage doesn't take you down
""")

    tabs = st.tabs(["📈 Embeddings", "🏗️ Indexes", "🗄️ Databases", "🧮 Memory calculator", "📡 What's new (2026)"])

    with tabs[0]:
        df = pd.DataFrame(EMBEDDINGS, columns=["When", "Model / idea", "Dimensions", "Why it mattered"])
        _timeline(df, "Model / idea")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.info("Rule that never changed: **query and documents must be embedded with the same model**. "
                "Changing models = re-embedding the whole corpus — plan it like a data migration.")

    with tabs[1]:
        df = pd.DataFrame(INDEXES, columns=["When", "Index", "Idea", "Where you see it"])
        _timeline(df, "Index")
        st.dataframe(df, use_container_width=True, hide_index=True)

    with tabs[2]:
        df = pd.DataFrame(DATABASES, columns=["When", "Era", "Examples", "What it added"])
        _timeline(df, "Era")
        st.dataframe(df, use_container_width=True, hide_index=True)

    with tabs[3]:
        st.markdown("Real arithmetic (not simulated): how much RAM do your vectors need?")
        c1, c2, c3 = st.columns(3)
        n = c1.number_input("Number of vectors", 1_000, 5_000_000_000, 10_000_000, step=1_000_000)
        dims = c2.selectbox("Model dimensions", [384, 768, 1024, 1536, 3072, 4096], index=3)
        short = c3.selectbox("Matryoshka-shortened to", ["no", 256, 512, 1024], index=0,
                             help="Only valid for Matryoshka-trained models (e.g. OpenAI text-embedding-3).")
        d_eff = dims if short == "no" else min(int(short), dims)
        rows = []
        for name, bits in [("float32", 32), ("float16 / turbo16", 16), ("int8 (scalar)", 8), ("binary (1-bit)", 1)]:
            m = memory_bytes(int(n), d_eff, bits)
            rows.append({"format": name, "dims": d_eff, "vectors (GB)": round(m["vectors"] / 1e9, 2),
                         "+ HNSW graph (GB)": round(m["graph"] / 1e9, 2), "total (GB)": round(m["total"] / 1e9, 2)})
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        fig = go.Figure([go.Bar(x=df["format"], y=df["total (GB)"], text=df["total (GB)"], textposition="outside")])
        fig.update_layout(height=320, yaxis_title="GB (approx.)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Graph estimate assumes HNSW m=16 with 4-byte neighbour ids; payloads and segment overhead "
                   "excluded. Quantized setups usually keep float32 originals on disk for rescoring.")
        st.info("**Notice:** the HNSW graph column never shrinks when you quantize. At 1-bit, the graph is "
                "bigger than the vectors themselves — past that point, saving memory means fewer links (lower `m`).")

    with tabs[4]:
        for title, body in WHATS_NEW:
            st.markdown(f"**{title}** — {body}")
