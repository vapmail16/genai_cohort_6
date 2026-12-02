"""
whats_new_2026.py — 📡 the nine changes worth teaching this year, one full page each
===================================================================================
Every topic page follows the same layout so students know where to look:
  🗣️ plain English (+ analogy) → ⚙️ how it works → 🌍 worked example → 🧪 live demo (where possible)
  → 💻 code → ✅ use it when / 🚫 skip it when → 📝 key takeaways

Demos are REAL computations (numpy, the MiniLM model, or an in-memory Qdrant) unless labelled illustrative.
The Qdrant snippets are executed in tests/test_whats_new_snippets.py against qdrant-client in :memory: mode.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from teaching_helpers import key_takeaways, plain_english, simulated_note

# ---------------------------------------------------------------------------
# Code snippets (kept as constants so tests can execute them)
# ---------------------------------------------------------------------------

HYBRID_CODE = '''\
from qdrant_client import QdrantClient, models
from qdrant_pdf_pipeline import embed_texts      # dense: MiniLM, 384 numbers
from sparse_bm25 import sparse_encode            # sparse: word ids + counts

client = QdrantClient(":memory:")                # or QdrantClient(url=..., api_key=...)

def to_sparse(text):
    indices, values = sparse_encode(text)
    return models.SparseVector(indices=indices, values=values)

# 1) One collection, TWO kinds of vector per point
client.create_collection(
    "docs",
    vectors_config={"dense": models.VectorParams(size=384, distance=models.Distance.COSINE)},
    sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},  # Qdrant adds IDF
)

texts = ["Error E1042: display driver failed to load",
         "If your monitor shows nothing after boot, reinstall the graphics driver"]
dense, _, _ = embed_texts(texts)
client.upsert("docs", points=[
    models.PointStruct(
        id=i,
        vector={"dense": d, "bm25": to_sparse(t)},
        payload={"text": t},
    )
    for i, (t, d) in enumerate(zip(texts, dense))
])

# 2) Search both, fuse with Reciprocal Rank Fusion — all in ONE call
question = "E1042 screen goes black"
q_dense = embed_texts([question])[0][0]
hits = client.query_points(
    "docs",
    prefetch=[
        models.Prefetch(query=q_dense, using="dense", limit=20),
        models.Prefetch(query=to_sparse(question), using="bm25", limit=20),
    ],
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    limit=5,
).points
for h in hits:
    print(round(h.score, 3), h.payload["text"])
'''

QUANT_CODE = '''\
from qdrant_client import QdrantClient, models

client = QdrantClient(":memory:")

# int8 scalar quantization: 4x smaller vectors kept in RAM, float32 originals on disk
client.create_collection(
    "docs_int8",
    vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE, on_disk=True),
    quantization_config=models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8,
            quantile=0.99,      # ignore the 1% most extreme values when choosing the scale
            always_ram=True,    # the small quantized copy stays in RAM
        )
    ),
)

# Binary quantization: 32x smaller — always search with rescoring
client.create_collection(
    "docs_binary",
    vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE, on_disk=True),
    quantization_config=models.BinaryQuantization(
        binary=models.BinaryQuantizationConfig(always_ram=True)
    ),
)

# At query time: search the small vectors, fetch 2x more candidates,
# then RESCORE them with the full-precision originals
query_vector = [0.01] * 1536
hits = client.query_points(
    "docs_int8",
    query=query_vector,
    limit=10,
    search_params=models.SearchParams(
        quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0)
    ),
).points
'''

MATRYOSHKA_CODE = '''\
# Option A — OpenAI: ask the API for shorter vectors directly
from openai import OpenAI
client = OpenAI()
resp = client.embeddings.create(
    model="text-embedding-3-large",   # Matryoshka-trained (native size 3072)
    input=["How do I reset my password?"],
    dimensions=512,                    # 6x smaller, already re-normalised by the API
)
vec = resp.data[0].embedding           # len(vec) == 512

# Option B — open models with sentence-transformers
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, truncate_dim=256)
vecs = model.encode(["search_query: How do I reset my password?"], normalize_embeddings=True)

# Rules:
#  * only for models trained this way (check the model card for "Matryoshka")
#  * embed documents AND queries at the SAME shortened size
#  * re-normalise after cutting if you slice vectors yourself: v = v[:256] / ||v[:256]||
'''

MULTIMODAL_CODE = '''\
# Approach 2 — CLIP: images and text in ONE vector space
from PIL import Image
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

clip = SentenceTransformer("clip-ViT-B-32")        # 512 numbers for text AND images

image_files = ["q3_revenue_chart.png", "team_photo.jpg", "office_map.png"]
img_vecs = clip.encode([Image.open(p) for p in image_files], normalize_embeddings=True)

client = QdrantClient(":memory:")
client.create_collection("slides", vectors_config=models.VectorParams(size=512, distance=models.Distance.COSINE))
client.upsert("slides", points=[
    models.PointStruct(id=i, vector=v.tolist(), payload={"file": f})
    for i, (f, v) in enumerate(zip(image_files, img_vecs))
])

# A TEXT question finds the right IMAGE
q = clip.encode(["bar chart of quarterly revenue"], normalize_embeddings=True)[0]
best = client.query_points("slides", query=q.tolist(), limit=1).points[0]
print(best.payload["file"])        # → q3_revenue_chart.png

# Approach 1 (simplest) — caption every image with a vision LLM, then embed the caption as normal text.
'''

LATE_CODE = '''\
from qdrant_client import QdrantClient, models

client = QdrantClient(":memory:")

# Each point stores a LIST of vectors (one per token); compare with MaxSim
client.create_collection(
    "passages_colbert",
    vectors_config=models.VectorParams(
        size=128,
        distance=models.Distance.COSINE,
        multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM),
    ),
)

# token_vectors would come from a ColBERT model (e.g. fastembed's
# LateInteractionTextEmbedding("colbert-ir/colbertv2.0")); random here for shape only
import numpy as np
token_vectors = np.random.rand(12, 128).tolist()           # 12 tokens × 128 numbers
client.upsert("passages_colbert", points=[models.PointStruct(id=1, vector=token_vectors)])

query_tokens = np.random.rand(4, 128).tolist()              # 4 query tokens
hits = client.query_points("passages_colbert", query=query_tokens, limit=5).points

# Common production pattern: fast single-vector search for top-100,
# then re-rank those 100 with the multi-vector "colbert" field (prefetch + query in one call).
'''

FEEDBACK_CODE = '''\
from qdrant_client import QdrantClient, models

client = QdrantClient(":memory:")
client.create_collection("cvs", vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE))
client.upsert("cvs", points=[
    models.PointStruct(id=1, vector=[0.9, 0.1, 0.0, 0.1], payload={"name": "Python backend dev"}),
    models.PointStruct(id=2, vector=[0.8, 0.2, 0.1, 0.0], payload={"name": "Django engineer"}),
    models.PointStruct(id=3, vector=[0.1, 0.9, 0.1, 0.0], payload={"name": "Graphic designer"}),
    models.PointStruct(id=4, vector=[0.2, 0.1, 0.9, 0.1], payload={"name": "Sales manager"}),
])

# "More like CV 1, less like CV 3" — positives/negatives can be point ids or raw vectors
hits = client.query_points(
    "cvs",
    query=models.RecommendQuery(
        recommend=models.RecommendInput(
            positive=[1],
            negative=[3],
            strategy=models.RecommendStrategy.AVERAGE_VECTOR,
        )
    ),
    limit=3,
).points
print([h.payload["name"] for h in hits])

# Newer releases add dedicated relevance-feedback query types on top of this idea —
# check the Qdrant docs for the version you run.
'''

EVAL_CODE = '''\
# Compare embedding models on YOUR data — 20–50 real questions is enough to start
from sentence_transformers import SentenceTransformer

passages = {"p1": "Refunds are issued within 14 days of receiving the returned item.",
            "p2": "Standard delivery takes 3-5 working days within the UK."}
questions = [("How long until I get my money back?", "p1"),
             ("When will my parcel arrive?", "p2")]

def recall_at_k(model_name, k=1):
    m = SentenceTransformer(model_name)
    ids = list(passages)
    P = m.encode([passages[i] for i in ids], normalize_embeddings=True)
    hits = 0
    for q, gold in questions:
        scores = P @ m.encode(q, normalize_embeddings=True)
        top = [ids[i] for i in scores.argsort()[::-1][:k]]
        hits += gold in top
    return hits / len(questions)

for name in ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]:
    print(name, recall_at_k(name, k=1))
'''

ENTERPRISE_CODE = '''\
from qdrant_client import QdrantClient, models

# 1) Authenticate — never hard-code keys; read them from env / a secret manager
import os
client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"])

# 2) Survive a node or data-centre failure: split into shards, keep 2 copies of each
client.create_collection(
    "contracts",
    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
    shard_number=2,
    replication_factor=2,          # each shard lives on 2 nodes (ideally in different zones)
    write_consistency_factor=2,    # a write succeeds only when both copies have it
)

# 3) Keep users' data apart with a payload filter (multi-tenancy)
client.create_payload_index("contracts", field_name="tenant_id",
                            field_schema=models.PayloadSchemaType.KEYWORD)
hits = client.query_points(
    "contracts", query=[0.0] * 384, limit=5,
    query_filter=models.Filter(must=[models.FieldCondition(key="tenant_id",
                                                           match=models.MatchValue(value="bank_a"))]),
).points

# 4) Back up before upgrades or re-embedding
client.create_snapshot(collection_name="contracts")
'''

VECTORLESS_CODE = '''\
# Tree-navigation retrieval (PageIndex-style) — simplified from rag_understanding/vectorless_rag.py
import json

tree = [
    {"id": "1",   "title": "Definitions",            "pages": "1-4"},
    {"id": "7",   "title": "Interest and Margin",    "pages": "21-25",
     "summary": "Margin ratchet tied to leverage; step-downs below 3.0x and 2.5x"},
    {"id": "7.3", "title": "Margin step-down table", "pages": "23"},
    {"id": "12",  "title": "Events of Default",      "pages": "40-48"},
]

def select_sections(question, tree, llm):
    prompt = (
        "Here is a document's table of contents as JSON.\\n"
        f"{json.dumps(tree)}\\n\\n"
        f"Question: {question}\\n"
        'Reply with JSON: {"node_ids": [...], "reasoning": "..."} — the sections to open.'
    )
    return json.loads(llm(prompt))["node_ids"]

def answer(question, tree, sections_text, llm):
    ids = select_sections(question, tree, llm)                  # LLM reads the CONTENTS page
    context = "\\n\\n".join(sections_text[i] for i in ids)      # then reads FULL sections
    return llm(f"Answer using only this text, cite section ids.\\n{context}\\n\\nQ: {question}")
'''

# ---------------------------------------------------------------------------
# Shared page layout
# ---------------------------------------------------------------------------


def _section(title: str) -> None:
    st.markdown(f"#### {title}")


def _use_skip(use: list[str], skip: list[str]) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.success("**✅ Use it when**\n" + "\n".join(f"- {u}" for u in use))
    with c2:
        st.warning("**🚫 Skip it when**\n" + "\n".join(f"- {s}" for s in skip))


def _encode(texts: list[str]) -> np.ndarray:
    from qdrant_pdf_pipeline import embed_texts  # lazy: loads torch only when a demo button is pressed
    vecs, _, _ = embed_texts(texts)
    return np.asarray(vecs, dtype=np.float32)


def _rrf(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, item in enumerate(lst, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


# ---------------------------------------------------------------------------
# 1. Hybrid search
# ---------------------------------------------------------------------------

HYBRID_DOCS = [
    "Error E1042: display driver failed to load",
    "If your monitor shows nothing after boot, reinstall the graphics driver",
    "Black screen on startup is often caused by a loose HDMI cable",
    "Error E2001: printer is out of paper",
    "How to change the screen brightness on your laptop",
    "The E1042 code also appears when the GPU overheats",
]


def show_hybrid() -> None:
    st.markdown("### 🔀 Hybrid search by default")
    plain_english(
        "Run **two searches at once** — one by *meaning* (dense vectors) and one by *exact words* (sparse / BM25) — "
        "and merge the two ranked lists. Meaning search understands *'screen goes black'* ≈ *'monitor shows "
        "nothing'*; keyword search never misses an exact code like *E1042*. Together they miss far less.",
        analogy="Asking two shop assistants: one knows what you *mean*, the other knows every product code by heart. "
                "You trust the items both of them point to.",
    )

    _section("⚙️ How it works, step by step")
    st.markdown("""
1. **Store two vectors per chunk.** A *dense* vector from the embedding model (384 numbers that capture meaning) and a
   *sparse* vector (only the words that appear, with their counts — mostly zeros, hence *sparse*).
2. **Search both** with the same question: dense finds paraphrases, sparse finds exact words, names and codes.
3. **Fuse with RRF (Reciprocal Rank Fusion).** Every result gets `1 / (60 + rank)` from each list it appears in.
   Raw scores aren't compared (cosine and BM25 use different scales) — only **positions** count.
4. **Return the top fused results.** Items near the top of *both* lists win.
""")

    _section("🌍 Worked example — RRF by hand")
    st.markdown("Question: **\"E1042 screen goes black\"**. Suppose the two searches return:")
    c1, c2 = st.columns(2)
    c1.markdown("**Keyword (BM25) ranking**\n1. Error E1042: display driver…\n2. The E1042 code also appears…\n3. Black screen on startup…")
    c2.markdown("**Meaning (dense) ranking**\n1. Black screen on startup…\n2. If your monitor shows nothing…\n3. Error E1042: display driver…")
    st.markdown("""
| Document | Keyword rank | Meaning rank | RRF score |
|---|---|---|---|
| Error E1042: display driver… | 1 | 3 | 1/61 + 1/63 = **0.0323** |
| Black screen on startup… | 3 | 1 | 1/63 + 1/61 = **0.0323** |
| The E1042 code also appears… | 2 | — | 1/62 = 0.0161 |
| If your monitor shows nothing… | — | 2 | 1/62 = 0.0161 |

The two documents that **both** searches liked rise to the top. Neither search alone would put both there.
""")

    _section("🧪 Live demo — real Qdrant, real models")
    st.caption("Builds an in-memory Qdrant collection with dense (MiniLM) + sparse (BM25) vectors for the six "
               "support articles below, then runs the three kinds of search.")
    with st.expander("The six documents"):
        for d in HYBRID_DOCS:
            st.markdown(f"- {d}")
    q = st.text_input("Your question", "E1042 screen goes black", key="wn_hybrid_q")
    if st.button("Run dense vs keyword vs hybrid", key="wn_hybrid_run"):
        try:
            from qdrant_client import QdrantClient, models
            from sparse_bm25 import sparse_encode

            def to_sparse(text):
                indices, values = sparse_encode(text)
                return models.SparseVector(indices=indices, values=values)

            client = QdrantClient(":memory:")
            client.create_collection(
                "demo",
                vectors_config={"dense": models.VectorParams(size=384, distance=models.Distance.COSINE)},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            dense = _encode(HYBRID_DOCS + [q])
            client.upsert("demo", points=[
                models.PointStruct(id=i, vector={"dense": dense[i].tolist(),
                                                 "bm25": to_sparse(t)},
                                   payload={"text": t})
                for i, t in enumerate(HYBRID_DOCS)
            ])
            qd, qs = dense[-1].tolist(), to_sparse(q)
            res = {
                "🧠 Meaning only (dense)": client.query_points("demo", query=qd, using="dense", limit=4).points,
                "🔤 Keywords only (BM25)": client.query_points("demo", query=qs, using="bm25", limit=4).points,
                "🔀 Hybrid (RRF)": client.query_points(
                    "demo",
                    prefetch=[models.Prefetch(query=qd, using="dense", limit=10),
                              models.Prefetch(query=qs, using="bm25", limit=10)],
                    query=models.FusionQuery(fusion=models.Fusion.RRF), limit=4).points,
            }
            cols = st.columns(3)
            for col, (name, pts) in zip(cols, res.items()):
                with col:
                    st.markdown(f"**{name}**")
                    if not pts:
                        st.caption("No results (no shared words).")
                    for rank, p in enumerate(pts, 1):
                        st.markdown(f"{rank}. {p.payload['text']}  \n`score {p.score:.3f}`")
            st.info("Look at where the **E1042** documents and the **black screen / monitor** documents land in each "
                    "column. Hybrid scores are RRF scores (rank-based), so don't compare them with cosine scores. "
                    "Qdrant's built-in RRF uses a small constant (k = 2, counting ranks from 0), so its numbers are "
                    "bigger than the k = 60 hand example above — the ranking logic is the same.")
        except Exception as e:
            st.warning(f"Demo couldn't run here: {e}")

    _section("💻 Code — hybrid search in Qdrant")
    st.code(HYBRID_CODE, language="python")
    st.caption("This is the same set-up as the 📦 Qdrant PDF lab when you tick *Hybrid (dense + sparse)*.")

    _use_skip(
        ["Users type product codes, error numbers, names or legal references",
         "You see 'it didn't find X but the word X is right there!' complaints",
         "You want one sensible production default"],
        ["Queries are always long natural-language questions with no special terms",
         "You can't afford storing a second (sparse) vector per chunk — rare"],
    )
    key_takeaways([
        "Hybrid = dense (meaning) + sparse (keywords), merged by **rank** with RRF.",
        "RRF ignores raw scores, so two searches with different score scales can be combined safely.",
        "Most vector databases now do the fusion server-side in **one** query.",
        "It's the most common 2026 default — turn it on unless you have a reason not to.",
    ])


# ---------------------------------------------------------------------------
# 2. Quantization
# ---------------------------------------------------------------------------

def _quant_experiment(n: int, dims: int, oversample: int, seed: int = 0) -> pd.DataFrame:
    """Measure recall@10 of int8 / binary quantization (with and without rescoring) vs exact float32 search."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(max(8, n // 200), dims))
    X = centers[rng.integers(0, len(centers), n)] + 0.7 * rng.normal(size=(n, dims))
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    Q = X[rng.choice(n, 50, replace=False)] + 0.15 * rng.normal(size=(50, dims)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    k = 10
    exact = np.argsort(-(Q @ X.T), axis=1)[:, :k]

    scale = np.quantile(np.abs(X), 0.99)
    X8 = np.clip(np.round(X / scale * 127), -127, 127).astype(np.int8)
    Xb = np.packbits(X > 0, axis=1)
    Qb = np.packbits(Q > 0, axis=1)

    popcount = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    approx = {
        "int8": Q @ X8.T.astype(np.float32),
        # Hamming distance: fewer differing bits = closer (negated so bigger = better)
        "binary": -np.stack([popcount[Xb ^ qb].sum(axis=1) for qb in Qb]),
    }

    def recall(cands: np.ndarray) -> float:
        return float(np.mean([len(set(c[:k]) & set(e)) / k for c, e in zip(cands, exact)]))

    rows = [{"format": "float32 (exact)", "bytes / vector": dims * 4, "size vs float32": "1×", "recall@10": 1.0}]
    for name, scores in approx.items():
        order = np.argsort(-scores, axis=1)
        plain = recall(order)
        cands = order[:, : k * oversample]
        resc = np.array([c[np.argsort(-(X[c] @ q))] for c, q in zip(cands, Q)])
        size = dims if name == "int8" else dims / 8
        rows.append({"format": f"{name}", "bytes / vector": int(size), "size vs float32": f"{dims * 4 / size:.0f}×",
                     "recall@10": round(plain, 3)})
        rows.append({"format": f"{name} + rescore ({oversample}× candidates)", "bytes / vector": int(size),
                     "size vs float32": f"{dims * 4 / size:.0f}×", "recall@10": round(recall(resc), 3)})
    return pd.DataFrame(rows)


def show_quantization() -> None:
    st.markdown("### 🗜️ Quantization everywhere")
    plain_english(
        "Store each number in a vector with **fewer bits**. A normal number (float32) takes 32 bits; int8 takes 8 "
        "(4× smaller); binary takes just 1 (32× smaller). You lose a little precision, so you search the small "
        "version first and then **re-check the shortlist** with the full-precision originals.",
        analogy="Photo thumbnails: you scroll through tiny thumbnails to find candidates fast, then open the "
                "full-resolution photo of the few that look right.",
    )

    _section("⚙️ How it works, step by step")
    st.markdown("""
1. **Pick a format.**
   - **int8 (scalar):** squeeze each number's range (e.g. −0.12…+0.12) into −127…+127 and round to a whole number.
   - **binary:** keep only the **sign** — positive → 1, negative → 0. 1536 numbers become 1536 bits = 192 bytes.
2. **Keep the small copy in RAM** (fast) and the float32 originals on **disk** (cheap).
3. **Search the small copy**, but fetch extra candidates (*oversampling*, e.g. 2× or 3× the results you need).
4. **Rescore** those candidates with the originals and return the true best ones.
""")

    _section("🌍 Worked example — one vector, three formats")
    v = np.array([0.12, -0.05, 0.31, -0.27, 0.02, 0.18], dtype=np.float32)
    scale = np.abs(v).max()
    v8 = np.round(v / scale * 127).astype(int)
    vb = (v > 0).astype(int)
    st.dataframe(pd.DataFrame({
        "float32 (original)": v.round(3),
        "int8 (÷ 0.31 × 127, rounded)": v8,
        "back to float from int8": (v8 / 127 * scale).round(3),
        "binary (sign only)": vb,
    }).T, use_container_width=True)
    st.caption("int8 keeps the numbers almost exactly; binary keeps only 'positive or negative'. "
               "For a 1536-number vector: float32 = 6,144 bytes, int8 = 1,536 bytes, binary = 192 bytes.")

    _section("🧪 Live experiment — measured recall, not made-up numbers")
    st.caption("Generates clustered random vectors, quantizes them for real and measures how many of the true "
               "top-10 neighbours each format still finds (recall@10).")
    c1, c2, c3 = st.columns(3)
    n = c1.select_slider("Vectors", [2_000, 5_000, 10_000], value=5_000, key="wn_q_n")
    dims = c2.select_slider("Dimensions", [128, 384, 768], value=384, key="wn_q_d")
    over = c3.select_slider("Oversampling for rescore", [1, 2, 3, 5], value=3, key="wn_q_o")
    if st.button("Run the experiment", key="wn_q_run"):
        df = _quant_experiment(int(n), int(dims), int(over))
        st.dataframe(df, use_container_width=True, hide_index=True)
        fig = go.Figure(go.Bar(x=df["format"], y=df["recall@10"], text=df["recall@10"], textposition="outside"))
        fig.update_layout(height=330, yaxis=dict(range=[0, 1.1], title="recall@10"))
        st.plotly_chart(fig, use_container_width=True)
        st.info("Notice how much **rescoring** recovers — especially for binary. Synthetic data; real embeddings "
                "usually behave similarly for int8, while binary depends a lot on the model.")

    _section("💻 Code — turning it on in Qdrant")
    st.code(QUANT_CODE, language="python")
    st.caption("Newer releases keep adding formats (e.g. Qdrant's 2026 TurboQuant types such as a 16-bit option). "
               "Check the release notes for your version.")

    _use_skip(
        ["RAM is your biggest bill (usually above a few million vectors)",
         "int8: almost always safe — try it first",
         "binary: very large collections with models that tolerate it, always with rescoring"],
        ["Small collections — the savings don't matter",
         "You can't measure recall before and after the change"],
    )
    key_takeaways([
        "int8 ≈ 4× smaller with a small recall loss; binary ≈ 32× smaller with a bigger loss.",
        "**Oversample + rescore** with the originals gets most of the accuracy back.",
        "Keep originals on disk, the small copy in RAM — that's where the cost saving comes from.",
        "Always measure recall@k on your own data before and after.",
    ])


# ---------------------------------------------------------------------------
# 3. Matryoshka
# ---------------------------------------------------------------------------

MATRY_DOCS = [
    "How do I reset my password?",
    "I forgot my login details and can't sign in",
    "What are your opening hours on Sunday?",
    "Is the shop open at the weekend?",
    "How much does delivery to France cost?",
    "Shipping prices for international orders",
    "My card payment was declined",
    "Why was my payment rejected?",
]


def show_matryoshka() -> None:
    st.markdown("### 🪆 Matryoshka dimensions")
    plain_english(
        "Some embedding models are trained so that the **first part of the vector is already a good, smaller "
        "vector**. You can keep, say, the first 512 of 3072 numbers and still search well — with an index 6× smaller. "
        "It only works for models **trained this way**; cutting any other model's vector badly damages it.",
        analogy="Russian nesting dolls (matryoshka): each smaller doll is a complete doll, not a broken piece of the "
                "big one. A normal model is more like a jigsaw — remove half the pieces and the picture is gone.",
    )

    _section("⚙️ How it works")
    st.markdown("""
1. **During training**, the model is scored not only on its full vector but also on its first 64, 128, 256, 512…
   numbers. So it learns to pack the **most important** information at the front.
2. **When you use it**, you choose a size: keep the first *N* numbers (and re-normalise to length 1).
3. **Store and search** the short vectors as normal. Queries must be cut to the **same** size.
""")
    st.markdown("""
| Model | Full size | Common shortened sizes | Matryoshka-trained? |
|---|---|---|---|
| OpenAI text-embedding-3-large | 3072 | 256 / 512 / 1024 | ✅ (`dimensions=` parameter) |
| OpenAI text-embedding-3-small | 1536 | 512 | ✅ |
| nomic-embed-text-v1.5 | 768 | 64–512 | ✅ |
| Qwen3-Embedding | up to 4096 | 32 → full | ✅ |
| all-MiniLM-L6-v2 (this app) | 384 | — | ❌ — cutting it hurts |
""")

    _section("🌍 Worked example — the money")
    st.markdown("""
10 million chunks with text-embedding-3-large:
- **3072 numbers × 4 bytes × 10M = 123 GB** of vectors
- **512 numbers × 4 bytes × 10M = 20 GB** → about **6× less RAM**, often for only a few % lower recall
- Add int8 quantization on top → about **5 GB**
""")

    _section("🧪 Live demo — what happens if you cut a NON-Matryoshka model")
    st.caption("MiniLM was *not* trained this way. We embed 8 sentences, keep only the first N numbers, and check "
               "whether each sentence still finds its paraphrase partner as its nearest neighbour.")
    keep = st.select_slider("Keep the first N of 384 numbers", [16, 32, 64, 128, 192, 384], value=64, key="wn_m_keep")
    if st.button("Compare full vs cut vectors", key="wn_m_run"):
        try:
            V = _encode(MATRY_DOCS)

            def nn_partner_ok(M: np.ndarray) -> list[bool]:
                M = M / np.linalg.norm(M, axis=1, keepdims=True)
                S = M @ M.T
                np.fill_diagonal(S, -np.inf)
                return [int(S[i].argmax()) == (i ^ 1) for i in range(len(M))]  # partners are pairs (0,1), (2,3)…

            full_ok, cut_ok = nn_partner_ok(V), nn_partner_ok(V[:, :keep])
            st.dataframe(pd.DataFrame({
                "sentence": MATRY_DOCS,
                "full 384 → finds partner?": ["✅" if x else "❌" for x in full_ok],
                f"first {keep} → finds partner?": ["✅" if x else "❌" for x in cut_ok],
            }), use_container_width=True, hide_index=True)
            st.metric(f"Correct partners with {keep} numbers", f"{sum(cut_ok)}/8", delta=f"{sum(cut_ok) - sum(full_ok)} vs full")
            st.info("With few numbers, a non-Matryoshka model starts confusing sentences. A Matryoshka model keeps "
                    "working at much smaller sizes — that's the whole point of training it that way.")
        except Exception as e:
            st.warning(f"Demo couldn't run here: {e}")

    _section("💻 Code")
    st.code(MATRYOSHKA_CODE, language="python")

    _use_skip(
        ["Your model is Matryoshka-trained (check the model card)",
         "RAM / storage cost matters, or you want a fast first-pass search with short vectors",
         "Combine with quantization for the biggest savings"],
        ["Your model isn't Matryoshka-trained — e.g. MiniLM",
         "You haven't measured recall at the shorter size on your own questions"],
    )
    key_takeaways([
        "Matryoshka models put the most important information in the **first** numbers.",
        "Cut documents **and** queries to the same size, and re-normalise.",
        "Cutting a normal model's vectors damages search — the demo shows it.",
        "Shorter vectors + int8 can cut memory 20× or more; always re-check recall.",
    ])


# ---------------------------------------------------------------------------
# 4. Multimodal
# ---------------------------------------------------------------------------

def show_multimodal() -> None:
    st.markdown("### 🖼️ Multimodal embeddings")
    plain_english(
        "Put **text, images and whole PDF pages into the same vector space**, so a normal text question can find a "
        "chart, a photo or a scanned page. Before this, anything that wasn't text was invisible to search.",
        analogy="A librarian who can read the words **and** look at the pictures — ask *'the slide with the falling "
                "sales line'* and they hand you the right slide.",
    )

    _section("⚙️ Three ways to do it")
    st.markdown("""
| Approach | How it works | Good at | Watch out for |
|---|---|---|---|
| **1. Caption → text** | A vision LLM writes a description of each image/table; you embed that text as normal | Simplest; works with any text vector DB | Captions miss details; one LLM call per image |
| **2. Shared space (CLIP-style)** | One model embeds images and text into the same vector space | Photos, products, visual search | Weak on dense text inside images |
| **3. Page images (ColPali-style)** | Embed a screenshot of every PDF page (multi-vector) | Slides, charts, scanned forms, complex layouts | More storage; newer tooling |

In 2026 general-purpose **multimodal embedding models** (e.g. Gemini Embedding 2, announced Mar 2026) accept text,
images and PDFs (some also audio/video) directly, making approach 2 much more capable.
""")

    _section("🌍 Worked example — annual report Q&A")
    st.markdown("""
**Question:** *"How did Q3 revenue compare with Q2?"*

- **Text-only RAG:** the answer is in a **bar chart** on page 12. The text around it says *"see Figure 4"*. Text search
  returns that sentence — the LLM can't answer.
- **Approach 1:** a vision model captioned Figure 4 as *"Bar chart: revenue Q1 £4.1m, Q2 £4.6m, Q3 £5.2m"*. That text is
  embedded, found, and the LLM answers *"Q3 was £0.6m higher than Q2"*.
- **Approach 3:** page 12's image itself is retrieved and passed to a vision LLM, which reads the chart directly.
""")
    simulated_note("The revenue figures in this example")

    _section("💻 Code — CLIP: text question finds an image")
    st.code(MULTIMODAL_CODE, language="python")
    st.caption("Not run in this app (the CLIP model is a ~600 MB download). The Qdrant part is identical to text search.")

    _use_skip(
        ["Answers live in charts, diagrams, photos, scans or slides",
         "Product catalogues and visual search (*'shoes like this photo'*)"],
        ["Documents are plain text — it only adds cost",
         "You can extract the tables as text reliably — approach 1 is then enough"],
    )
    key_takeaways([
        "Multimodal = images and text in one searchable space.",
        "Start with **captions → text** (approach 1); move to CLIP or page images when captions aren't enough.",
        "The vector database doesn't change — only the embedding model does.",
    ])


# ---------------------------------------------------------------------------
# 5. Late interaction
# ---------------------------------------------------------------------------

def show_late_interaction() -> None:
    st.markdown("### 🔬 Late interaction / multi-vector")
    plain_english(
        "Normal search squashes a whole passage into **one** vector. Late interaction keeps **one small vector per "
        "word** and, at search time, lets each question word find its **best-matching** word in the passage. "
        "More precise — especially for long or detailed passages — but needs much more storage.",
        analogy="Comparing two recipes by their one-line summary vs checking, ingredient by ingredient, whether "
                "each thing on your list appears in the recipe.",
    )

    _section("⚙️ How it works — MaxSim")
    st.markdown("""
1. A ColBERT-style model gives **every token** (word piece) its own vector — e.g. 128 numbers each.
2. For each **question token**, find the most similar **passage token** (the *max* similarity).
3. **Add up** those maxima → the passage's score. This is called **MaxSim**.
4. Because every question word must find a partner, a passage that covers *all* parts of the question wins.
""")

    _section("🧪 Worked example with real arithmetic")
    st.caption("Tiny 4-number 'token vectors' made by hand so you can follow the maths. The numbers mean roughly "
               "[cheapness, air travel, Paris, Rome].")
    q_tokens = {"cheap": [1.0, 0.1, 0.0, 0.0], "flights": [0.1, 1.0, 0.0, 0.0], "paris": [0.0, 0.1, 1.0, 0.0]}
    docs = {
        "A: Budget airfare deals to Paris": {"budget": [0.9, 0.2, 0.0, 0.0], "airfare": [0.2, 0.95, 0.0, 0.0],
                                             "deals": [0.6, 0.3, 0.0, 0.0], "paris": [0.0, 0.1, 1.0, 0.0]},
        "B: Luxury hotels in Paris": {"luxury": [-0.6, 0.0, 0.1, 0.1], "hotels": [0.0, 0.3, 0.2, 0.1],
                                      "paris": [0.0, 0.1, 1.0, 0.0]},
        "C: Cheap flights to Rome": {"cheap": [1.0, 0.1, 0.0, 0.0], "flights": [0.1, 1.0, 0.0, 0.0],
                                     "rome": [0.0, 0.1, 0.0, 1.0]},
    }

    def unit(v):
        v = np.asarray(v, dtype=float)
        return v / np.linalg.norm(v)

    rows = []
    for name, toks in docs.items():
        sims = {qt: max(float(unit(qv) @ unit(dv)) for dv in toks.values()) for qt, qv in q_tokens.items()}
        best = {qt: max(toks, key=lambda t: float(unit(qv) @ unit(toks[t]))) for qt, qv in q_tokens.items()}
        single = float(unit(np.mean([unit(v) for v in q_tokens.values()], axis=0))
                       @ unit(np.mean([unit(v) for v in toks.values()], axis=0)))
        rows.append({"passage": name,
                     **{f"'{qt}' best match": f"{best[qt]} ({sims[qt]:.2f})" for qt in q_tokens},
                     "MaxSim total": round(sum(sims.values()), 2),
                     "single averaged vector (cosine)": round(single, 2)})
    df = pd.DataFrame(rows).sort_values("MaxSim total", ascending=False)
    st.markdown("Question: **\"cheap flights paris\"**")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.info("Passage A wins: *cheap*→*budget*, *flights*→*airfare*, *paris*→*paris* — every question word finds a "
            "strong partner even though only one word is identical. C matches two words exactly, but *paris* finds "
            "no good partner (wrong city), so its total drops. B has Paris but nothing about cheap flights.")

    _section("💾 The cost")
    st.markdown("""
A 200-token passage: **1 vector × 384 numbers** (single) vs **200 vectors × 128 numbers** (multi-vector) ≈ **67× more
storage**. That's why the usual pattern is: fast single-vector (or hybrid) search for the top 100 → **re-rank only those
100** with multi-vector MaxSim.
""")

    _section("💻 Code — multi-vector collection in Qdrant")
    st.code(LATE_CODE, language="python")

    _use_skip(
        ["Precision matters and passages are long or detailed (legal, technical, scientific)",
         "As a **re-ranking** step on top-100 candidates",
         "Visual document search (ColPali embeds page patches the same way)"],
        ["Storage is tight and single-vector search is already good enough",
         "You need the simplest possible stack — try a cross-encoder reranker first"],
    )
    key_takeaways([
        "Late interaction = one vector per token, scored with **MaxSim**.",
        "Each question word must find a partner, so passages that cover the whole question win.",
        "Much more storage — usually used to **re-rank** a shortlist, not to search everything.",
    ])


# ---------------------------------------------------------------------------
# 6. Relevance feedback
# ---------------------------------------------------------------------------

FEEDBACK_ITEMS = {
    "Python backend developer": (0.85, 0.25), "Django engineer": (0.75, 0.15), "Data engineer (Python, SQL)": (0.65, 0.60),
    "Java backend developer": (0.90, 0.05), "Front-end React developer": (0.35, 0.15), "UX designer": (0.10, 0.20),
    "Machine-learning engineer": (0.55, 0.85), "Data scientist": (0.30, 0.90), "BI analyst": (0.20, 0.60),
}


def show_relevance_feedback() -> None:
    st.markdown("### 👍 Relevance feedback")
    plain_english(
        "Instead of rewriting the question, the user marks results as **good 👍** or **bad 👎** and the search moves "
        "**towards** the good ones and **away** from the bad ones. Under the hood the question's vector is nudged.",
        analogy="Telling a friend helping you house-hunt *'more like the second flat, nothing like the third'* — "
                "they instantly understand what you want without a long explanation.",
    )

    _section("⚙️ How it works")
    st.markdown("""
The classic recipe (**Rocchio**, from 1971 and still used):

`new query = query + α · average(👍 vectors) − β · average(👎 vectors)`

In the 2-D demo below we use the same idea as a *move*: step a fraction α **towards** the centre of the 👍 items and a
fraction β **away from** the centre of the 👎 items, then show the closest CVs.

Vector databases build this in. Qdrant's **Recommend API** takes positive and negative examples (point ids or vectors);
in 2026 Qdrant 1.17 added a dedicated *Relevance Feedback* query on top of the same idea.
""")

    _section("🧪 Live demo — move the query with your clicks")
    st.caption("Each CV is a 2-number vector: x ≈ 'backend / engineering', y ≈ 'data / ML'. The search starts at "
               "'Python developer' (★). Real arithmetic; results ranked by distance (smaller = closer).")
    names = list(FEEDBACK_ITEMS)
    q = np.array([0.70, 0.35])
    c1, c2 = st.columns(2)
    pos = c1.multiselect("👍 More like…", names, default=["Machine-learning engineer"], key="wn_fb_pos")
    neg = c2.multiselect("👎 Less like…", [n for n in names if n not in pos], default=["Java backend developer"],
                         key="wn_fb_neg")
    alpha, beta = 0.6, 0.3
    new_q = q.copy()
    if pos:
        new_q = new_q + alpha * (np.mean([FEEDBACK_ITEMS[n] for n in pos], axis=0) - q)
    if neg:
        new_q = new_q - beta * (np.mean([FEEDBACK_ITEMS[n] for n in neg], axis=0) - q)

    def top3(v):
        return sorted(((n, float(np.linalg.norm(v - np.asarray(p)))) for n, p in FEEDBACK_ITEMS.items()
                       if n not in pos + neg), key=lambda t: t[1])[:3]

    fig = go.Figure()
    for n, (x, y) in FEEDBACK_ITEMS.items():
        color = "green" if n in pos else "red" if n in neg else "gray"
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[n], textposition="top center",
                                 marker=dict(size=11, color=color), showlegend=False))
    fig.add_trace(go.Scatter(x=[q[0]], y=[q[1]], mode="markers+text", text=["★ original query"],
                             textposition="bottom center", marker=dict(size=18, symbol="star", color="blue"),
                             showlegend=False))
    fig.add_trace(go.Scatter(x=[new_q[0]], y=[new_q[1]], mode="markers+text", text=["★ after feedback"],
                             textposition="bottom center", marker=dict(size=18, symbol="star", color="orange"),
                             showlegend=False))
    fig.add_annotation(x=new_q[0], y=new_q[1], ax=q[0], ay=q[1], xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=3, arrowcolor="orange")
    fig.update_layout(height=420, xaxis=dict(range=[-0.05, 1.05], title="backend / engineering"),
                      yaxis=dict(range=[-0.05, 1.05], title="data / ML"))
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.markdown("**Top 3 before** (distance)\n" + "\n".join(f"{i}. {n} ({s:.2f})" for i, (n, s) in enumerate(top3(q), 1)))
    c2.markdown("**Top 3 after feedback** (distance)\n"
                + "\n".join(f"{i}. {n} ({s:.2f})" for i, (n, s) in enumerate(top3(new_q), 1)))
    st.caption(f"α = {alpha} (pull towards 👍), β = {beta} (push away from 👎). Already-rated CVs are hidden from results.")

    _section("💻 Code — Qdrant Recommend API")
    st.code(FEEDBACK_CODE, language="python")

    _use_skip(
        ["Users browse results and can click 👍/👎 (recruiting, shopping, research tools)",
         "The question is hard to put into words, but easy to recognise when seen"],
        ["One-shot Q&A / RAG where nobody rates results",
         "Feedback could be gamed or is very noisy"],
    )
    key_takeaways([
        "Relevance feedback nudges the query vector towards 👍 and away from 👎 examples.",
        "In Qdrant: the Recommend API (positive / negative examples), plus newer dedicated feedback queries.",
        "Great for exploring; not needed for plain question-answering.",
    ])


# ---------------------------------------------------------------------------
# 7. Leaderboards
# ---------------------------------------------------------------------------

EVAL_PASSAGES = {
    "p1": "Refunds are issued within 14 days of receiving the returned item.",
    "p2": "Standard delivery takes 3-5 working days within the UK.",
    "p3": "You can change your password from the Account Settings page.",
    "p4": "Our customer service team is available Monday to Friday, 9am to 6pm.",
    "p5": "Items can be returned free of charge within 30 days of purchase.",
    "p6": "We accept Visa, Mastercard, American Express and PayPal.",
}
EVAL_QUESTIONS = [
    ("How long until I get my money back?", "p1"),
    ("When will my parcel arrive?", "p2"),
    ("I forgot my login, how do I set a new one?", "p3"),
    ("What time can I phone support?", "p4"),
    ("Can I send something back if I don't like it?", "p5"),
    ("Do you take Amex?", "p6"),
    ("Is shipping quick inside Britain?", "p2"),
    ("What cards can I pay with?", "p6"),
]


def _word_overlap_scores(q: str, passages: list[str]) -> np.ndarray:
    tok = lambda s: {w.strip(".,?!").lower() for w in s.split()}  # noqa: E731
    qs = tok(q)
    return np.array([len(qs & tok(p)) / max(1, len(qs | tok(p))) for p in passages])


def _metrics(score_rows: list[np.ndarray], ids: list[str]) -> dict:
    r1 = r3 = mrr = 0.0
    for scores, (_, gold) in zip(score_rows, EVAL_QUESTIONS):
        order = [ids[i] for i in np.argsort(-scores, kind="stable")]
        rank = order.index(gold) + 1
        r1 += rank == 1
        r3 += rank <= 3
        mrr += 1 / rank
    n = len(EVAL_QUESTIONS)
    return {"recall@1": round(r1 / n, 2), "recall@3": round(r3 / n, 2), "MRR": round(mrr / n, 2)}


def show_leaderboards() -> None:
    st.markdown("### 🏁 Leaderboards move fast")
    plain_english(
        "**MTEB** is a public scoreboard where embedding models compete on dozens of tasks. The top spots change every "
        "few months — in 2026 open models based on Qwen3 and Gemma lead, and OpenAI's text-embedding-3 is mid-table. "
        "But a leaderboard average is **not** your data. The only score that matters is how a model does on **your** "
        "questions.",
        analogy="A car's official fuel-economy figure vs what you actually get on your own commute.",
    )

    _section("⚙️ How to choose a model, step by step")
    st.markdown("""
1. **Shortlist 2–3 models** from MTEB's *Retrieval* tab in your language and a size you can afford.
2. **Write 20–50 real questions** your users ask, and note which passage answers each one (the *gold* answer).
3. **Embed your passages with each model** and run every question.
4. **Measure:** recall@k (*is the right passage in the top k?*) and MRR (*how high is it on average?*).
5. **Pick** the best score that fits your budget, latency and hosting rules — not the leaderboard #1.
6. **Re-run** this test whenever you consider switching models (switching means re-embedding everything).
""")
    st.markdown("""
| Metric | Plain English | Example |
|---|---|---|
| **recall@1** | How often the right passage is **first** | 6 of 8 questions → 0.75 |
| **recall@3** | How often it's in the **top 3** (what RAG usually feeds the LLM) | 8 of 8 → 1.00 |
| **MRR** | Average of 1/rank — 1st place = 1, 2nd = 0.5, 3rd = 0.33 | ranks 1, 1, 2 → (1 + 1 + 0.5) / 3 = 0.83 |
""")

    _section("🧪 Live demo — a mini evaluation on a mini dataset")
    st.caption("6 help-centre passages and 8 questions written in *different* words from the answers. We compare "
               "word-overlap search with the MiniLM model on the same test.")
    with st.expander("See the test set"):
        st.dataframe(pd.DataFrame([{"question": q, "gold passage": EVAL_PASSAGES[g]} for q, g in EVAL_QUESTIONS]),
                     use_container_width=True, hide_index=True)
    ids = list(EVAL_PASSAGES)
    passages = [EVAL_PASSAGES[i] for i in ids]
    rows = [{"method": "Word overlap (no model)",
             **_metrics([_word_overlap_scores(q, passages) for q, _ in EVAL_QUESTIONS], ids)}]
    if st.button("Also score the MiniLM model", key="wn_eval_run"):
        try:
            V = _encode(passages + [q for q, _ in EVAL_QUESTIONS])
            P, Q = V[: len(passages)], V[len(passages):]
            rows.append({"method": "all-MiniLM-L6-v2", **_metrics([P @ q for q in Q], ids)})
        except Exception as e:
            st.warning(f"Couldn't load the model here: {e}")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("This is exactly the test you'd run to compare two embedding models — swap the method for model B.")

    _section("💻 Code — compare models on your own questions")
    st.code(EVAL_CODE, language="python")

    _use_skip(
        ["Choosing an embedding model for a new project",
         "Deciding whether a newer model is worth re-embedding everything"],
        ["Picking purely from the leaderboard rank",
         "Testing with questions that copy the passage wording (too easy — every model passes)"],
    )
    key_takeaways([
        "Leaderboards are a **shortlist**, not a decision.",
        "20–50 real questions with known answers is enough to compare models.",
        "Track **recall@k** and **MRR**; re-test before any model switch.",
    ])


# ---------------------------------------------------------------------------
# 8. Enterprise operations
# ---------------------------------------------------------------------------

ENTERPRISE_CHECKS = [
    ("Authentication (API keys / JWT / SSO)", "Who is allowed to connect at all?"),
    ("Role-based access control", "Can this user read, write or only search this collection?"),
    ("Multi-tenancy isolation", "Can customer A ever see customer B's documents?"),
    ("Replication across zones (multi-AZ)", "Does a data-centre outage take search down?"),
    ("Backups / snapshots + tested restore", "Can we recover from a bad re-ingest or deletion?"),
    ("Audit logging", "Can we prove who searched or changed what, and when?"),
    ("Encryption in transit and at rest", "Is data protected on the wire and on disk?"),
    ("Monitoring (latency, recall, errors)", "Will we notice when search quality drops?"),
]


def show_enterprise() -> None:
    st.markdown("### 🏢 Enterprise operations")
    plain_english(
        "A demo needs search that works. A bank, hospital or large company also needs to **control who can see what, "
        "survive outages, prove what happened, and recover from mistakes**. In 2026 managed vector databases added these "
        "as standard (e.g. Qdrant Cloud added GPU indexing, Multi-AZ clusters and audit logging in Apr 2026).",
        analogy="A home kitchen vs a restaurant kitchen: same cooking, but the restaurant also needs hygiene "
                "certificates, fire exits, stock records and a backup supplier.",
    )

    _section("⚙️ The building blocks")
    st.markdown("""
- **Sharding** — split a collection across several machines so it can grow beyond one.
- **Replication** — keep 2+ copies of every shard on different machines (ideally different *availability zones*).
- **Consistency** — how many copies must confirm a write before it counts.
- **Multi-tenancy** — many customers in one collection, kept apart by a `tenant_id` filter on **every** query.
- **Snapshots** — point-in-time backups of a collection; restore after a bad re-ingest.
- **Audit logs** — a record of every API call: who, what, when.
- **RBAC** — role-based access control: read-only analysts, write-access pipelines, admin operators.
""")

    _section("🌍 Worked example — a bank's contract search")
    st.markdown("""
A bank lets 3 business units search 2M contracts.
- Each chunk carries `tenant_id` and every query **must** filter on it → units never see each other's contracts.
- `replication_factor=2` across two zones → one zone failing doesn't stop search.
- A nightly snapshot → when a buggy ingest corrupts data on Tuesday, they restore Monday night's version.
- Audit logs → the regulator asks *"who searched for client X in March?"* and gets an answer.
""")

    _section("🧪 Readiness checklist — tick what you already have")
    have = [st.checkbox(f"**{name}** — {why}", key=f"wn_ent_{i}") for i, (name, why) in enumerate(ENTERPRISE_CHECKS)]
    score = sum(have)
    st.progress(score / len(ENTERPRISE_CHECKS), text=f"{score} / {len(ENTERPRISE_CHECKS)} in place")
    missing = [name for (name, _), h in zip(ENTERPRISE_CHECKS, have) if not h]
    if missing:
        st.warning("**Still to do before production:** " + ", ".join(missing))
    else:
        st.success("All the basics are covered — now load-test and rehearse a restore.")

    _section("💻 Code — replication, tenant filter, snapshot")
    st.code(ENTERPRISE_CODE, language="python")
    st.caption("Sharding and replication only take effect on a multi-node cluster; a single local Qdrant ignores them.")

    _use_skip(
        ["Moving from prototype to a company-wide or customer-facing system",
         "Regulated data (finance, health, legal, personal data)"],
        ["Learning, prototypes and internal demos — don't let this slow you down early"],
    )
    key_takeaways([
        "Production = access control + isolation + replication + backups + audit + monitoring.",
        "**Filter by tenant on every query** — the most common multi-tenant data-leak bug is forgetting it once.",
        "Test your restore — a backup you've never restored is a hope, not a backup.",
    ])


# ---------------------------------------------------------------------------
# 9. Vectorless retrieval
# ---------------------------------------------------------------------------

VECTORLESS_TRACES = {
    "What is the margin if leverage drops below 3.0x?": [
        ("📖 LLM reads the table of contents", "Sees: 1 Definitions · 7 Interest and Margin · 7.3 Margin step-down table · 12 Events of Default"),
        ("🤔 LLM reasons", "'Margin' and 'leverage' → section 7; a step-down *table* is exactly 7.3."),
        ("📂 Opens section 7.3 (page 23) in full", "Reads the whole table — no chunk boundaries cut through it."),
        ("✍️ Answers with a citation", "'Below 3.0x the margin steps down to 2.25% (section 7.3, p. 23).'"),
    ],
    "What counts as an Event of Default?": [
        ("📖 LLM reads the table of contents", "Same contents page."),
        ("🤔 LLM reasons", "The title matches directly → section 12; 'Definitions' may also define terms used there."),
        ("📂 Opens sections 12 and 1", "Reads pages 40–48 and the relevant definitions."),
        ("✍️ Answers with a citation", "Lists the events from section 12, citing clause numbers."),
    ],
}


def show_vectorless() -> None:
    st.markdown("### 🌳 Vectorless retrieval")
    plain_english(
        "Not every search needs vectors. For **long, well-structured documents** (contracts, regulations, manuals, "
        "annual reports) an LLM can read the **table of contents**, decide which sections are relevant, and then read "
        "those sections in full — the way a human expert uses a contents page.",
        analogy="Finding a rule in a 300-page handbook: you don't compare every paragraph with your question — you look "
                "at the contents, turn to the right chapter and read it.",
    )

    _section("⚙️ How it works")
    st.markdown("""
1. **Build a tree** of the document: sections, sub-sections, page ranges, optionally a one-line summary each.
2. **Show the tree** (not the full text) to an LLM along with the question.
3. The LLM **chooses** the sections to open and explains why.
4. **Read those sections in full** and answer, citing section and page.

The other vectorless family is plain **BM25 keyword search** — no embedding model at all, fully explainable.
""")

    _section("🧪 Step-by-step trace")
    st.caption("A loan agreement example. The steps are illustrative — the RAG app's 🌳 page runs this for real "
               "on your own PDF.")
    q = st.selectbox("Pick a question", list(VECTORLESS_TRACES), key="wn_vl_q")
    for i, (step, detail) in enumerate(VECTORLESS_TRACES[q], 1):
        st.markdown(f"**{i}. {step}** — {detail}")

    _section("⚖️ Vector search vs tree navigation")
    st.markdown("""
| | Vector (chunk) search | Tree navigation |
|---|---|---|
| Finds | Chunks that *sound* similar | Sections that are *logically* relevant |
| Weak spot | 20 near-identical clauses can outrank the right one; tables split across chunks | Needs a clear structure; an extra LLM call per question |
| Explainable? | "It was 0.71 similar" | "I opened 7.3 because it's the margin table" |
| Infrastructure | Embedding model + vector DB | Just an LLM (and the document tree) |
| Best for | Many short, varied documents | A few long, structured documents |
""")

    _section("💻 Code — the core idea")
    st.code(VECTORLESS_CODE, language="python")
    st.caption("The full version with PDF parsing, summaries and tests is `rag_understanding/vectorless_rag.py`.")

    _use_skip(
        ["Long documents with a clear structure (legal, financial, regulatory, technical manuals)",
         "You must explain *why* a passage was chosen"],
        ["Thousands of small unrelated documents (support tickets, chats)",
         "Very low latency or cost budgets — every question costs an extra LLM call"],
    )
    key_takeaways([
        "Vectorless = let an LLM navigate the document's structure instead of comparing chunk vectors.",
        "Shines on long structured documents; weaker on large piles of small ones.",
        "Often combined: vector search across documents, tree navigation inside the chosen one.",
    ])


# ---------------------------------------------------------------------------
# Summary + router
# ---------------------------------------------------------------------------

TOPICS = {
    "🔀 Hybrid search by default": (show_hybrid, "Meaning search + keyword search, merged with RRF."),
    "🗜️ Quantization everywhere": (show_quantization, "Fewer bits per number → 4–32× less memory."),
    "🪆 Matryoshka dimensions": (show_matryoshka, "Shorter vectors from models trained for it."),
    "🖼️ Multimodal embeddings": (show_multimodal, "Search images, charts and PDF pages with text questions."),
    "🔬 Late interaction / multi-vector": (show_late_interaction, "One vector per word for precise re-ranking."),
    "👍 Relevance feedback": (show_relevance_feedback, "Steer results with 👍 / 👎 examples."),
    "🏁 Leaderboards move fast": (show_leaderboards, "Pick models by testing on your own questions."),
    "🏢 Enterprise operations": (show_enterprise, "Access control, replication, backups, audit."),
    "🌳 Vectorless retrieval": (show_vectorless, "Let an LLM navigate the table of contents."),
}
SUMMARY = "📋 Summary of all nine"


def show_whats_new_2026() -> None:
    st.markdown("### 📡 What's new (2026)")
    plain_english(
        "The basics haven't changed — embed, index, search. What changed is that search became **hybrid** "
        "(keywords + meaning), **cheaper** (quantization, shorter vectors), able to see **images and pages**, "
        "and ready for **big-company production** use. Each topic below has its own page with examples, a demo and code.",
    )
    topic = st.selectbox("Pick a 2026 topic:", [SUMMARY, *TOPICS], key="wn_topic")
    st.caption("Version numbers and dates are specific releases — check the vendor's release notes before relying on "
               "a particular feature.")
    st.markdown("---")

    if topic != SUMMARY:
        TOPICS[topic][0]()
        return

    st.markdown("""
| Topic | One line | Main benefit |
|---|---|---|
""" + "\n".join(f"| {name} | {line} | {benefit} |" for (name, (_, line)), benefit in zip(TOPICS.items(), [
        "Finds exact codes *and* paraphrases", "Big RAM savings", "Smaller indexes", "Charts & scans searchable",
        "Higher precision", "Better results without rewriting the question", "Right model for *your* data",
        "Safe to run in production", "Explainable search in long documents",
    ])))
    st.markdown("#### 🧭 If you only remember three")
    st.markdown("""
1. **Turn on hybrid search** — it fixes the most common *'why didn't it find X?'* complaints.
2. **Turn on int8 quantization** once your collection gets big — big savings, small loss.
3. **Test models on your own data** — leaderboards move every few months.
""")
    st.info("👉 Pick a topic from the menu above to open its full page.")
    key_takeaways([
        "2026's themes: **hybrid**, **cheaper memory**, **multimodal**, and **enterprise-ready**.",
        "None of these replace the basics on the earlier pages — they're settings and options on top of them.",
        "Measure before and after any change with a small set of real questions (recall@k).",
    ])
