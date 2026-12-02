"""
evolution_indexes.py — 🏗️ one full page per index era
=====================================================
Layout of every page: 🗣️ plain English → ⚙️ how it works → 🌍 worked example → 🧪 live demo
→ 💻 code → ⚠️ weak spot (→ next step) → 📝 key takeaways.

Demos run real numpy computations on generated vectors (timings, recall, graph walks) unless labelled illustrative.
Runnable code samples are executed by tests/test_evolution_snippets.py.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from teaching_helpers import key_takeaways, plain_english, simulated_note


def _section(title: str) -> None:
    st.markdown(f"#### {title}")


def _weak_spot(text: str, next_step: str | None) -> None:
    msg = f"**⚠️ Weak spot:** {text}"
    if next_step:
        msg += f"\n\n**➡️ What came next:** {next_step}"
    st.warning(msg)


def make_data(n: int, dims: int, seed: int = 0, n_queries: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Clustered, normalised vectors (like real embeddings, which clump by topic) + nearby queries."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(max(4, n // 100), dims))
    X = centers[rng.integers(0, len(centers), n)] + 0.6 * rng.normal(size=(n, dims))
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    Q = X[rng.choice(n, n_queries, replace=False)] + 0.2 * rng.normal(size=(n_queries, dims)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return X, Q


def exact_topk(X: np.ndarray, q: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-(X @ q))[:k]


def recall(found: list[np.ndarray], truth: list[np.ndarray]) -> float:
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


# ---------------------------------------------------------------------------
# Code samples
# ---------------------------------------------------------------------------

BRUTE_CODE = '''\
import numpy as np

def brute_force_search(vectors, query, k=5):
    """vectors: (N, d) normalised; query: (d,) normalised → indices of the k most similar."""
    scores = vectors @ query                    # N dot products = N cosine similarities
    return np.argsort(-scores)[:k]              # sort, keep the best k

rng = np.random.default_rng(0)
vectors = rng.normal(size=(10_000, 384)); vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
query = vectors[42]
print(brute_force_search(vectors, query))       # 42 comes first — it's identical to the query

# In Qdrant you can force exact search (handy as the "answer key" when measuring recall):
from qdrant_client import QdrantClient, models
client = QdrantClient(":memory:")
client.create_collection("docs", vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
client.upsert("docs", points=[models.PointStruct(id=i, vector=vectors[i].tolist()) for i in range(100)])
hits = client.query_points("docs", query=query.tolist(), limit=5,
                           search_params=models.SearchParams(exact=True)).points
'''

LSH_CODE = '''\
import numpy as np

def build_lsh(vectors, n_planes=8, seed=0):
    rng = np.random.default_rng(seed)
    planes = rng.normal(size=(n_planes, vectors.shape[1]))     # random cutting planes
    codes = (vectors @ planes.T > 0)                            # which side of each plane? → bits
    buckets = {}
    for i, bits in enumerate(codes):
        buckets.setdefault(bits.tobytes(), []).append(i)        # same bits = same bucket
    return planes, buckets

def lsh_search(vectors, planes, buckets, query, k=5):
    key = (planes @ query > 0).tobytes()
    candidates = np.array(buckets.get(key, []), dtype=int)       # only look inside ONE bucket
    if len(candidates) == 0:
        return candidates
    return candidates[np.argsort(-(vectors[candidates] @ query))[:k]]

rng = np.random.default_rng(1)
vectors = rng.normal(size=(5_000, 64)); vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
planes, buckets = build_lsh(vectors, n_planes=8)
print(len(buckets), "buckets;", lsh_search(vectors, planes, buckets, vectors[7]))
'''

IVF_CODE = '''\
import numpy as np

def kmeans(X, k, iters=10, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        assign = np.argmax(X @ C.T, axis=1)                       # nearest centroid (cosine)
        C = np.stack([X[assign == j].mean(0) if np.any(assign == j) else C[j] for j in range(k)])
        C /= np.linalg.norm(C, axis=1, keepdims=True)
    return C, np.argmax(X @ C.T, axis=1)

def ivf_search(X, C, assign, q, k=10, nprobe=3):
    nearest_lists = np.argsort(-(C @ q))[:nprobe]                 # 1) pick the closest clusters
    cand = np.where(np.isin(assign, nearest_lists))[0]            # 2) only their members
    return cand[np.argsort(-(X[cand] @ q))[:k]]                   # 3) exact search inside them

rng = np.random.default_rng(0)
X = rng.normal(size=(5_000, 64)); X /= np.linalg.norm(X, axis=1, keepdims=True)
C, assign = kmeans(X, k=70)                                        # ~√N clusters
print(ivf_search(X, C, assign, X[3]))

# The production version is FAISS (pip install faiss-cpu — not installed here):
#   index = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist=4096, m=64, nbits=8)
#   index.train(X); index.add(X); index.nprobe = 16; D, I = index.search(Q, 10)
'''

HNSW_CODE = '''\
from qdrant_client import QdrantClient, models

client = QdrantClient(":memory:")

client.create_collection(
    "docs",
    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
    hnsw_config=models.HnswConfigDiff(
        m=16,               # links per node: more = better recall, more RAM
        ef_construct=100,   # effort while BUILDING: more = better graph, slower indexing
    ),
)

# ef at SEARCH time: how many candidates to keep while walking the graph
hits = client.query_points(
    "docs", query=[0.1] * 384, limit=10,
    search_params=models.SearchParams(hnsw_ef=128),
).points
# (Local :memory: mode always searches exactly; these settings take effect on a Qdrant server.)
'''

DISK_CODE = '''\
from qdrant_client import QdrantClient, models

client = QdrantClient(":memory:")

# A memory-saving layout: originals + graph on SSD, a small quantized copy in RAM
client.create_collection(
    "big_docs",
    vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE,
                                       on_disk=True),                  # float32 originals on disk
    hnsw_config=models.HnswConfigDiff(m=16, on_disk=True),             # graph on disk too
    quantization_config=models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)  # int8 copy in RAM
    ),
)

hits = client.query_points(
    "big_docs", query=[0.01] * 1024, limit=10,
    search_params=models.SearchParams(
        quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0)   # re-check with originals
    ),
).points
'''

GPU_CODE = '''\
# Qdrant's GPU image builds HNSW indexes on an NVIDIA GPU (feature added in Qdrant 1.13).
# Check the Qdrant docs for the exact image tag and settings for your version.
docker run --rm --gpus=all -p 6333:6333 \\
    -e QDRANT__GPU__INDEXING=1 \\
    qdrant/qdrant:gpu-nvidia-latest

# Your Python code does not change — the server decides to build the graph on the GPU.
'''


# ---------------------------------------------------------------------------
# 1. Brute force
# ---------------------------------------------------------------------------

def show_brute_force() -> None:
    st.markdown("### 1️⃣ Brute force (flat) — always available")
    plain_english(
        "Compare the question with **every** stored vector, then keep the closest ones. Nothing clever — which "
        "means it is **always 100% correct**. It's the right choice for small collections and the **answer key** "
        "you use to check every faster index.",
        analogy="Reading every book on every shelf to find the best match. Perfect — and fine for a bookcase, "
                "hopeless for a national library.",
    )

    _section("⚙️ How it works")
    st.markdown("""
1. Store all vectors in one big table (N rows × d numbers).
2. For a query, compute **N similarity scores** (one dot product per stored vector — *d* multiplications each).
3. Sort, return the top *k*.

**Work per query = N × d multiplications.** 1M vectors × 384 numbers = 384 million multiplications per question.
""")

    _section("🌍 Worked example")
    st.markdown("""
| Collection | Work per query | Typical time on one CPU core* |
|---|---|---|
| 10,000 × 384 | 3.8 M multiplications | ~1 ms |
| 1,000,000 × 384 | 384 M | ~100 ms |
| 100,000,000 × 384 | 38 billion | ~10 s |

\\*Rough orders of magnitude — measure yours below.
""")

    _section("🧪 Live demo — time it on this computer")
    n = st.select_slider("Stored vectors", [10_000, 50_000, 100_000, 200_000], value=50_000, key="idx1_n",
                         format_func=lambda v: f"{v:,}")
    if st.button("Measure brute-force search", key="idx1_run"):
        X, Q = make_data(int(n), 384, n_queries=20)
        t0 = time.perf_counter()
        for q in Q:
            exact_topk(X, q, 10)
        ms = (time.perf_counter() - t0) / len(Q) * 1000
        st.metric("Average time per query (real measurement)", f"{ms:.1f} ms")
        st.caption(f"Linear growth → at 100M vectors this machine would need ≈ {ms * 1e8 / n / 1000:,.1f} s per "
                   "query (estimated by scaling the measured time).")

    _section("💻 Code")
    st.code(BRUTE_CODE, language="python")

    _weak_spot("Time grows in step with the collection: 10× more vectors = 10× slower, for every single query.",
               "Index structures that skip most vectors — first LSH (hash into buckets).")
    key_takeaways([
        "Brute force = compare with everything → 100% recall, O(N) time.",
        "Perfectly fine below ~100k vectors.",
        "Always keep it as the **answer key** to measure an index's recall.",
    ])


# ---------------------------------------------------------------------------
# 2. LSH
# ---------------------------------------------------------------------------

def show_lsh() -> None:
    st.markdown("### 2️⃣ LSH — Locality-Sensitive Hashing (1998)")
    plain_english(
        "Slice the space with **random cuts** (planes). Each vector gets a code: which side of each cut it's on. "
        "Vectors with the **same code share a bucket**, and similar vectors *usually* end up in the same bucket. "
        "At search time you only look inside the query's bucket.",
        analogy="Sorting post by postcode: neighbours usually share a postcode, so the postman only checks one pile "
                "— but a house right on a boundary ends up in a different pile from its neighbour.",
    )

    _section("⚙️ How it works")
    st.markdown("""
1. Pick **b random planes** through the middle of the data.
2. For every vector, record **1** if it's on the positive side of a plane, else **0** → a b-bit code (e.g. `0110`).
3. **Bucket** = all vectors with the same code. b planes → up to 2ᵇ buckets.
4. **Search:** compute the query's code, scan only that bucket.
5. More planes → smaller buckets → faster, but more true neighbours fall into **other** buckets. Fix: build
   several tables and merge (costs memory).
""")

    _section("🧪 Live demo 1 — see the buckets (2-D)")
    planes_n = st.slider("Number of random cuts", 1, 6, 3, key="idx2_planes")
    seed = st.number_input("Random seed (different cuts)", 0, 100, 0, key="idx2_seed")
    rng = np.random.default_rng(int(seed))
    pts = rng.normal(size=(300, 2))
    planes = rng.normal(size=(planes_n, 2))
    codes = (pts @ planes.T > 0).astype(int)
    labels = ["".join(map(str, c)) for c in codes]
    fig = go.Figure()
    for lab in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == lab]
        fig.add_trace(go.Scatter(x=pts[idx, 0], y=pts[idx, 1], mode="markers", name=f"bucket {lab}",
                                 marker=dict(size=7)))
    for p in planes:  # draw each cut (the line perpendicular to the plane's normal)
        d = np.array([-p[1], p[0]]) / np.linalg.norm(p) * 4
        fig.add_trace(go.Scatter(x=[-d[0], d[0]], y=[-d[1], d[1]], mode="lines", showlegend=False,
                                 line=dict(color="black", dash="dash")))
    fig.update_layout(height=430, xaxis=dict(range=[-3.5, 3.5]), yaxis=dict(range=[-3.5, 3.5], scaleanchor="x"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{planes_n} cuts → {len(set(labels))} buckets. Points just across a dashed line from each other "
               "are close but in different buckets — that's how LSH misses neighbours.")

    _section("🧪 Live demo 2 — measured speed vs recall (64-D)")
    if st.button("Measure LSH on 5,000 vectors", key="idx2_run"):
        X, Q = make_data(5000, 64)
        truth = [exact_topk(X, q, 10) for q in Q]
        rows = []
        for b in [2, 4, 6, 8, 10]:
            P = np.random.default_rng(0).normal(size=(b, 64))
            keys = [k.tobytes() for k in (X @ P.T > 0)]
            buckets: dict = {}
            for i, k in enumerate(keys):
                buckets.setdefault(k, []).append(i)
            found, scanned = [], []
            for q in Q:
                cand = np.array(buckets.get((P @ q > 0).tobytes(), []), dtype=int)
                scanned.append(len(cand))
                found.append(cand[np.argsort(-(X[cand] @ q))[:10]] if len(cand) else np.array([], dtype=int))
            rows.append({"cuts (bits)": b, "buckets": len(buckets), "vectors scanned per query": int(np.mean(scanned)),
                         "recall@10": round(recall(found, truth), 2)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.info("More cuts → far less work, but recall falls fast. That trade-off is why LSH lost to graph indexes.")

    _section("💻 Code")
    st.code(LSH_CODE, language="python")

    _weak_spot("In hundreds of dimensions, near neighbours often land in different buckets, so recall is low unless "
               "you keep many tables (lots of memory).",
               "Clustering (IVF) and compression (Product Quantization).")
    key_takeaways([
        "LSH = random cuts → bit codes → buckets; search one bucket.",
        "Simple and fast, but neighbours across a cut are missed.",
        "Mostly historic for embeddings; the bucket idea lives on in other systems.",
    ])


# ---------------------------------------------------------------------------
# 3. IVF and PQ
# ---------------------------------------------------------------------------

def _kmeans(X: np.ndarray, k: int, iters: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(X @ C.T, axis=1) if X.shape[1] > 2 else np.argmin(
            ((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        C = np.stack([X[assign == j].mean(0) if np.any(assign == j) else C[j] for j in range(k)])
        if X.shape[1] > 2:
            C /= np.linalg.norm(C, axis=1, keepdims=True)
    return C, assign


def show_ivf_pq() -> None:
    st.markdown("### 3️⃣ IVF and Product Quantization (2011)")
    plain_english(
        "Two ideas that made **billion-scale** search possible on one machine. **IVF** (inverted file) groups vectors "
        "into clusters and only searches the few clusters closest to the question. **PQ** (product quantization) "
        "compresses each vector into a tiny code — e.g. 1,536 bytes down to 64 — so billions fit in RAM.",
        analogy="IVF = a library organised into sections; you walk to the 3 most likely sections instead of every "
                "shelf. PQ = storing a short summary card of each book instead of the whole book.",
    )

    _section("⚙️ How IVF works")
    st.markdown("""
1. **Train:** run k-means to find `nlist` cluster centres (often ≈ √N).
2. **Assign:** every vector goes into the list of its nearest centre.
3. **Search:** find the `nprobe` centres nearest the query, scan only those lists exactly.
4. `nprobe` is the dial: higher = more lists checked = better recall, slower.
""")
    _section("⚙️ How PQ works")
    st.markdown("""
1. **Split** each vector into *m* chunks (e.g. 384 numbers → 48 chunks of 8).
2. For each chunk position, learn **256 typical chunk shapes** (a *codebook*) with k-means.
3. **Store** each chunk as the number (0–255) of its closest shape → **1 byte per chunk**.
4. **Search** by looking up pre-computed distances in small tables — very fast, slightly approximate.

**Worked example:** 384 float32 numbers = 1,536 bytes → 48 chunks × 1 byte = **48 bytes (32× smaller)**.
1 billion vectors: 1.5 TB → 48 GB.
""")

    _section("🧪 Live demo 1 — clusters and nprobe (2-D)")
    nprobe = st.slider("nprobe — how many nearest clusters to search", 1, 8, 2, key="idx3_nprobe")
    rng = np.random.default_rng(3)
    centers = rng.uniform(-4, 4, size=(8, 2))
    pts = centers[rng.integers(0, 8, 400)] + rng.normal(scale=0.8, size=(400, 2))
    C, assign = _kmeans(pts, 8, seed=1)
    q = np.array([0.5, 0.5])
    probe = np.argsort(((C - q) ** 2).sum(1))[:nprobe]
    searched = np.isin(assign, probe)
    true10 = np.argsort(((pts - q) ** 2).sum(1))[:10]
    found = sum(searched[true10])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pts[~searched, 0], y=pts[~searched, 1], mode="markers", name="skipped",
                             marker=dict(size=6, color="lightgray")))
    fig.add_trace(go.Scatter(x=pts[searched, 0], y=pts[searched, 1], mode="markers", name="searched",
                             marker=dict(size=6, color="steelblue")))
    fig.add_trace(go.Scatter(x=C[:, 0], y=C[:, 1], mode="markers", name="cluster centres",
                             marker=dict(size=14, symbol="x", color="black")))
    fig.add_trace(go.Scatter(x=[q[0]], y=[q[1]], mode="markers", name="query",
                             marker=dict(size=18, symbol="star", color="orange")))
    fig.update_layout(height=430, yaxis=dict(scaleanchor="x"))
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.metric("Vectors scanned", f"{int(searched.sum())} / {len(pts)}")
    c2.metric("True top-10 found (recall@10)", f"{found}/10")

    _section("🧪 Live demo 2 — measured recall vs nprobe (64-D)")
    if st.button("Measure IVF on 5,000 vectors", key="idx3_run"):
        X, Q = make_data(5000, 64)
        truth = [exact_topk(X, qq, 10) for qq in Q]
        Cn, asg = _kmeans(X, 70)
        rows = []
        for npb in [1, 2, 4, 8, 16]:
            found_l, scanned = [], []
            for qq in Q:
                lists = np.argsort(-(Cn @ qq))[:npb]
                cand = np.where(np.isin(asg, lists))[0]
                scanned.append(len(cand))
                found_l.append(cand[np.argsort(-(X[cand] @ qq))[:10]])
            rows.append({"nprobe": npb, "vectors scanned per query": int(np.mean(scanned)),
                         "% of collection": f"{np.mean(scanned) / len(X):.0%}",
                         "recall@10": round(recall(found_l, truth), 2)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.info("A few clusters already give high recall while scanning a small share of the data.")

    _section("💻 Code")
    st.code(IVF_CODE, language="python")

    _weak_spot("Vectors near a cluster border get missed unless nprobe is high, and PQ's compression loses detail "
               "(re-ranking with originals helps). Clusters must be re-trained when the data changes a lot.",
               "HNSW — a graph you can walk, with high recall and no training step.")
    key_takeaways([
        "IVF: cluster first, search only the nearest clusters (`nprobe` = speed/recall dial).",
        "PQ: compress vectors ~32× by storing chunk codes.",
        "IVF-PQ (FAISS) is still the go-to for billions of vectors.",
    ])


# ---------------------------------------------------------------------------
# 4. HNSW
# ---------------------------------------------------------------------------

def _greedy_walk(pts: np.ndarray, nbrs: np.ndarray, start: int, q: np.ndarray) -> list[int]:
    path, cur = [start], start
    while True:
        best = min(nbrs[cur], key=lambda j: np.sum((pts[j] - q) ** 2))
        if np.sum((pts[best] - q) ** 2) >= np.sum((pts[cur] - q) ** 2):
            return path
        cur = best
        path.append(cur)


def show_hnsw() -> None:
    st.markdown("### 4️⃣ HNSW — Hierarchical Navigable Small World graphs (2016)")
    plain_english(
        "Connect every vector to its **nearest neighbours**, forming a graph. To search, start somewhere and keep "
        "**hopping to whichever neighbour is closer to the question** until you can't get closer. Extra sparse "
        "**upper layers** with long-distance links let you cross the space in a few big jumps first.",
        analogy="Driving to an address: motorway (top layer) → main road → side street → front door. "
                "At each junction you take the road that gets you closer.",
    )

    _section("⚙️ How it works")
    st.markdown("""
1. **Insert** vectors one at a time; each is linked to its `m` closest existing vectors (e.g. m = 16).
2. Each vector is also randomly promoted to **higher layers** with decreasing probability — so the top layer has
   only a handful of nodes with long links.
3. **Search** starts at the top layer's entry point, greedily moves closer, then **drops a layer** and repeats.
4. On the bottom layer it keeps a candidate list of size `ef` (e.g. 100) to avoid getting stuck → returns the top *k*.

| Setting | Meaning | Higher value → |
|---|---|---|
| `m` | links per node | better recall, more RAM |
| `ef_construct` | effort while building | better graph, slower indexing |
| `ef` (search) | candidates kept while searching | better recall, slower queries |
""")

    _section("🧪 Live demo — a greedy walk on a real neighbour graph (bottom layer, 2-D)")
    c1, c2, c3 = st.columns(3)
    m = c1.slider("Links per node (m)", 2, 8, 7, key="idx4_m")
    qx = c2.slider("Query x", 0.0, 10.0, 8.5, key="idx4_qx")
    qy = c3.slider("Query y", 0.0, 10.0, 8.0, key="idx4_qy")
    rng = np.random.default_rng(7)
    pts = rng.uniform(0, 10, size=(150, 2))
    d2 = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nbrs = np.argsort(d2, axis=1)[:, :m]
    q = np.array([qx, qy])
    start = int(np.argmin(((pts - np.array([1.0, 1.0])) ** 2).sum(1)))  # fixed entry point bottom-left
    path = _greedy_walk(pts, nbrs, start, q)
    true_nn = int(np.argmin(((pts - q) ** 2).sum(1)))

    fig = go.Figure()
    ex, ey = [], []
    for i in range(len(pts)):
        for j in nbrs[i]:
            ex += [pts[i, 0], pts[j, 0], None]
            ey += [pts[i, 1], pts[j, 1], None]
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="lightgray", width=1), name="graph links"))
    fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="markers", marker=dict(size=5, color="gray"),
                             name="vectors"))
    fig.add_trace(go.Scatter(x=pts[path, 0], y=pts[path, 1], mode="lines+markers", name="search path",
                             line=dict(color="orange", width=3), marker=dict(size=9)))
    fig.add_trace(go.Scatter(x=[q[0]], y=[q[1]], mode="markers", name="query",
                             marker=dict(size=18, symbol="star", color="red")))
    fig.update_layout(height=480, xaxis=dict(range=[-0.3, 10.3]), yaxis=dict(range=[-0.3, 10.3], scaleanchor="x"))
    st.plotly_chart(fig, use_container_width=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Hops", len(path) - 1)
    c2.metric("Vectors looked at", f"{len(path) * m} of {len(pts)}")
    c3.metric("Found the true nearest?", "✅ yes" if path[-1] == true_nn else "❌ stuck nearby")
    st.info("👉 Now lower **m** to 3–5: the walk reaches a point where no neighbour is closer to the query and "
            "**stops in a dead end** (a *local minimum*) before the true nearest vector. Real HNSW avoids this with "
            "more links (m ≈ 16), a candidate list (`ef`) instead of a single current node, and upper layers for long jumps.")

    _section("💻 Code — tuning HNSW in Qdrant")
    st.code(HNSW_CODE, language="python")

    _weak_spot("RAM. You store every vector **plus** m–2m links per vector, all in memory for speed. At hundreds "
               "of millions of vectors that becomes the biggest bill.",
               "Put the graph on SSD (DiskANN) and shrink the vectors (quantization + rescoring).")
    key_takeaways([
        "HNSW = layered neighbour graph; search by greedy hops from coarse to fine.",
        "Tune `m`, `ef_construct` and `ef` to trade recall, speed and memory.",
        "The default index in Qdrant, pgvector, Weaviate, Milvus and more.",
    ])


# ---------------------------------------------------------------------------
# 5. DiskANN + quantization
# ---------------------------------------------------------------------------

def show_disk_quant() -> None:
    st.markdown("### 5️⃣ DiskANN (2019) and quantization + rescoring (2023–24)")
    plain_english(
        "Two ways to beat the RAM problem. **DiskANN** keeps a graph index on a fast **SSD** instead of RAM, carefully "
        "laid out so each hop needs only a few disk reads. **Quantization** keeps a **small, compressed copy** of each "
        "vector in RAM (int8 = 4× smaller, binary = 32× smaller), searches that, then **rescores** the shortlist with "
        "the full-precision originals from disk.",
        analogy="Keep thumbnails of all your photos on your phone (RAM) and the full-resolution originals in cloud "
                "storage (SSD). Scroll thumbnails, open originals only for the few you pick.",
    )

    _section("⚙️ How it works")
    st.markdown("""
**DiskANN / Vamana**
1. Build one flat graph designed for few hops (*Vamana*), store it **on SSD** with each node's vector next to its links.
2. Keep a tiny PQ-compressed copy of all vectors in RAM to decide which node to read next.
3. Each hop = one SSD read; ~a few dozen reads per query → still milliseconds.

**Quantization + rescoring** (Qdrant, Weaviate, Milvus, pgvector halfvec/bit…)
1. RAM holds the quantized vectors (+ the HNSW graph).
2. Search returns, say, 2× the needed candidates (*oversampling*).
3. Those candidates' originals are read from disk and re-scored exactly → final top *k*.
""")

    _section("🌍 Worked example — the bill")
    c1, c2, c3 = st.columns(3)
    n = c1.number_input("Vectors (millions)", 1, 10_000, 100, key="idx5_n")
    dims = c2.selectbox("Dimensions", [384, 768, 1024, 1536, 3072], index=3, key="idx5_d")
    ram_price = c3.number_input("RAM $/GB/month", 0.5, 20.0, 3.0, key="idx5_ram",
                                help="Illustrative cloud price — use your provider's real figure.")
    ssd_price = 0.1
    vec_gb = n * 1e6 * dims * 4 / 1e9
    graph_gb = n * 1e6 * 16 * 2 * 4 / 1e9
    layouts = [
        ("Everything in RAM (float32 + graph)", vec_gb + graph_gb, 0),
        ("int8 copy + graph in RAM, originals on SSD", vec_gb / 4 + graph_gb, vec_gb),
        ("binary copy + graph in RAM, originals on SSD", vec_gb / 32 + graph_gb, vec_gb),
        ("DiskANN-style: PQ copy in RAM, graph + vectors on SSD", vec_gb / 32, vec_gb + graph_gb),
    ]
    df = pd.DataFrame([{"layout": name, "RAM (GB)": round(r, 1), "SSD (GB)": round(s, 1),
                        "≈ $/month": round(r * ram_price + s * ssd_price)} for name, r, s in layouts])
    st.dataframe(df, use_container_width=True, hide_index=True)
    simulated_note("The prices")
    st.caption("Sizes are real arithmetic (float32 = 4 bytes/number, HNSW m=16 with 4-byte links). For measured "
               "recall of int8/binary with and without rescoring, see 📡 What's new → 🗜️ Quantization.")

    _section("💻 Code — a memory-saving Qdrant collection")
    st.code(DISK_CODE, language="python")

    _weak_spot("More knobs (oversampling, on-disk settings) and SSD speed now matters. Building and rebuilding big "
               "indexes is slow on CPUs.",
               "GPU-accelerated index building and better low-bit formats.")
    key_takeaways([
        "Move what you can to SSD; keep only a compressed copy (and maybe the graph) in RAM.",
        "Always **rescore** quantized results with the originals.",
        "This combination is how large collections stay affordable today.",
    ])


# ---------------------------------------------------------------------------
# 6. GPU builds
# ---------------------------------------------------------------------------

def show_gpu() -> None:
    st.markdown("### 6️⃣ GPU index builds and new low-bit formats (2025–2026)")
    plain_english(
        "Searching is already fast — **building** the index is the slow part. Every time you change embedding "
        "model, chunking or settings you rebuild it. GPUs do thousands of distance calculations in parallel, so "
        "graph building that takes hours on CPUs can take minutes. In parallel, newer quantization formats "
        "lose less accuracy at low bit counts.",
        analogy="Re-shelving an entire library after a delivery: one librarian takes all week; a team of hundreds "
                "finishes before lunch.",
    )

    _section("⚙️ What changed")
    st.markdown("""
- **GPU-built HNSW** — Qdrant 1.13 (2025) can build HNSW graphs on NVIDIA/AMD GPUs; Milvus uses NVIDIA CAGRA
  (a GPU-native graph index). Searching can stay on CPUs.
- **Better low-bit types** — e.g. Qdrant's 2026 **TurboQuant** types and 1.5/2-bit binary variants: smaller than int8,
  more accurate than plain 1-bit.
- **Why it matters:** cheaper experiments. Trying a new embedding model on 50M chunks becomes an afternoon job.
""")

    _section("🧪 Rebuild-time planner")
    st.caption("Enter throughputs you have measured (defaults are illustrative). Real arithmetic.")
    c1, c2, c3 = st.columns(3)
    n = c1.number_input("Vectors to index (millions)", 1, 10_000, 50, key="idx6_n")
    cpu = c2.number_input("CPU build speed (vectors/s)", 100, 1_000_000, 5_000, key="idx6_cpu")
    gpu = c3.number_input("GPU build speed (vectors/s)", 100, 10_000_000, 50_000, key="idx6_gpu")
    cpu_h, gpu_h = n * 1e6 / cpu / 3600, n * 1e6 / gpu / 3600
    c1, c2, c3 = st.columns(3)
    c1.metric("CPU rebuild", f"{cpu_h:,.1f} h")
    c2.metric("GPU rebuild", f"{gpu_h:,.1f} h")
    c3.metric("Speed-up", f"{cpu_h / gpu_h:,.0f}×")
    simulated_note("The default build speeds")

    _section("💻 Code — running Qdrant with GPU indexing")
    st.code(GPU_CODE, language="bash")

    _weak_spot("GPUs cost money and add operational complexity; version-specific features change quickly.", None)
    key_takeaways([
        "GPUs mainly speed up **building** indexes, not everyday searching.",
        "Worth it when you re-index large collections often.",
        "Check your database's release notes — these features are new and evolving.",
    ])


PAGES = {
    "1️⃣ Brute force (flat)": show_brute_force,
    "2️⃣ LSH — hashing into buckets": show_lsh,
    "3️⃣ IVF & Product Quantization": show_ivf_pq,
    "4️⃣ HNSW — graphs": show_hnsw,
    "5️⃣ DiskANN & quantization + rescoring": show_disk_quant,
    "6️⃣ GPU builds & new low-bit formats": show_gpu,
}
