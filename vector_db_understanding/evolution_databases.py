"""
evolution_databases.py — 🗄️ one full page per database era
==========================================================
Layout of every page: 🗣️ plain English → ⚙️ how it works → 🌍 worked example → 🧪 live demo
→ 💻 code → ⚠️ trade-off (→ next era) → 📝 key takeaways.

Demos use numpy and an in-memory Qdrant for real; runnable code samples are executed by
tests/test_evolution_snippets.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from teaching_helpers import key_takeaways, plain_english, simulated_note


def _section(title: str) -> None:
    st.markdown(f"#### {title}")


def _trade_off(text: str, next_era: str | None) -> None:
    msg = f"**⚠️ Trade-off:** {text}"
    if next_era:
        msg += f"\n\n**➡️ Next era:** {next_era}"
    st.warning(msg)


def _encode(texts: list[str]) -> np.ndarray:
    from qdrant_pdf_pipeline import embed_texts  # lazy: loads torch only when a demo button is pressed
    vecs, _, _ = embed_texts(texts)
    return np.asarray(vecs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Code samples
# ---------------------------------------------------------------------------

LIBRARY_CODE = '''\
# pip install faiss-cpu   (not installed in this app's venv)
import faiss
import numpy as np

d = 384
vectors = np.random.rand(10_000, d).astype("float32")
faiss.normalize_L2(vectors)

index = faiss.IndexFlatIP(d)          # exact inner-product search, inside YOUR program's memory
index.add(vectors)                    # rows get ids 0, 1, 2, … — nothing else is stored

query = vectors[:1]
scores, ids = index.search(query, 10)

# Everything else is your job:
#   * mapping id 37 → the actual document text   (keep your own dict / database)
#   * filters like "in stock" or "user_id = 5"     (search, then throw results away)
#   * updates and deletes                          (limited; often rebuild the index)
#   * saving / loading                             (faiss.write_index(index, "my.index"))
#   * serving many users over the network          (build your own API)
'''

QDRANT_CRUD_CODE = '''\
from qdrant_client import QdrantClient, models

client = QdrantClient(":memory:")      # or QdrantClient(url="http://localhost:6333")
client.create_collection("products",
    vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE))

# CREATE — vector + payload (any JSON) per point
client.upsert("products", points=[
    models.PointStruct(id=1, vector=[0.9, 0.1, 0.0, 0.1], payload={"name": "Trail running shoe", "price": 89, "in_stock": True}),
    models.PointStruct(id=2, vector=[0.8, 0.2, 0.1, 0.0], payload={"name": "Road running shoe", "price": 45, "in_stock": True}),
    models.PointStruct(id=3, vector=[0.85, 0.1, 0.1, 0.1], payload={"name": "Kids running shoe", "price": 30, "in_stock": False}),
])

# READ — similarity search WITH a filter, applied during the search (not afterwards)
hits = client.query_points("products", query=[0.9, 0.1, 0.0, 0.0], limit=5,
    query_filter=models.Filter(must=[
        models.FieldCondition(key="in_stock", match=models.MatchValue(value=True)),
        models.FieldCondition(key="price", range=models.Range(lte=50)),
    ]),
).points
print([h.payload["name"] for h in hits])          # ['Road running shoe']

# UPDATE — change payload without touching the vector
client.set_payload("products", payload={"in_stock": True}, points=[3])

# DELETE
client.delete("products", points_selector=models.PointIdsList(points=[1]))
print(client.count("products").count)             # 2
'''

EVERYWHERE_CODE = {
    "PostgreSQL + pgvector (SQL)": ('sql', '''\
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE products (
    id        bigserial PRIMARY KEY,
    name      text,
    price     numeric,
    in_stock  boolean,
    embedding vector(384)                 -- the new column type
);

CREATE INDEX ON products USING hnsw (embedding vector_cosine_ops);

-- 5 most similar in-stock products under £50:  <=> is cosine DISTANCE (smaller = closer)
SELECT name, price, 1 - (embedding <=> $1) AS similarity
FROM products
WHERE in_stock AND price <= 50
ORDER BY embedding <=> $1
LIMIT 5;
'''),
    "Elasticsearch / OpenSearch (JSON)": ('json', '''\
POST /products/_search
{
  "knn": {
    "field": "embedding",
    "query_vector": [0.12, -0.03, ...],
    "k": 5,
    "num_candidates": 50,
    "filter": { "bool": { "must": [
        { "term":  { "in_stock": true } },
        { "range": { "price": { "lte": 50 } } }
    ] } }
  }
}
'''),
    "MongoDB Atlas (aggregation)": ('javascript', '''\
db.products.aggregate([
  { $vectorSearch: {
      index: "embedding_index",
      path: "embedding",
      queryVector: [0.12, -0.03, ...],
      numCandidates: 50,
      limit: 5,
      filter: { in_stock: true, price: { $lte: 50 } }
  } },
  { $project: { name: 1, price: 1, score: { $meta: "vectorSearchScore" } } }
])
'''),
    "Redis (RediSearch)": ('bash', '''\
FT.CREATE products_idx ON HASH PREFIX 1 product: SCHEMA
    name TEXT  price NUMERIC  in_stock TAG
    embedding VECTOR HNSW 6 TYPE FLOAT32 DIM 384 DISTANCE_METRIC COSINE

FT.SEARCH products_idx "(@in_stock:{true} @price:[0 50])=>[KNN 5 @embedding $vec AS score]"
    PARAMS 2 vec <384 float32 bytes> SORTBY score DIALECT 2
'''),
}

MULTISTAGE_CODE = '''\
import numpy as np
from qdrant_client import QdrantClient, models

client = QdrantClient(":memory:")
client.create_collection("docs", vectors_config={
    "small": models.VectorParams(size=64, distance=models.Distance.COSINE),    # cheap, fast
    "full":  models.VectorParams(size=384, distance=models.Distance.COSINE),   # precise
})
rng = np.random.default_rng(0)
full = rng.normal(size=(200, 384))
client.upsert("docs", points=[
    models.PointStruct(id=i, vector={"full": v.tolist(), "small": v[:64].tolist()}) for i, v in enumerate(full)
])

q = full[5]
# Stage 1: fast search on small vectors → 50 candidates. Stage 2: re-rank them with full vectors.
hits = client.query_points(
    "docs",
    prefetch=models.Prefetch(query=q[:64].tolist(), using="small", limit=50),
    query=q.tolist(), using="full", limit=5,
).points
print([h.id for h in hits])     # 5 comes first

# The same "prefetch → final query" pattern powers hybrid search (prefetch dense + sparse → RRF fusion)
# and re-ranking with multi-vector (ColBERT) fields — all server-side, in one request.
'''

EDGE_CODE = '''\
import tempfile
from qdrant_client import QdrantClient, models

# Embedded / local mode: no server, data saved in a folder — good for laptops, desktop apps, tests
path = tempfile.mkdtemp()
client = QdrantClient(path=path)
client.create_collection("notes", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE))
client.upsert("notes", points=[models.PointStruct(id=1, vector=[0.1, 0.9, 0.0], payload={"text": "buy milk"})])
client.close()

client = QdrantClient(path=path)               # reopen later — the data is still there
print(client.count("notes").count)             # 1

# Production: same code, different connection
#   client = QdrantClient(url="https://<cluster>.cloud.qdrant.io", api_key=os.environ["QDRANT_API_KEY"])
# On-device "edge" builds (e.g. Qdrant Edge, 2026) bring the same idea to phones and devices —
# check the vendor docs for their API.
'''


# ---------------------------------------------------------------------------
# 1. Libraries
# ---------------------------------------------------------------------------

def show_libraries() -> None:
    st.markdown("### 1️⃣ Libraries — Annoy, FAISS (2013–2017)")
    plain_english(
        "A **code library** you import into your own program that does one thing very well: find the nearest "
        "vectors fast. Spotify built **Annoy** for music recommendations; Facebook built **FAISS** for searching "
        "billions of images. There's no server, no users, no filters — just a fast search function.",
        analogy="A powerful engine on a workbench. It runs beautifully, but there are no seats, no steering wheel "
                "and no doors — you build the car around it.",
    )

    _section("⚙️ How it works")
    st.markdown("""
1. Load your vectors into a library index **inside your program's memory**.
2. Call `search(query, k)` → you get back **row numbers** and scores.
3. Look the row numbers up in your *own* storage to find the documents.
4. Anything else — filtering, updating, saving, serving over a network — **you build yourself**.
""")

    _section("🌍 Worked example — the filtering trap")
    st.markdown("""
A shop wants *"running shoes similar to this one, **in stock**, under £50"*. A library has no filters, so you:
1. ask for the top 10 similar shoes,
2. throw away the ones out of stock or too expensive (**post-filtering**).

If 8 of those 10 fail the filter, the customer sees **2 results** — even though 50 matching shoes exist further down.
""")

    _section("🧪 Live demo — post-filtering vs filtering during search")
    st.caption("10,000 generated products, of which a chosen share pass the filter. Real numpy search.")
    share = st.slider("% of products that pass the filter (in stock & cheap enough)", 1, 100, 10, key="db1_share")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10_000, 64))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    passes = rng.random(10_000) < share / 100
    qs = X[rng.choice(10_000, 50, replace=False)]
    post, pre = [], []
    for q in qs:
        top10 = np.argsort(-(X @ q))[:10]
        post.append(int(passes[top10].sum()))
        pre.append(int(min(10, passes.sum())))
    c1, c2 = st.columns(2)
    c1.metric("Library: search top 10, then filter", f"{np.mean(post):.1f} results on average")
    c2.metric("Database: filter during search", f"{np.mean(pre):.0f} results")
    st.info("With a strict filter, post-filtering leaves the user with almost nothing. Filtering **inside** the "
            "search is the feature that turned search libraries into databases.")

    _section("💻 Code — what using a library looks like")
    st.code(LIBRARY_CODE, language="python")
    st.caption("Not run here (FAISS isn't installed). This app's 🏗️ Index Types demos are library-style numpy code.")

    _trade_off("No server, no filters during search, awkward updates and deletes, and you must build storage, "
               "persistence and an API around it.",
               "Dedicated vector databases wrapped all of that around the index.")
    key_takeaways([
        "Libraries (FAISS, Annoy) = a fast search function inside your program.",
        "You get row numbers back; everything else is your job.",
        "Post-filtering can leave you with too few results — a real database filters *during* search.",
        "FAISS is still widely used inside other systems and for research.",
    ])


# ---------------------------------------------------------------------------
# 2. Dedicated vector DBs
# ---------------------------------------------------------------------------

PRODUCTS = [
    ("Trail running shoe with grippy sole", 89, True),
    ("Lightweight road running shoe", 45, True),
    ("Kids' running trainers", 30, False),
    ("Waterproof hiking boot", 120, True),
    ("Cushioned marathon running shoe", 140, True),
    ("Budget gym trainers", 25, True),
    ("Leather office shoes", 70, True),
    ("Summer flip-flops", 12, True),
]


def show_dedicated() -> None:
    st.markdown("### 2️⃣ Dedicated vector databases — Milvus, Weaviate, Qdrant, Pinecone (2019–2021)")
    plain_english(
        "A full **database built around vectors**. Besides fast similarity search you can **add, update and delete** "
        "items, store extra data with each vector (the **payload**: price, date, user, text), **filter** on it during "
        "the search, save everything to disk, and talk to it over an **API** from any program.",
        analogy="The engine now comes inside a complete car — seats, steering, doors, a boot for luggage, "
                "and anyone with the key can drive it.",
    )

    _section("⚙️ What a vector database adds")
    st.markdown("""
| Feature | Plain English | Why it matters |
|---|---|---|
| **Points** = id + vector + payload | each item carries its own data | no separate lookup table |
| **Filtered search** | *"similar, but only in stock and under £50"* | filters run *during* the search |
| **CRUD** | add / update / delete single items | live data, no rebuilds |
| **Persistence & snapshots** | saved to disk, backups | survives restarts |
| **API (REST / gRPC)** | any language, many users | a shared service |
| **Collections** | separate "tables" with their own settings | one DB, many apps |
""")

    _section("🧪 Live demo — a real in-memory Qdrant")
    st.caption("Eight shoes are embedded with MiniLM and stored with price and stock payload. Search them with and "
               "without filters.")
    q = st.text_input("Describe what you want", "running shoes", key="db2_q")
    c1, c2 = st.columns(2)
    max_price = c1.slider("Max price (£)", 10, 150, 50, key="db2_price")
    only_stock = c2.checkbox("Only in stock", True, key="db2_stock")
    if st.button("Search the vector database", key="db2_run"):
        try:
            from qdrant_client import QdrantClient, models

            V = _encode([p[0] for p in PRODUCTS] + [q])
            client = QdrantClient(":memory:")
            client.create_collection("products",
                                     vectors_config=models.VectorParams(size=V.shape[1], distance=models.Distance.COSINE))
            client.upsert("products", points=[
                models.PointStruct(id=i, vector=V[i].tolist(), payload={"name": n, "price": p, "in_stock": s})
                for i, (n, p, s) in enumerate(PRODUCTS)])
            must = [models.FieldCondition(key="price", range=models.Range(lte=max_price))]
            if only_stock:
                must.append(models.FieldCondition(key="in_stock", match=models.MatchValue(value=True)))
            no_f = client.query_points("products", query=V[-1].tolist(), limit=4).points
            with_f = client.query_points("products", query=V[-1].tolist(), limit=4,
                                         query_filter=models.Filter(must=must)).points

            def table(pts):
                return pd.DataFrame([{"product": p.payload["name"], "£": p.payload["price"],
                                      "in stock": "✅" if p.payload["in_stock"] else "❌",
                                      "similarity": round(p.score, 3)} for p in pts])

            c1, c2 = st.columns(2)
            c1.markdown("**No filter**")
            c1.dataframe(table(no_f), use_container_width=True, hide_index=True)
            c2.markdown(f"**Filter: ≤ £{max_price}{' and in stock' if only_stock else ''}**")
            c2.dataframe(table(with_f), use_container_width=True, hide_index=True)
            st.info("The filter runs **inside** the search, so you still get up to 4 results that all pass it.")
        except Exception as e:
            st.warning(f"Demo couldn't run here: {e}")

    _section("💻 Code — create, read (with filter), update, delete")
    st.code(QDRANT_CRUD_CODE, language="python")

    _trade_off("One more system to deploy, secure, back up and pay for next to your normal database — and data must "
               "be kept in sync between the two.",
               "Databases you already run added vector search.")
    key_takeaways([
        "A vector DB = vector index + payload + filters + CRUD + persistence + API.",
        "**Filtering during search** is the killer feature over libraries.",
        "Qdrant, Milvus, Weaviate and Pinecone are the best-known dedicated options.",
    ])


# ---------------------------------------------------------------------------
# 3. Vectors everywhere
# ---------------------------------------------------------------------------

def show_everywhere() -> None:
    st.markdown("### 3️⃣ Vectors everywhere — pgvector, Elasticsearch, OpenSearch, MongoDB, Redis (2021–2023)")
    plain_english(
        "Instead of adding a new database, the databases people **already run** added a **vector column type** and a "
        "**vector index**. Your vectors live right next to your normal data, so one query can mix SQL/JSON filters "
        "with similarity search — and there's nothing new to deploy.",
        analogy="Instead of buying a second car for motorway trips, you fit a better engine to the car you already own.",
    )

    _section("⚙️ How it works")
    st.markdown("""
1. **Add a vector field** to an existing table / index / collection (e.g. `embedding vector(384)` in Postgres).
2. **Build a vector index** on it (usually HNSW; sometimes IVF).
3. **Query** with the database's normal language plus a similarity operator — filters, joins and permissions you
   already have keep working.
""")

    _section("🌍 Worked example — the same search in four databases")
    st.markdown("*\"5 products most similar to this one, in stock, under £50\"*")
    tabs = st.tabs(list(EVERYWHERE_CODE))
    for tab, (name, (lang, code)) in zip(tabs, EVERYWHERE_CODE.items()):
        with tab:
            st.code(code, language=lang)
    st.caption("Syntax as documented by each vendor at the time of writing; options and limits differ by version.")

    _section("🧭 Dedicated vector DB or the database you already have?")
    st.markdown("""
| Question | Points to **your existing DB** (pgvector etc.) | Points to a **dedicated vector DB** |
|---|---|---|
| Vectors | up to ~10M | 10M → billions |
| Team | already runs Postgres/Elastic/Mongo | can run another service (or uses a managed one) |
| Queries | vector search + joins with business data | heavy vector workloads, many filters, high QPS |
| Features needed | basics: HNSW, filters | quantization options, hybrid/multi-vector, sharding, fine tuning |
| Data consistency | vectors and rows update in one transaction | can live with syncing two systems |
""")

    _section("🧪 Quick check — which fits you?")
    answers = [
        st.checkbox("We already run PostgreSQL / Elasticsearch / MongoDB / Redis", True, key="db3_a"),
        st.checkbox("We'll have fewer than ~10 million vectors", True, key="db3_b"),
        st.checkbox("Vector results need to be joined with normal business tables", False, key="db3_c"),
        st.checkbox("Search is the core of our product and must scale a lot", False, key="db3_d"),
        st.checkbox("We need advanced options (quantization tuning, multi-vector, server-side hybrid)", False, key="db3_e"),
    ]
    existing = sum(answers[:3])
    dedicated = sum(answers[3:]) * 1.5
    if existing > dedicated:
        st.success("👉 Start with **the database you already run** (e.g. pgvector). Revisit if you outgrow it.")
    elif dedicated > existing:
        st.success("👉 A **dedicated vector database** is likely worth it.")
    else:
        st.info("👉 It's close — prototype on your existing DB, and benchmark a dedicated one with your real data.")
    simulated_note("This quick scoring")

    _trade_off("Usually fewer vector-specific features and tuning options, and heavy vector workloads can slow down "
               "the database your main app depends on.",
               "Hybrid-native search: dense + sparse + multi-vector fused on the server.")
    key_takeaways([
        "Most popular databases now store and search vectors natively.",
        "Big win: one system, normal filters/joins/permissions, no syncing.",
        "pgvector is often the simplest start if you already run Postgres.",
    ])


# ---------------------------------------------------------------------------
# 4. Hybrid-native
# ---------------------------------------------------------------------------

def show_hybrid_native() -> None:
    st.markdown("### 4️⃣ Hybrid-native (2024–2025)")
    plain_english(
        "Databases learned to store **several kinds of vector per item** — a dense *meaning* vector, a sparse "
        "*keyword* vector, sometimes a multi-vector — and to run **multi-stage queries on the server**: search "
        "several ways, merge (RRF), re-rank, and return the final list in **one request**.",
        analogy="Instead of you phoning three experts and combining their answers yourself, the receptionist asks "
                "all three and hands you one merged shortlist.",
    )

    _section("⚙️ How it works — prefetch → combine → return")
    st.markdown("""
1. **Store** named vectors per point: e.g. `dense` (384 numbers), `bm25` (sparse), `colbert` (multi-vector).
2. **Prefetch:** run one or more cheap searches (dense, sparse, small vectors…) to get candidates.
3. **Combine:** fuse with RRF, or re-score the candidates with a more precise vector.
4. **Return** the final top *k* — one network round trip, no glue code in your app.

Before this, apps ran two searches, downloaded both result lists and merged them in their own code.
""")

    _section("🧪 Live demo — RRF calculator (edit the ranks)")
    st.caption("Type the rank each document got in the keyword search and the meaning search (0 = not returned). "
               "RRF score = Σ 1 / (k + rank). Real arithmetic.")
    k = st.number_input("RRF constant k", 1, 100, 60, key="db4_k",
                        help="60 is the value from the original RRF paper. Qdrant's built-in RRF uses a smaller k.")
    default = pd.DataFrame({
        "document": ["Error E1042: display driver…", "Black screen on startup…", "The E1042 code also appears…",
                     "If your monitor shows nothing…", "Change screen brightness…"],
        "keyword rank": [1, 3, 2, 0, 4],
        "meaning rank": [3, 1, 0, 2, 0],
    })
    df = st.data_editor(default, use_container_width=True, hide_index=True, key="db4_table")

    def part(r):
        return 1.0 / (k + r) if r and r > 0 else 0.0

    out = df.copy()
    out["keyword part"] = out["keyword rank"].fillna(0).astype(int).map(part).round(4)
    out["meaning part"] = out["meaning rank"].fillna(0).astype(int).map(part).round(4)
    out["RRF score"] = (out["keyword part"] + out["meaning part"]).round(4)
    st.dataframe(out.sort_values("RRF score", ascending=False), use_container_width=True, hide_index=True)
    st.info("Documents ranked well in **both** lists win. Try giving one document rank 1 in only one list — "
            "it usually loses to a document that is 2nd and 3rd in both.")

    _section("💻 Code — a two-stage query in one request")
    st.code(MULTISTAGE_CODE, language="python")
    st.caption("For a full dense + BM25 hybrid example with a live demo, see 📡 What's new → 🔀 Hybrid search.")

    _trade_off("Each item stores two or three kinds of vector (more storage, more ingestion work), and you need to "
               "know which stages to combine.",
               "Enterprise features and on-device (edge) deployment.")
    key_takeaways([
        "Hybrid-native = several vector types per item + multi-stage queries on the server.",
        "Prefetch → fuse/re-rank → return, all in one call.",
        "Makes hybrid search and re-ranking a configuration choice instead of custom code.",
    ])


# ---------------------------------------------------------------------------
# 5. Enterprise and edge
# ---------------------------------------------------------------------------

DEPLOY_MODES = pd.DataFrame([
    {"mode": "In-memory (`:memory:`)", "where it runs": "inside your Python process", "data survives restart?": "❌",
     "good for": "tests, demos, this app's PDF lab"},
    {"mode": "Local / embedded (`path=`)", "where it runs": "your laptop or app, a folder on disk",
     "data survives restart?": "✅", "good for": "desktop apps, prototypes, single-user tools"},
    {"mode": "Edge / on-device", "where it runs": "phones, cars, factory devices", "data survives restart?": "✅",
     "good for": "offline search, privacy, low latency"},
    {"mode": "Self-hosted server / cluster", "where it runs": "Docker / Kubernetes you manage",
     "data survives restart?": "✅", "good for": "full control, data residency"},
    {"mode": "Managed cloud", "where it runs": "the vendor runs it for you", "data survives restart?": "✅",
     "good for": "production without an ops team; multi-AZ, backups, audit"},
])


def show_enterprise_edge() -> None:
    st.markdown("### 5️⃣ Enterprise and edge (2026)")
    plain_english(
        "Vector databases grew in two directions. **Up:** features big organisations require — replicas across "
        "data centres (multi-AZ), audit logs, access control, GPU indexing. **Down:** small embedded versions that run "
        "**on the device** (e.g. Qdrant Edge), so search works offline and data never leaves the phone or machine.",
        analogy="The same car maker now sells armoured limousines for governments **and** compact city cars "
                "that fit in any garage.",
    )

    _section("⚙️ The two directions")
    c1, c2 = st.columns(2)
    c1.markdown("""
**🏢 Enterprise**
- Replication across availability zones (multi-AZ)
- Role-based access control, SSO
- Audit logs: who searched / changed what
- Snapshots, backups, tested restores
- GPU indexing for fast rebuilds
- Encryption, data residency options
""")
    c2.markdown("""
**📱 Edge**
- Runs inside an app or device, no server
- Works **offline**
- Data stays on the device (privacy)
- Very low latency
- Small memory footprint → small models,
  quantized vectors
""")

    _section("🌍 Worked examples")
    st.markdown("""
- **Bank (enterprise):** contract search for 3 business units — tenant filter on every query, 2 replicas in different
  zones, nightly snapshots, audit log for the regulator.
- **Field engineer's tablet (edge):** searches 5,000 repair manuals in a basement with no signal; results in
  milliseconds; manuals sync when back online.
- **Car assistant (edge):** *"How do I turn on the fog lights?"* answered from the owner's manual stored in the car.
""")

    _section("🧭 Where should your vectors live?")
    st.dataframe(DEPLOY_MODES, use_container_width=True, hide_index=True)

    _section("💻 Code — same client, different places")
    st.code(EDGE_CODE, language="python")
    st.caption("For the enterprise checklist and replication/snapshot code see 📡 What's new → 🏢 Enterprise operations.")

    _trade_off("Enterprise features cost money and setup time; edge deployments are limited by device memory and "
               "need a sync strategy. Version-specific products (e.g. Qdrant Edge) are new — check vendor docs.",
               None)
    key_takeaways([
        "The same vector search now runs from phones (edge) to multi-zone clusters (enterprise).",
        "Pick the deployment mode by where the data must live, who uses it and what must never go down.",
        "Code barely changes between modes — mostly the connection line.",
    ])


PAGES = {
    "1️⃣ Libraries — Annoy, FAISS": show_libraries,
    "2️⃣ Dedicated vector databases": show_dedicated,
    "3️⃣ Vectors everywhere — pgvector & co.": show_everywhere,
    "4️⃣ Hybrid-native": show_hybrid_native,
    "5️⃣ Enterprise & edge": show_enterprise_edge,
}
