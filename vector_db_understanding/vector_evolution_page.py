"""
vector_evolution_page.py — 🧭 Evolution of vectors, indexes and vector databases
=================================================================================
Sub-pages (picked from a selectbox, like the other modules):
  🗺️ Overview — the whole story   one-screen summary: each era fixed the previous era's biggest problem
  📈 Embeddings                    keyword counts → word2vec → BERT → SBERT → APIs/open models → multimodal
  🏗️ Indexes                       brute force → LSH → PQ/IVF → HNSW → DiskANN → quantization → GPU builds
  🗄️ Databases                     libraries → dedicated vector DBs → "vectors everywhere" → hybrid → enterprise
  🧮 Memory calculator             REAL arithmetic: float32 vs int8 vs binary vs Matryoshka-shortened
  📡 What's new (2026)             the changes worth teaching this year
"""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from teaching_helpers import key_takeaways, plain_english, simulated_note

# ---------------------------------------------------------------------------
# Data tables
# ---------------------------------------------------------------------------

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

# Each era as a short story: (title, the problem it solved, how it works in plain words, everyday example, what was still missing)
EMBEDDING_ERAS = [
    ("1️⃣ Counting words — Bag-of-words / TF-IDF (1970s–2000s)",
     "Computers needed *some* way to compare documents.",
     "Make a giant list with one slot per word in the dictionary and count how often each word appears. "
     "TF-IDF also gives rare words (like *'mortgage'*) more weight than common ones (like *'the'*).",
     "An old shop search: typing **sofa** finds products with the word *sofa* — and nothing else.",
     "No meaning at all. *'car'* and *'automobile'* share zero words, so they look completely unrelated."),
    ("2️⃣ Word vectors — word2vec, GloVe (2013–2014)",
     "Word counts had no idea that two different words could mean the same thing.",
     "Train a small neural network to predict a word from its neighbours. Words used in similar places "
     "(*'car'*, *'automobile'*, *'vehicle'*) end up with similar vectors of 100–300 numbers.",
     "The famous trick: **king − man + woman ≈ queen**. Searching *sofa* now also finds *couch*.",
     "Exactly one vector per word, whatever the sentence. *'river bank'* and *'bank loan'* get the same *'bank'*."),
    ("3️⃣ Context — ELMo, BERT (2018)",
     "One fixed vector per word couldn't tell different meanings apart.",
     "Read the **whole sentence** before deciding what each word means. BERT gives every word a 768-number "
     "vector that changes with its neighbours.",
     "*'I sat by the river **bank**'* and *'I opened a **bank** account'* now get different vectors for *bank*.",
     "BERT was not trained to compare whole sentences, so its raw sentence vectors are poor for search."),
    ("4️⃣ Sentence embeddings — Sentence-BERT (2019)",
     "We needed one vector per **sentence** where similar meaning = close vectors.",
     "Fine-tune BERT-style models on pairs of sentences that mean the same thing, so paraphrases land close "
     "together. The **all-MiniLM-L6-v2** model used everywhere in this app is from this family (384 numbers).",
     "*'How do I reset my password?'* lands right next to *'I forgot my login details'*.",
     "Good models were mostly English-only, and running them yourself needed some ML know-how."),
    ("5️⃣ Embeddings for everyone — APIs and open models (2022–2024)",
     "Teams without ML engineers wanted embeddings too.",
     "OpenAI's **ada-002** (Dec 2022) made embeddings one cheap API call. Open models (**E5, BGE, GTE**) quickly "
     "matched it for free. **text-embedding-3** (2024) added *Matryoshka* vectors you can shorten to save space.",
     "A startup builds a document Q&A bot in an afternoon with one API key — this is what kicked off the RAG boom.",
     "Text only. Charts, scanned pages and images were still invisible to search."),
    ("6️⃣ Multimodal and LLM-based embedders (2024–2026)",
     "Real documents contain images, tables and scans, not just text.",
     "Newer models put text, images (and sometimes audio, video or PDF pages) into **one shared vector space**. "
     "Some are built from LLMs (Qwen3-Embedding); some give several outputs at once (BGE-M3: dense + sparse + "
     "multi-vector); ColPali embeds a **picture of the page**.",
     "Ask *'What was Q3 revenue?'* and the search finds the **bar chart** on page 12 of the annual report.",
     "Bigger vectors and more cost — and leaderboards change every few months, so you still have to test on your data."),
]

INDEX_ERAS = [
    ("1️⃣ Brute force (flat) — always available",
     "Compare the question with **every** stored vector and keep the closest ones.",
     "Like reading every book in the library to find the one you want.",
     "Perfect accuracy (100% recall). Fine up to roughly 100k vectors — and used as the 'answer key' when testing other indexes.",
     "Gets slow as you grow: 10× more vectors = 10× more work for every single query."),
    ("2️⃣ LSH — Locality-Sensitive Hashing (1998)",
     "Use random 'cuts' through space to drop each vector into a bucket. Similar vectors usually land in the same "
     "bucket, so you only search inside one bucket.",
     "Sorting mail by postcode: you only look through the pile for your area.",
     "Very simple and fast. (Try it on the 🏗️ Index Types page.)",
     "With hundreds of dimensions, close neighbours often fall into different buckets, so it misses a lot. Mostly historic today."),
    ("3️⃣ IVF and Product Quantization (2011)",
     "**IVF** groups vectors into clusters and only searches the few clusters nearest the question. "
     "**PQ** compresses each vector into a short code, so billions of them fit in memory.",
     "IVF = going straight to the right *section* of the library. PQ = storing a short summary card instead of the whole book.",
     "Made **billion-scale** search possible on one machine (Facebook's FAISS library).",
     "Compression loses detail, so accuracy drops unless you re-check the top results."),
    ("4️⃣ HNSW — graphs (2016)",
     "Connect every vector to its nearest neighbours, in several layers. Search starts on a sparse top layer "
     "(long jumps) and walks down to denser layers (short steps), always moving closer to the question.",
     "Motorway → main road → side street → front door.",
     "Fast **and** accurate (often 95–99% recall). The default index in Qdrant, pgvector, Weaviate, Milvus and others.",
     "Uses a lot of RAM: the vectors *plus* the links between them."),
    ("5️⃣ DiskANN (2019) and quantization + rescoring (2023–24)",
     "**DiskANN** keeps the graph on a fast SSD instead of RAM. **Quantization** stores each number with fewer bits "
     "(int8 = 4× smaller, binary = 32× smaller), searches the small version, then **rescores** the top hits with "
     "the full-precision originals.",
     "Search with a rough sketch first, then check the shortlist against the real photo.",
     "Cuts RAM bills dramatically with only a small accuracy loss — now a standard production setting.",
     "More settings to tune, and you must measure recall after turning it on."),
    ("6️⃣ GPU index builds and new low-bit formats (2025–2026)",
     "Use GPUs to **build** HNSW indexes much faster, and newer quantization types that lose less accuracy at low bit counts.",
     "Like using a whole team instead of one person to re-shelve a library after a big delivery.",
     "Re-indexing millions of vectors after a model change goes from hours to minutes.",
     "Version-specific features: check your database's release notes before relying on them."),
]

DATABASE_ERAS = [
    ("1️⃣ Libraries — Annoy, FAISS (2013–2017)",
     "A code library that does fast vector search **inside your program**.",
     "An engine on a workbench: powerful, but you build the car around it.",
     "Spotify (Annoy) and Facebook (FAISS) used them for recommendations and image search.",
     "No server, no user accounts, weak filtering, and updating or deleting single items is awkward."),
    ("2️⃣ Dedicated vector databases — Milvus, Weaviate, Qdrant, Pinecone (2019–2021)",
     "A real database built around vectors: add / update / delete, store extra data (*payload*) with each vector, "
     "**filter** by it, save to disk, and talk to it over an API.",
     "The whole car, ready to drive.",
     "*'Find similar products — but only ones in stock and under £50.'*",
     "One more system to run, back up and secure next to your normal database."),
    ("3️⃣ Vectors everywhere — pgvector, Elasticsearch, OpenSearch, MongoDB, Redis (2021–2023)",
     "Databases you already use added a vector column type and a vector index.",
     "Your existing car gets a new feature instead of buying a second car.",
     "A team already on Postgres adds `pgvector` and ships semantic search without any new infrastructure.",
     "Usually fewer vector-specific features and tuning options than a dedicated vector DB at very large scale."),
    ("4️⃣ Hybrid-native (2024–2025)",
     "Store a **meaning** vector (dense) and a **keyword** vector (sparse) for each item and merge both result lists "
     "on the server in one call (e.g. Qdrant's Query API with RRF).",
     "Asking both a subject expert and a careful indexer, then combining their answers.",
     "A support search that handles *'error E1042'* (keywords) **and** *'my screen goes black'* (meaning).",
     "Two kinds of vectors to create and store per item."),
    ("5️⃣ Enterprise and edge (2026)",
     "Features big companies require: copies across data centres (Multi-AZ), audit logs, GPU indexing, plus small "
     "embedded versions that run **on the device** (e.g. Qdrant Edge).",
     "The car now comes with insurance paperwork and a compact city model.",
     "A bank can prove who searched what (audit log) and survive a data-centre outage.",
     "Mostly matters at large scale or in regulated industries — beginners can ignore it."),
]

# (title, what it is, why it matters, try it / example)
WHATS_NEW = [
    ("🔀 Hybrid search by default",
     "Store a meaning vector **and** a keyword vector for every chunk, and merge both result lists on the server with RRF.",
     "Meaning search misses exact codes and names; keyword search misses paraphrases. Together they miss far less.",
     "Qdrant PDF lab → tick **Hybrid (dense + sparse)** when ingesting, then compare searches."),
    ("🗜️ Quantization everywhere",
     "Store each vector number with fewer bits (int8, binary, and newer types such as Qdrant's TurboQuant in 2026).",
     "Memory is usually the biggest cost of a vector database. int8 cuts it about 4× with a small accuracy loss.",
     "Use the 🧮 Memory calculator sub-page to see the GB numbers for your own data size."),
    ("🪆 Matryoshka dimensions",
     "Some models are trained so the **first N numbers** of a vector are already a good, smaller vector — like nesting dolls.",
     "Cut 3072 → 512 numbers for an index about 6× smaller. **Only** works for models trained this way "
     "(OpenAI text-embedding-3, Nomic, Qwen3-Embedding…); cutting other models' vectors ruins them.",
     "In the Memory calculator, set *Matryoshka-shortened to* 512 and compare."),
    ("🖼️ Multimodal embeddings",
     "One vector space for text, images, PDFs (and for some models audio/video), e.g. Gemini Embedding 2 (Mar 2026).",
     "Charts, screenshots and scanned pages become searchable with a normal text question.",
     "*'Show me the slide with the revenue chart'* finds the slide image directly."),
    ("🔬 Late interaction / multi-vector",
     "Keep one small vector **per word** (ColBERT) or per page patch (ColPali) instead of one per passage.",
     "More precise matching — great for re-ranking — but uses much more storage.",
     "Often used as a second step: fast single-vector search → multi-vector re-rank of the top 100."),
    ("👍 Relevance feedback",
     "Steer a search with examples: *'more like this one, less like that one'* (Qdrant 1.17 Relevance Feedback Query, Feb 2026).",
     "Lets users improve results by clicking 👍 / 👎 instead of rewriting their question.",
     "A recruiter marks two good CVs and one bad one; the next results move towards the good ones."),
    ("🏁 Leaderboards move fast",
     "MTEB is a public scoreboard for embedding models. In 2026 open models (Qwen3- and Gemma-based) lead; "
     "OpenAI text-embedding-3 is mid-table.",
     "The 'best' model changes every few months — and the leaderboard may not reflect **your** documents.",
     "Build a small test set (20–50 real questions with known answers) and compare 2–3 models on it."),
    ("🏢 Enterprise operations",
     "Managed services added GPU indexing, Multi-AZ clusters and audit logs (e.g. Qdrant Cloud, Apr 2026).",
     "Regulated companies (banks, healthcare) need these before they can go to production.",
     "Mostly relevant when you move from prototype to a company-wide system."),
    ("🌳 Vectorless retrieval",
     "For long, well-structured documents an LLM can navigate the table of contents like a tree instead of comparing chunk vectors.",
     "Can beat similarity search on manuals, contracts and reports where structure matters.",
     "See the 🌳 Vectorless RAG page in the RAG app."),
]

SUBPAGES = [
    "🗺️ Overview — the whole story",
    "📈 Embeddings — how vectors got smarter",
    "🏗️ Indexes — how search got faster",
    "🗄️ Databases — where vectors live",
    "🧮 Memory calculator — how much RAM?",
    "📡 What's new (2026)",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


def _era_story(eras, labels=("😣 Problem it solved", "⚙️ How it works", "🌍 Example", "⚠️ Still missing")) -> None:
    """Render each era as an expander with the same four headings, so every era reads the same way."""
    for i, (title, *parts) in enumerate(eras):
        with st.expander(title, expanded=(i == 0)):
            for label, text in zip(labels, parts):
                st.markdown(f"**{label}:** {text}")


def memory_bytes(n_vectors: int, dims: int, bits_per_dim: float, graph_m: int = 16) -> dict:
    """Raw vector bytes + approximate HNSW graph overhead (layer 0 keeps up to 2·M neighbour ids of 4 bytes each)."""
    vec = n_vectors * dims * bits_per_dim / 8
    graph = n_vectors * graph_m * 2 * 4
    return {"vectors": vec, "graph": graph, "total": vec + graph}


def word_overlap(a: str, b: str) -> float:
    """Share of distinct words two texts have in common (Jaccard) — a stand-in for 'counting words' search."""
    wa = {w.strip(".,!?;:'\"").lower() for w in a.split()} - {""}
    wb = {w.strip(".,!?;:'\"").lower() for w in b.split()} - {""}
    return len(wa & wb) / len(wa | wb) if (wa or wb) else 0.0


# ---------------------------------------------------------------------------
# Sub-pages
# ---------------------------------------------------------------------------

def _show_overview() -> None:
    st.markdown("### 🗺️ The whole story on one screen")
    plain_english(
        "Vector search grew up in three parallel tracks: **better vectors** (embeddings), **faster ways to search "
        "them** (indexes) and **better places to keep them** (databases). In every track, each new idea fixed the "
        "biggest problem of the one before.",
        analogy="Think of how maps evolved: a list of town names → a paper map with real positions → a sat-nav "
                "that understands traffic. Each step kept what worked and fixed what didn't.",
    )

    st.markdown("#### The story in five chapters")
    st.markdown("""
| # | Problem | Fix | Track |
|---|---|---|---|
| 1 | Word counts couldn't see meaning (*car* ≠ *automobile*) | **Word vectors** (word2vec, 2013) | 📈 Embeddings |
| 2 | One vector per word ignored context (*river bank* vs *bank loan*) | **Context models** (BERT, 2018) → **sentence embeddings** (2019) | 📈 Embeddings |
| 3 | Comparing against every vector got too slow | **Indexes** — HNSW graphs (2016) became the default | 🏗️ Indexes |
| 4 | Indexes used too much RAM | **Quantization** — store numbers with fewer bits (2023–24) | 🏗️ Indexes |
| 5 | Search libraries weren't real databases | **Vector databases**, then vectors inside every database, then hybrid search | 🗄️ Databases |
""")

    st.markdown("#### 🌍 What this looks like in real life")
    st.markdown("""
- **2005** — a shop search for *sofa* misses every product called *couch*.
- **2015** — word vectors know *sofa ≈ couch*, but *'cheap sofa not leather'* still confuses them.
- **2020** — sentence embeddings understand the whole question; HNSW answers it in milliseconds across millions of products.
- **2026** — the same search also matches product **photos**, mixes in exact keyword matches (*model SKU-4471*),
  and runs on a quantized index that costs a fraction of the RAM.
""")

    st.markdown("#### 🧭 How to use this module")
    st.markdown("""
Pick a sub-page from the menu above. Each one follows the same pattern: **plain-English summary → the eras one by
one (problem, how it works, example, what was still missing) → timeline and table → key takeaways.**
Start with 📈 **Embeddings**, then 🏗️ **Indexes**, then 🗄️ **Databases**. Use 🧮 **Memory calculator** when you
want real numbers, and 📡 **What's new** for this year's changes.
""")

    with st.expander("📖 Glossary for this module"):
        st.markdown("""
- **Embedding** — a list of numbers that captures what a piece of text (or image) means
- **Dimensions** — how many numbers are in that list (e.g. 384, 1536)
- **Index** — a shortcut structure so a search doesn't have to compare against every vector
- **Recall** — share of the true nearest neighbours a search actually returns (100% = misses nothing)
- **Quantization** — storing each number with fewer bits (int8, binary) to save memory
- **Rescoring** — search the small compressed vectors, then re-rank the top hits with the full-precision originals
- **MTEB** — public leaderboard that scores embedding models on many tasks
- **RRF (Reciprocal Rank Fusion)** — merges two ranked lists (e.g. keyword + vector) by rank position
- **Matryoshka** — a model trained so the first N numbers of its vector are a usable smaller vector
- **Late interaction / multi-vector** — one vector per token instead of per passage; more precise, more storage
- **MIPS** — maximum inner product search (nearest neighbours by dot product)
- **MoE** — mixture of experts: a model that routes each input to a few specialised sub-networks
- **Multi-AZ** — copies in several data-centre "availability zones" so one outage doesn't take you down
""")

    key_takeaways([
        "Three tracks evolved together: **embeddings** (what the vectors mean), **indexes** (how fast you search) "
        "and **databases** (where vectors are stored and managed).",
        "Each era fixed the previous era's biggest weakness — learning the *problem* makes the *solution* easy to remember.",
        "Today's typical stack: a sentence-embedding model + an HNSW index (often quantized) + a vector database or pgvector, "
        "with hybrid search turned on.",
    ])


def _show_embeddings() -> None:
    st.markdown("### 📈 Embeddings — how vectors got smarter")
    plain_english(
        "An embedding turns text into a list of numbers so that **similar meaning = similar numbers**. Over 50 years "
        "the models making those numbers went from *counting words* to *understanding whole sentences, images and pages*.",
        analogy="Describing a person: first just their name (word counts), then their job and hobbies (word "
                "vectors), then how they behave in different situations (context), and now a photo too (multimodal).",
    )

    st.markdown("#### The six eras, one by one")
    _era_story(EMBEDDING_ERAS)

    st.markdown("#### 🧪 Try it: counting words vs understanding meaning")
    st.caption("Era 1 compares shared words. Era 4 (the MiniLM model this app uses) compares meaning. "
               "Edit the sentences and see where they disagree.")
    c1, c2 = st.columns(2)
    s1 = c1.text_input("Sentence A", "I bought a new car yesterday", key="evo_s1")
    s2 = c2.text_input("Sentence B", "Yesterday I purchased a brand-new automobile", key="evo_s2")
    st.metric("Era 1 — shared words (0 = none, 1 = identical word sets)", f"{word_overlap(s1, s2):.2f}")
    if st.button("Compare meaning with the real MiniLM model (Era 4)", key="evo_embed"):
        try:
            from qdrant_pdf_pipeline import embed_texts  # lazy: loads torch only when needed
            vecs, _, model_name = embed_texts([s1, s2])
            cos = sum(x * y for x, y in zip(vecs[0], vecs[1]))  # vectors are normalised → dot = cosine
            st.metric(f"Era 4 — meaning similarity (cosine, {model_name})", f"{cos:.2f}")
            st.caption("Rough guide for MiniLM: above ~0.6 = same topic or paraphrase, below ~0.3 = unrelated.")
        except Exception as e:  # model download / torch problems shouldn't break the page
            st.warning(f"Couldn't load the embedding model here: {e}")
    st.info("💡 Try **'The bank raised interest rates'** vs **'We had a picnic on the river bank'** — they share "
            "*the* and *bank*, but the meaning score is low. That's exactly the problem Eras 2–4 solved.")

    st.markdown("#### 📅 Timeline")
    df = pd.DataFrame(EMBEDDINGS, columns=["When", "Model / idea", "Dimensions", "Why it mattered"])
    _timeline(df, "Model / idea")
    st.dataframe(df, use_container_width=True, hide_index=True)

    key_takeaways([
        "Each era fixed one gap: **no meaning** → word vectors; **no context** → BERT; **no sentence similarity** → "
        "Sentence-BERT; **hard to use** → APIs and open models; **text only** → multimodal.",
        "The rule that never changed: **questions and documents must be embedded with the same model**. "
        "Switching models means re-embedding everything — plan it like a data migration.",
        "Newest is not automatically best for you: test 2–3 models on 20–50 of your own real questions.",
    ])


def _show_indexes() -> None:
    st.markdown("### 🏗️ Indexes — how search got faster")
    plain_english(
        "Finding the nearest vectors by comparing against **every** stored vector is perfectly accurate but slow "
        "at scale. An **index** is a shortcut: it skips most of the vectors and still finds (almost) the same answers.",
        analogy="Finding a book: read every shelf (brute force), go to the right section first (IVF), or ask a "
                "librarian who knows which books sit next to which (HNSW).",
    )
    st.markdown("The trade-off every index makes: **speed** vs **recall** (did we miss any true neighbours?) vs **memory**.")

    st.markdown("#### The six steps, one by one")
    _era_story(INDEX_ERAS, labels=("⚙️ How it works", "🧩 Analogy", "✅ Why it helped", "⚠️ Weak spot"))

    st.markdown("#### 🧮 Try it: how much work does one query take?")
    n = st.select_slider("Number of stored vectors", options=[10_000, 100_000, 1_000_000, 10_000_000,
                                                              100_000_000, 1_000_000_000], value=1_000_000,
                         format_func=lambda v: f"{v:,}", key="evo_idx_n")
    nlist = int(math.sqrt(n))
    ivf = nlist + 10 * (n // nlist)  # compare with every centroid, then scan the 10 nearest clusters
    hnsw = int(100 * 16 * 2 * max(1, math.log10(n) / 6))  # ~ef × 2M neighbours checked, growing very slowly
    rows = pd.DataFrame([
        {"Index": "Brute force", "Vectors compared per query (approx.)": n},
        {"Index": "IVF (√N clusters, search 10)", "Vectors compared per query (approx.)": ivf},
        {"Index": "HNSW (m=16, ef=100)", "Vectors compared per query (approx.)": hnsw},
    ])
    rows["vs brute force"] = (n / rows["Vectors compared per query (approx.)"]).map(lambda x: f"{x:,.0f}× less work")
    st.dataframe(rows.style.format({"Vectors compared per query (approx.)": "{:,}"}),
                 use_container_width=True, hide_index=True)
    simulated_note("The IVF and HNSW counts")
    st.caption("Brute force grows in step with your data. IVF grows with √N. HNSW grows very slowly — that's why it "
               "became the default.")

    st.markdown("#### 🧭 Which index would you use today?")
    st.markdown("""
| Your situation | Use | Why |
|---|---|---|
| Under ~100k vectors, or building a test answer key | **Brute force / flat** | Exact, simple, fast enough |
| Most apps (thousands to tens of millions) | **HNSW** | Fast and accurate; the default almost everywhere |
| RAM is the expensive part | **HNSW + int8 or binary quantization + rescoring** | 4–32× less memory, small recall loss |
| Billions of vectors, or bigger than RAM | **IVF-PQ** or **DiskANN** | Compressed or on SSD |
""")

    st.markdown("#### 📅 Timeline")
    df = pd.DataFrame(INDEXES, columns=["When", "Index", "Idea", "Where you see it"])
    _timeline(df, "Index")
    st.dataframe(df, use_container_width=True, hide_index=True)

    key_takeaways([
        "An index trades a little **recall** for a lot of **speed** — always measure recall against brute force.",
        "**HNSW** is the default in today's vector databases; its weak spot is RAM, which quantization fixes.",
        "Quantize, then **rescore** the top results with the original vectors — you keep most of the accuracy.",
        "You rarely pick an index by hand at small scale; the database's default (HNSW) is usually right.",
    ])


def _show_databases() -> None:
    st.markdown("### 🗄️ Databases — where vectors live")
    plain_english(
        "An index only *searches*. A real application also needs to **add, update and delete** items, **filter** by "
        "extra data (price, date, user), **save** to disk, handle many users and keep backups. Vector databases grew "
        "from simple search libraries into full databases — and then normal databases learned to store vectors too.",
        analogy="A library (FAISS) is an engine on a workbench. A vector database is the whole car. "
                "pgvector is adding that engine to the car you already own.",
    )

    st.markdown("#### The five eras, one by one")
    _era_story(DATABASE_ERAS, labels=("⚙️ What it is", "🧩 Analogy", "🌍 Example", "⚠️ Trade-off"))

    st.markdown("#### 🧭 Try it: which kind fits you?")
    situation = st.selectbox("Pick the situation closest to yours:", [
        "I'm learning or prototyping on my laptop",
        "We already run PostgreSQL and have under ~10M vectors",
        "Search is the core product, with heavy filtering and large scale",
        "We need keyword + meaning search together",
        "We're a regulated company (bank, hospital) going to production",
    ], key="evo_db_choice")
    advice = {
        "I'm learning or prototyping on my laptop":
            "**Chroma** or **Qdrant in-memory / local mode** (like this app's PDF lab). Nothing to install or pay for.",
        "We already run PostgreSQL and have under ~10M vectors":
            "**pgvector** — one database to run, back up and secure. Move to a dedicated DB only if you outgrow it.",
        "Search is the core product, with heavy filtering and large scale":
            "A **dedicated vector DB** (Qdrant, Milvus, Weaviate, Pinecone) — more tuning options, quantization and scaling tools.",
        "We need keyword + meaning search together":
            "A **hybrid-native** setup: Qdrant / Weaviate / Elasticsearch with dense + sparse vectors fused by RRF.",
        "We're a regulated company (bank, hospital) going to production":
            "A managed service or self-hosted cluster with **multi-AZ replication, audit logs and access control** — "
            "check these exist *before* you pick the vendor.",
    }
    st.success(advice[situation])

    st.markdown("#### 📅 Timeline")
    df = pd.DataFrame(DATABASES, columns=["When", "Era", "Examples", "What it added"])
    _timeline(df, "Era")
    st.dataframe(df, use_container_width=True, hide_index=True)

    key_takeaways([
        "Library → dedicated vector DB → vectors in every DB → hybrid → enterprise: each step added what real apps needed.",
        "**Filtering** (*only in stock, only this user's files*) is the feature that turned search libraries into databases.",
        "If you already run Postgres, **pgvector** is often the simplest start; pick a dedicated vector DB when search is the product.",
    ])


def _show_memory() -> None:
    st.markdown("### 🧮 Memory calculator — how much RAM do your vectors need?")
    plain_english(
        "Every vector is a list of numbers, and each number takes memory. A normal number (**float32**) takes 4 bytes, "
        "so one 1536-number vector is 1536 × 4 = **6 KB**. Multiply by millions of documents and RAM becomes the main "
        "cost — which is why **quantization** (fewer bits per number) and **shorter vectors** (Matryoshka) matter.",
        analogy="Photos on your phone: full-resolution originals (float32) vs compressed JPEGs (int8) vs tiny "
                "thumbnails (binary). Thumbnails are great for scrolling; you open the original when it matters.",
    )
    st.markdown("""
**Worked example:** 1 million chunks × 1536 numbers × 4 bytes = **6.1 GB** just for the vectors.
Switch to int8 (1 byte per number) → **1.5 GB**. Binary (1 bit per number) → **0.19 GB**.
""")
    with st.expander("What do the formats mean?"):
        st.markdown("""
| Format | Bits per number | Size vs float32 | Accuracy | Use it when |
|---|---|---|---|---|
| **float32** | 32 | 1× | Full | Small collections, or kept on disk for rescoring |
| **float16** | 16 | ½ | Almost full | Easy win with almost no loss |
| **int8 (scalar)** | 8 | ¼ | Small loss | The safe production default |
| **binary** | 1 | 1/32 | Bigger loss — needs rescoring | Huge collections, models that tolerate it |
""")

    st.markdown("#### 🧪 Try it with your numbers")
    st.markdown("Real arithmetic (not simulated):")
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

    key_takeaways([
        "RAM ≈ number of vectors × dimensions × bytes per number, **plus** the index graph.",
        "**int8** is the safe default (≈4× smaller); **binary** is ≈32× smaller but needs rescoring.",
        "Shortening vectors (Matryoshka) only works with models trained for it — check recall afterwards.",
        "Quantization shrinks the vectors, not the HNSW links — at very low bits the graph dominates.",
    ])


def _show_whats_new() -> None:
    st.markdown("### 📡 What's new (2026)")
    plain_english(
        "The basics haven't changed — embed, index, search. What changed is that search became **hybrid** "
        "(keywords + meaning), **cheaper** (quantization, shorter vectors), able to see **images and pages**, "
        "and ready for **big-company production** use.",
    )
    st.caption("Version numbers and dates below are specific releases — check the vendor's release notes before "
               "relying on a particular feature.")

    for i, (title, what, why, example) in enumerate(WHATS_NEW):
        with st.expander(title, expanded=(i == 0)):
            st.markdown(f"**What it is:** {what}")
            st.markdown(f"**Why it matters:** {why}")
            st.markdown(f"**🌍 Try it / example:** {example}")

    st.markdown("#### 🧭 If you only remember three")
    st.markdown("""
1. **Turn on hybrid search** — it fixes the most common 'why didn't it find X?' complaints.
2. **Turn on int8 quantization** once your collection gets big — big savings, small loss.
3. **Test models on your own data** — leaderboards move every few months.
""")

    key_takeaways([
        "2026's themes: **hybrid**, **cheaper memory**, **multimodal**, and **enterprise-ready**.",
        "None of these replace the basics on the earlier pages — they're settings and options on top of them.",
        "Measure before and after any change with a small set of real questions (recall@k).",
    ])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def show_vector_evolution() -> None:
    st.markdown("## 🧭 Evolution of Vectors & Vector Databases")
    st.markdown("From counting words to multimodal, quantized, hybrid vector search — and what changed in 2026.")

    page = st.selectbox("Choose a topic to explore:", SUBPAGES, key="evo_subpage")
    st.markdown("---")
    {
        SUBPAGES[0]: _show_overview,
        SUBPAGES[1]: _show_embeddings,
        SUBPAGES[2]: _show_indexes,
        SUBPAGES[3]: _show_databases,
        SUBPAGES[4]: _show_memory,
        SUBPAGES[5]: _show_whats_new,
    }[page]()
