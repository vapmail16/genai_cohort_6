"""
evolution_embeddings.py — 📈 one full page per embedding era
============================================================
Layout of every page: 🗣️ plain English → ⚙️ how it works → 🌍 worked example → 🧪 live demo
→ 💻 code → ⚠️ what was still missing (→ next era) → 📝 key takeaways.

Demos are real computations (scikit-learn TF-IDF, numpy, the MiniLM model) unless labelled illustrative.
Runnable code samples are executed by tests/test_evolution_snippets.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from teaching_helpers import key_takeaways, plain_english, simulated_note


def _section(title: str) -> None:
    st.markdown(f"#### {title}")


def _still_missing(text: str, next_era: str | None) -> None:
    msg = f"**⚠️ What was still missing:** {text}"
    if next_era:
        msg += f"\n\n**➡️ Next era:** {next_era}"
    st.warning(msg)


def _encode(texts: list[str]) -> np.ndarray:
    from qdrant_pdf_pipeline import embed_texts  # lazy: loads torch only when a demo button is pressed
    vecs, _, _ = embed_texts(texts)
    return np.asarray(vecs, dtype=np.float32)


def _heatmap(matrix: np.ndarray, labels: list[str], title: str, zmin=0.0, zmax=1.0) -> None:
    short = [lbl if len(lbl) <= 32 else lbl[:30] + "…" for lbl in labels]
    fig = go.Figure(go.Heatmap(z=matrix, x=short, y=short, zmin=zmin, zmax=zmax, colorscale="Blues",
                               text=np.round(matrix, 2), texttemplate="%{text}"))
    fig.update_layout(height=420, title=title, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Code samples
# ---------------------------------------------------------------------------

TFIDF_CODE = '''\
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = ["I bought a new car", "The automobile was expensive", "My new car is red"]
vectorizer = TfidfVectorizer()               # one column per word in the vocabulary
X = vectorizer.fit_transform(docs)           # sparse matrix: docs × vocabulary

print(vectorizer.get_feature_names_out())    # the "dimensions" are just words
query = vectorizer.transform(["new car"])
print(cosine_similarity(query, X))           # 'automobile' doc scores 0 — no shared words
'''

WORD2VEC_CODE = '''\
# pip install gensim   (not installed in this app's venv)
import gensim.downloader as api

wv = api.load("glove-wiki-gigaword-100")     # 100 numbers per word, ~130 MB download

print(wv.most_similar("car", topn=3))        # [('vehicle', ...), ('cars', ...), ('truck', ...)]
print(wv.most_similar(positive=["king", "woman"], negative=["man"], topn=1))   # [('queen', ...)]

# The weakness: ONE vector per word, whatever the sentence
v = wv["bank"]                               # same vector for 'river bank' and 'bank loan'
'''

BERT_CODE = '''\
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")   # a small BERT-style model

def word_vector(sentence, word):
    tokens = model.tokenizer.tokenize(sentence)
    vecs = model.encode(sentence, output_value="token_embeddings")      # one vector PER TOKEN
    return vecs[tokens.index(word) + 1]       # +1 skips the [CLS] token at the start

a = word_vector("I sat by the river bank", "bank")
b = word_vector("I opened a bank account", "bank")
cos = (a @ b) / (a.norm() * b.norm())
print(float(cos))                             # well below 1.0 — 'bank' changes with its context
'''

SBERT_CODE = '''\
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")   # 384 numbers per sentence

sentences = ["How do I reset my password?",
             "I forgot my login details",
             "What time does the shop open?"]
emb = model.encode(sentences, normalize_embeddings=True)   # length 1 → dot product = cosine

print(emb.shape)            # (3, 384)
print(emb @ emb.T)          # paraphrases (0 and 1) score far higher than the unrelated pair
'''

API_CODE = '''\
# Option A — a paid API (no model to host)
from openai import OpenAI
client = OpenAI()                                           # reads OPENAI_API_KEY
resp = client.embeddings.create(model="text-embedding-3-small",
                                input=["How do I reset my password?"])
vec = resp.data[0].embedding                                # 1536 numbers

# Option B — an open model on your own machine (free, data never leaves)
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-small-en-v1.5")       # 384 numbers, ~130 MB
vec = model.encode("How do I reset my password?", normalize_embeddings=True)
'''

MODERN_CODE = '''\
# An LLM-based open embedder (2025). Many modern models want an INSTRUCTION on the query side.
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")    # ~1.2 GB download, up to 1024 numbers

docs = ["Refunds are issued within 14 days of receiving the returned item."]
doc_vecs = model.encode(docs, normalize_embeddings=True)
query_vecs = model.encode(["How long until I get my money back?"],
                          prompt_name="query", normalize_embeddings=True)   # adds the query instruction
print(query_vecs @ doc_vecs.T)

# Always read the model card: query prefix/instruction, max length, Matryoshka sizes, licence.
'''


# ---------------------------------------------------------------------------
# 1. Bag-of-words / TF-IDF
# ---------------------------------------------------------------------------

TFIDF_DOCS = [
    "I bought a new car yesterday",
    "The automobile dealer offered a discount",
    "My new car is red",
    "The bank approved my car loan",
    "We walked along the river bank",
]


def show_tfidf() -> None:
    st.markdown("### 1️⃣ Counting words — Bag-of-words and TF-IDF (1970s–2000s)")
    plain_english(
        "Turn each document into a long list with **one slot per word in the vocabulary**, holding how often that "
        "word appears. Two documents are similar if they use the **same words**. TF-IDF adds one improvement: rare, "
        "specific words count more than common ones like *the*.",
        analogy="Comparing two shopping receipts by which items appear on both. *Apples* and *apples* match; "
                "*apples* and *pears* don't — even though both are fruit.",
    )

    _section("⚙️ How it works, step by step")
    st.markdown("""
1. **Build a vocabulary** — every distinct word in all documents. Each word is one dimension (often 10,000+).
2. **Count** how often each word appears in each document → **TF** (term frequency).
3. **Down-weight common words** — a word in *every* document tells you nothing → multiply by
   **IDF = log(total docs ÷ docs containing the word)**.
4. **Compare** documents (or a query and a document) with cosine similarity of these vectors.

Most slots are **zero** (a document uses only a few of the 10,000 words) — that's why these are called **sparse** vectors.
""")

    _section("🌍 Worked example — by hand")
    st.markdown("""
Three documents: **D1** *"new car"*, **D2** *"new automobile"*, **D3** *"red car"*.

| word | D1 | D2 | D3 | in how many docs? | IDF = log(3 ÷ n) |
|---|---|---|---|---|---|
| new | 1 | 1 | 0 | 2 | log(1.5) = 0.41 |
| car | 1 | 0 | 1 | 2 | 0.41 |
| automobile | 0 | 1 | 0 | 1 | log(3) = 1.10 |
| red | 0 | 0 | 1 | 1 | 1.10 |

Query *"car"* → matches D1 and D3. **D2 scores exactly 0**, although an automobile *is* a car.
That single fact is why the next 50 years of research happened.
""")

    _section("🧪 Live demo — real TF-IDF with scikit-learn")
    q = st.text_input("Search query", "new car", key="emb1_q")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer()
    X = vec.fit_transform(TFIDF_DOCS)
    scores = cosine_similarity(vec.transform([q]), X)[0]
    df = pd.DataFrame({"document": TFIDF_DOCS, "TF-IDF score": scores.round(3)}).sort_values(
        "TF-IDF score", ascending=False)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption(f"Vocabulary = {len(vec.get_feature_names_out())} words → each document is a "
               f"{len(vec.get_feature_names_out())}-number vector, mostly zeros.")
    st.info("Try **automobile** → only the dealer sentence scores. Try **bank** → the loan *and* the river score "
            "the same way. Word counts see spelling, not meaning.")

    _section("💻 Code")
    st.code(TFIDF_CODE, language="python")

    _still_missing("No meaning. Synonyms score zero (*car* vs *automobile*) and one spelling with two meanings "
                   "(*bank*) looks identical.",
                   "word2vec learned that words used in similar places mean similar things.")
    st.success("**🔁 Still alive today:** BM25 (an improved TF-IDF) is the *keyword* half of hybrid search — it never "
               "misses exact codes like *E1042*.")
    key_takeaways([
        "Bag-of-words / TF-IDF = one dimension per word, value = (weighted) count.",
        "IDF makes rare words matter more than common ones.",
        "Fast, explainable, great for exact terms — blind to meaning.",
    ])


# ---------------------------------------------------------------------------
# 2. word2vec / GloVe
# ---------------------------------------------------------------------------

# Hand-made 4-number word vectors: [royalty, male, female, vehicle]
TOY_WORDS = {
    "king": [0.95, 0.90, 0.05, 0.0], "queen": [0.95, 0.05, 0.90, 0.0], "man": [0.05, 0.90, 0.05, 0.0],
    "woman": [0.05, 0.05, 0.90, 0.0], "prince": [0.80, 0.85, 0.05, 0.0], "princess": [0.80, 0.05, 0.85, 0.0],
    "car": [0.0, 0.1, 0.1, 0.95], "automobile": [0.0, 0.1, 0.1, 0.90],
}


def show_word2vec() -> None:
    st.markdown("### 2️⃣ Word vectors — word2vec and GloVe (2013–2014)")
    plain_english(
        "Give every word a short list of numbers (100–300) learned from billions of sentences, so that words used in "
        "**similar places** get **similar numbers**. *Car* and *automobile* appear next to *drive*, *engine*, "
        "*road* — so their vectors end up close together.",
        analogy="You can guess what a new word means from the company it keeps: *'I parked my **zorb** in the garage "
                "and filled it with petrol'* — a zorb is probably a car.",
    )

    _section("⚙️ How it works, step by step")
    st.markdown("""
1. **Slide a window** over huge amounts of text (e.g. 5 words at a time).
2. **Train a tiny neural network** to predict a word from its neighbours (*CBOW*) or the neighbours from the word (*skip-gram*).
3. The network's internal weights for each word become its **vector**.
4. Words with similar neighbours get similar vectors — and directions start to *mean* something
   (e.g. a "male → female" direction).
""")

    _section("🌍 Worked example — king − man + woman ≈ queen")
    st.caption("Hand-made 4-number vectors so you can follow the arithmetic: [royalty, male, female, vehicle]. "
               "Real word2vec learns 300 numbers with no human labels.")
    c1, c2, c3 = st.columns(3)
    a = c1.selectbox("Start with", list(TOY_WORDS), index=0, key="emb2_a")
    b = c2.selectbox("minus", list(TOY_WORDS), index=2, key="emb2_b")
    c = c3.selectbox("plus", list(TOY_WORDS), index=3, key="emb2_c")
    W = {w: np.array(v) for w, v in TOY_WORDS.items()}
    result = W[a] - W[b] + W[c]

    def cos(x, y):
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))

    ranked = sorted(((w, cos(result, v)) for w, v in W.items() if w not in {a, b, c}), key=lambda t: -t[1])
    st.markdown(f"`{a}` {np.round(W[a], 2).tolist()} − `{b}` {np.round(W[b], 2).tolist()} + `{c}` "
                f"{np.round(W[c], 2).tolist()} = **{np.round(result, 2).tolist()}**")
    st.dataframe(pd.DataFrame(ranked, columns=["closest word", "cosine"]).round(3),
                 use_container_width=True, hide_index=True)
    st.info(f"The closest word to the result is **{ranked[0][0]}**. Try *prince − man + woman*.")

    _section("🧪 And the problem — one vector per word")
    st.markdown("""
| Sentence | Vector used for *bank* |
|---|---|
| *I sat by the river **bank*** | the **same** 300 numbers |
| *The **bank** approved my loan* | the **same** 300 numbers |

word2vec averages every meaning of *bank* into one vector, sitting awkwardly between *river* and *money*.
""")

    _section("💻 Code")
    st.code(WORD2VEC_CODE, language="python")
    st.caption("Not run here (gensim isn't installed and the vectors are a ~130 MB download).")

    _still_missing("Context. One vector per word means *bank*, *apple* (fruit / company) and *bat* each get a single "
                   "blended meaning. And there's no good vector for a whole sentence — averaging word vectors loses word order.",
                   "BERT reads the whole sentence before deciding what each word means.")
    key_takeaways([
        "word2vec/GloVe: 100–300 learned numbers per **word**; similar usage → similar vectors.",
        "Vector arithmetic captures relationships (king − man + woman ≈ queen).",
        "One vector per word, regardless of sentence — no context.",
    ])


# ---------------------------------------------------------------------------
# 3. BERT / context
# ---------------------------------------------------------------------------

BANK_SENTENCES = [
    "I sat by the river bank",
    "We fished from the muddy bank of the stream",
    "I opened a bank account",
    "The bank approved my mortgage",
]


def _word_vecs(sentences: list[str], word: str) -> np.ndarray:
    from qdrant_pdf_pipeline import _load_encoder
    model, _ = _load_encoder()
    out = []
    for s in sentences:
        toks = model.tokenizer.tokenize(s)
        vecs = model.encode(s, output_value="token_embeddings")
        v = vecs[toks.index(word) + 1].cpu().numpy()   # +1 skips [CLS]
        out.append(v / np.linalg.norm(v))
    return np.stack(out)


def show_bert() -> None:
    st.markdown("### 3️⃣ Context — ELMo and BERT (2018)")
    plain_english(
        "Read the **whole sentence** before deciding what each word means. BERT gives every word a vector that "
        "**changes with its neighbours**, so *bank* in *river bank* and *bank* in *bank loan* get different vectors.",
        analogy="A good reader doesn't look words up in isolation — they read the sentence and the meaning of "
                "*bank* is obvious from context.",
    )

    _section("⚙️ How it works, step by step")
    st.markdown("""
1. **Split text into tokens** (word pieces: *playing* → *play* + *##ing*).
2. **Transformer layers with attention:** every token looks at every other token in the sentence and mixes in
   information from the ones that matter (*bank* pays attention to *river* or to *loan*).
3. **Pre-train** on billions of sentences by hiding 15% of the words and predicting them (*masked language modelling*).
4. **Output:** one context-aware vector per token (768 numbers for BERT-base, 12 layers).
""")

    _section("🌍 Worked example")
    st.markdown("""
- *"I sat by the river **bank**"* → attention links *bank* ↔ *river*, *sat* → vector lands near *shore*, *edge*.
- *"The **bank** approved my mortgage"* → attention links *bank* ↔ *approved*, *mortgage* → vector lands near *lender*.
""")

    _section("🧪 Live demo — the same word, four contexts (real model)")
    st.caption("Uses MiniLM (a small BERT-style model) to get the vector of the token *bank* inside each sentence, "
               "then compares them.")
    if st.button("Compare the four 'bank' vectors", key="emb3_run"):
        try:
            V = _word_vecs(BANK_SENTENCES, "bank")
            _heatmap(V @ V.T, BANK_SENTENCES, "Cosine similarity of the word 'bank' in each sentence")
            st.info("The two *river* banks are closer to each other, and the two *money* banks are closer to each "
                    "other, than either is to the other meaning. word2vec would show 1.00 everywhere.")
        except Exception as e:
            st.warning(f"Couldn't load the model here: {e}")

    _section("💻 Code")
    st.code(BERT_CODE, language="python")

    _still_missing("BERT wasn't trained to compare **whole sentences**. Averaging its token vectors gives poor search "
                   "results, and comparing two sentences properly meant running both through BERT *together* — far too "
                   "slow for searching millions of documents.",
                   "Sentence-BERT trained BERT-style models to output one sentence vector where close = similar meaning.")
    key_takeaways([
        "BERT gives each word a vector that depends on the whole sentence (attention).",
        "Same word, different context → different vectors.",
        "Great at understanding, but not built for fast sentence-to-sentence search.",
    ])


# ---------------------------------------------------------------------------
# 4. Sentence-BERT
# ---------------------------------------------------------------------------

SBERT_SENTENCES = [
    "How do I reset my password?",
    "I forgot my login details",
    "What time does the shop open?",
    "Are you open on Sundays?",
    "My card payment was declined",
    "Why was my payment rejected?",
]


def show_sbert() -> None:
    st.markdown("### 4️⃣ Sentence embeddings — Sentence-BERT (2019)")
    plain_english(
        "Train a BERT-style model so that it outputs **one vector per sentence** and sentences with the **same "
        "meaning land close together** — even with no words in common. This is what modern semantic search and RAG "
        "are built on, and it's the family of the **all-MiniLM-L6-v2** model used throughout this app.",
        analogy="A librarian who files every question by its *meaning*, so *'reset my password'* and *'forgot my "
                "login'* end up on the same shelf.",
    )

    _section("⚙️ How it works, step by step")
    st.markdown("""
1. Start from a BERT-style model.
2. **Pool** its token vectors into one sentence vector (usually the average).
3. **Train with pairs:** paraphrases / question–answer pairs should be close, unrelated pairs far apart
   (a *siamese* or *bi-encoder* set-up — both sentences go through the same model separately).
4. At search time each document is embedded **once**, stored, and compared with the query by cosine — very fast.
""")

    _section("🌍 Worked example — bi-encoder vs cross-encoder")
    st.markdown("""
| | Bi-encoder (Sentence-BERT) | Cross-encoder (plain BERT on a pair) |
|---|---|---|
| How | Embed query and documents **separately**, compare vectors | Feed query + document **together**, get one score |
| 1M documents | Embed docs once; each query = 1 model call + fast vector search | 1M model calls **per query** |
| Accuracy | Very good | Better |
| Used for | **Retrieval** (finding candidates) | **Re-ranking** the top 20–100 |
""")

    _section("🧪 Live demo — a real similarity matrix")
    st.caption("Six questions in three pairs of paraphrases. Pairs share almost no words.")
    if st.button("Embed with MiniLM and compare", key="emb4_run"):
        try:
            V = _encode(SBERT_SENTENCES)
            _heatmap(V @ V.T, SBERT_SENTENCES, "Cosine similarity (all-MiniLM-L6-v2)")
            st.info("Look for the bright 2×2 blocks along the diagonal: each paraphrase pair scores far higher than "
                    "unrelated questions.")
        except Exception as e:
            st.warning(f"Couldn't load the model here: {e}")

    _section("💻 Code")
    st.code(SBERT_CODE, language="python")

    _still_missing("Good models were mostly English-only, you had to host them yourself, and choosing one needed ML "
                   "know-how — most product teams couldn't adopt them easily.",
                   "API embeddings (OpenAI ada-002, 2022) and strong open models made embeddings available to everyone.")
    key_takeaways([
        "Sentence-BERT = one vector per sentence, trained so similar meaning = close vectors.",
        "Bi-encoders are fast for retrieval; cross-encoders are slower but more accurate for re-ranking.",
        "This app's MiniLM model (384 numbers) comes from this family.",
    ])


# ---------------------------------------------------------------------------
# 5. APIs and open models
# ---------------------------------------------------------------------------

PRICES = {  # USD per 1M input tokens, public list prices (check current pricing)
    "OpenAI text-embedding-3-small": 0.02,
    "OpenAI text-embedding-3-large": 0.13,
    "OpenAI text-embedding-ada-002 (legacy)": 0.10,
    "Open model on your own hardware": 0.0,
}


def show_apis() -> None:
    st.markdown("### 5️⃣ Embeddings for everyone — APIs and open models (2022–2024)")
    plain_english(
        "In December 2022 OpenAI's **text-embedding-ada-002** made good embeddings **one cheap API call** — no model "
        "to host. Within months, free open models (**E5, BGE, GTE**) matched it on the MTEB leaderboard. In 2024 "
        "**text-embedding-3** added *Matryoshka* vectors you can shorten. Embeddings stopped being a research topic and "
        "became a utility — and the RAG boom began.",
        analogy="Electricity from the grid (API) vs your own solar panels (open model): the grid is instant and "
                "simple; solar is free to run and stays under your control, but you install and maintain it.",
    )

    _section("⚙️ How to choose: API vs open model")
    st.markdown("""
| | Paid API (OpenAI, Cohere, Voyage, Google) | Open model (BGE, E5, GTE, Qwen3, MiniLM) |
|---|---|---|
| Setup | An API key | Download a model, run it on CPU/GPU |
| Cost | Per token | Your hardware / cloud time |
| Data privacy | Text is sent to the provider | Never leaves your machine |
| Quality | Strong | Equal or better on many benchmarks |
| Lock-in | Provider can retire a model → you re-embed | You keep the model forever |
""")

    _section("🌍 Worked example — what does embedding a document collection cost?")
    c1, c2, c3 = st.columns(3)
    docs = c1.number_input("Documents", 1, 100_000_000, 100_000, step=10_000, key="emb5_docs")
    tokens = c2.number_input("Average tokens per document", 10, 100_000, 800, step=100, key="emb5_tok",
                             help="Roughly ¾ of a word per token: 800 tokens ≈ 600 words ≈ 1–2 pages.")
    reembeds = c3.number_input("Times you re-embed per year", 1, 52, 2, key="emb5_re",
                               help="Every model change or chunking change means embedding everything again.")
    total_tokens = docs * tokens
    rows = [{"model": m, "price per 1M tokens ($)": p,
             "one full embed ($)": round(total_tokens / 1e6 * p, 2),
             "per year ($)": round(total_tokens / 1e6 * p * reembeds, 2)} for m, p in PRICES.items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(f"{total_tokens:,} tokens per full embed. Real arithmetic on public list prices (check current "
               "pricing); query embeddings and your own hosting costs are not included.")
    st.info("Embedding is usually **cheap** compared with LLM answer generation. The bigger costs are re-embedding "
            "after model changes and the RAM to store the vectors.")

    _section("💻 Code")
    st.code(API_CODE, language="python")

    _still_missing("Text only. Charts, scanned pages, slides and photos were still invisible to search, and "
                   "multilingual quality lagged behind English.",
                   "Multimodal and LLM-based embedders (2024–2026).")
    key_takeaways([
        "APIs made embeddings a one-line call; open models made them free and private.",
        "Choose on quality **on your data**, privacy, cost and lock-in — not hype.",
        "Changing the model always means re-embedding the whole collection.",
    ])


# ---------------------------------------------------------------------------
# 6. Multimodal and LLM-based
# ---------------------------------------------------------------------------

def show_modern() -> None:
    st.markdown("### 6️⃣ Multimodal and LLM-based embedders (2024–2026)")
    plain_english(
        "Three big changes: (1) **LLM-based embedders** — models built from LLMs such as Qwen3 top the leaderboards; "
        "(2) **multi-output models** like BGE-M3 give dense, sparse and multi-vector representations in one go; "
        "(3) **multimodal models** put text, images and PDF pages in the same space, so charts and scans become "
        "searchable.",
        analogy="Going from a librarian who only reads the text to one who also looks at the pictures, knows "
                "100 languages and keeps three kinds of index cards.",
    )

    _section("⚙️ What's different about these models")
    st.markdown("""
| Feature | What it means | Example models |
|---|---|---|
| **LLM backbone** | Start from an LLM instead of BERT → better understanding, longer inputs (8k–32k tokens) | Qwen3-Embedding, gte-Qwen, NV-Embed |
| **Instructions** | Tell the model the task: *"Given a question, find passages that answer it"* | Qwen3-Embedding, E5-instruct |
| **Multi-output** | One pass → dense + sparse + multi-vector | BGE-M3 |
| **Page images** | Embed a *screenshot* of a PDF page (multi-vector) | ColPali, ColQwen |
| **Any modality** | Text, image, PDF (some audio/video) in one space | Gemini Embedding 2 (2026), Voyage multimodal |
| **Small on-device** | Good quality in ~300M parameters, runs on a laptop/phone | EmbeddingGemma |
| **Mixture of experts** | Routes each input to a few specialised sub-networks → quality at lower cost | Voyage 4 (2026) |
""")

    _section("🌍 Worked example — choosing a model in 2026")
    need = st.selectbox("What matters most for your project?", [
        "Data must stay on our own servers",
        "Best quality, budget available",
        "Many languages",
        "PDFs full of charts, tables and scans",
        "Runs on a laptop or phone",
    ], key="emb6_need")
    advice = {
        "Data must stay on our own servers": "An **open model** you host: BGE / E5 for small and fast, **Qwen3-Embedding** for top quality.",
        "Best quality, budget available": "Shortlist the top of MTEB's *Retrieval* tab (API or open), then **test 2–3 on your own questions**.",
        "Many languages": "A multilingual model such as **BGE-M3**, multilingual-E5 or Qwen3-Embedding — *not* English-only MiniLM.",
        "PDFs full of charts, tables and scans": "Caption images into text first; if that's not enough, a **page-image model** (ColPali-style) or a **multimodal API**.",
        "Runs on a laptop or phone": "A small model such as **EmbeddingGemma** or MiniLM, ideally with Matryoshka shortening + int8.",
    }
    st.success(advice[need])
    simulated_note("These recommendations")

    _section("🧪 Re-embedding planner — the cost of switching")
    st.caption("A better model only helps after you re-embed everything. Real arithmetic with your numbers.")
    c1, c2 = st.columns(2)
    n = c1.number_input("Chunks in your collection", 1_000, 1_000_000_000, 2_000_000, step=100_000, key="emb6_n")
    rate = c2.number_input("Chunks embedded per second (measure yours)", 1, 100_000, 200, key="emb6_rate",
                           help="A CPU with MiniLM: ~100–500/s. A GPU with a large model: a few hundred to thousands/s.")
    hours = n / rate / 3600
    st.metric("Time to re-embed everything", f"{hours:,.1f} hours" if hours >= 1 else f"{hours * 60:,.0f} minutes")
    st.caption("Plus re-indexing time in the vector database — and you need both old and new collections "
               "side by side while you switch over.")

    _section("💻 Code")
    st.code(MODERN_CODE, language="python")
    st.caption("Not run here (~1.2 GB download).")

    _still_missing("Nothing is final: leaderboards change every few months and the 'best' model depends on your data.",
                   None)
    key_takeaways([
        "Modern embedders: LLM-based, instruction-aware, multilingual, multimodal, sometimes tiny.",
        "Read the model card — query instructions and max length matter.",
        "Switching models = re-embedding everything; plan it like a migration and test first.",
    ])


PAGES = {
    "1️⃣ Counting words — TF-IDF": show_tfidf,
    "2️⃣ Word vectors — word2vec, GloVe": show_word2vec,
    "3️⃣ Context — BERT": show_bert,
    "4️⃣ Sentence embeddings — Sentence-BERT": show_sbert,
    "5️⃣ Embeddings for everyone — APIs & open models": show_apis,
    "6️⃣ Multimodal & LLM-based embedders": show_modern,
}
