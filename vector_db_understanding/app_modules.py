import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math

from teaching_helpers import plain_english, key_takeaways, simulated_note

# Import query functions
from query_functions import show_knn_demo, show_range_queries, show_ann_demo, show_query_comparison, query_takeaways

# Import performance functions
from performance_functions import show_memory_optimization, show_computational_optimization, show_query_optimization, show_performance_monitoring, performance_takeaways

# Import technology and example functions
from technology_examples import (
    show_qdrant_details, show_pinecone_details, show_pgvector_details, show_chroma_details, show_technology_comparison,
    show_ecommerce_example, show_recommendation_example, show_document_example, show_image_example, show_usecase_comparison
)

def show_embedding_models():
    st.markdown('<h2 class="section-header">🧠 Embedding Models</h2>', unsafe_allow_html=True)

    plain_english(
        "An embedding model is a **translator from text to numbers**. It reads a sentence and outputs "
        "a fixed-length list of numbers (its vector). It was trained so that sentences with similar "
        "**meaning** get similar vectors — even with no words in common (\"cat on the mat\" ≈ "
        "\"feline on the rug\").",
        analogy="GPS coordinates for meaning. Every sentence gets a location; nearby locations "
        "mean similar ideas. The vector database is the map you search.",
    )
    st.markdown(
        "**Two families on this page:** *local* models you download and run yourself (BERT and its "
        "successors such as sentence-transformers, BGE, Qwen3-Embedding) and *API* models you call over "
        "the internet (OpenAI, Gemini, Voyage, Cohere). Start with **🔬 Try real embeddings** to see one work."
    )

    model_type = st.selectbox(
        "Choose an embedding model to explore:",
        ["🔬 Try real embeddings (live)", "BERT (768D)", "OpenAI Embeddings (1536D)", "Comparison", "When to Use Each"]
    )

    if model_type.startswith("🔬"):
        show_live_embeddings()
    elif model_type == "BERT (768D)":
        show_bert_details()
    elif model_type == "OpenAI Embeddings (1536D)":
        show_openai_details()
    elif model_type == "Comparison":
        show_model_comparison()
    elif model_type == "When to Use Each":
        show_model_selection_guide()

    _embedding_takeaways()

def show_live_embeddings():
    st.markdown("""
    ### 🔬 Try real embeddings — on your laptop, no API key

    This uses **`all-MiniLM-L6-v2`** (384 dimensions), the same model the 📦 Qdrant PDF lab uses.
    Edit the sentences, then look at the similarity grid: **higher = closer in meaning**.
    """)

    default = (
        "The cat sat on the mat\n"
        "A feline rested on the rug\n"
        "The dog ran in the park\n"
        "How do I reset my password?\n"
        "I forgot my login credentials"
    )
    text = st.text_area("One sentence per line (2–8 lines):", default, height=150, key="live_emb_text")
    sentences = [s.strip() for s in text.splitlines() if s.strip()][:8]
    if len(sentences) < 2:
        st.warning("Enter at least two sentences.")
        return

    try:
        with st.spinner("Embedding locally (first run downloads ~90 MB)…"):
            from qdrant_pdf_pipeline import embed_texts  # lazy: loads torch only when needed
            vectors, dim, model_name = embed_texts(sentences)
    except Exception as e:  # offline with no cached model, etc.
        st.error(f"Could not load the embedding model: {e}")
        return

    vecs = np.array(vectors)
    sims = vecs @ vecs.T  # vectors are normalized, so dot product == cosine similarity

    col1, col2 = st.columns([3, 2])
    with col1:
        labels = [s if len(s) <= 28 else s[:26] + "…" for s in sentences]
        fig = go.Figure(go.Heatmap(
            z=sims, x=labels, y=labels, zmin=0, zmax=1, colorscale="Blues",
            text=[[f"{v:.2f}" for v in row] for row in sims], texttemplate="%{text}",
        ))
        fig.update_layout(title="Cosine similarity between your sentences", height=460,
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.metric("Dimensions per sentence", dim)
        st.caption(f"Model: `{model_name}`")
        st.markdown("**First 8 numbers of sentence 1:**")
        st.code(", ".join(f"{v:+.3f}" for v in vectors[0][:8]) + ", …")
        n = len(sentences)
        pairs = [(sims[i, j], i, j) for i in range(n) for j in range(i + 1, n)]
        best = max(pairs)
        worst = min(pairs)
        st.success(f"Most similar pair ({best[0]:.2f}):\n\n“{sentences[best[1]]}” ↔ “{sentences[best[2]]}”")
        st.warning(f"Least similar pair ({worst[0]:.2f}):\n\n“{sentences[worst[1]]}” ↔ “{sentences[worst[2]]}”")

    st.markdown("""
    **What to notice**
    - "The cat sat on the mat" and "A feline rested on the rug" share almost no words, yet score high — that's **semantic** similarity.
    - The two password sentences match each other, not the animal ones.
    - The diagonal is always 1.00 (every sentence is identical to itself).
    - Scores for unrelated sentences sit near 0–0.2, not at -1 — that's normal for this model.
    """)


def show_bert_details():
    st.markdown("""
    ### BERT (768D) - Context-Aware Transformer

    BERT (Bidirectional Encoder Representations from Transformers, Google 2018) is the model
    that started the modern embedding era. It understands each word using the words on
    **both sides** of it.

    **Key Features:**
    - **768 Dimensions**: the model's hidden size (12 attention heads × 64 values each)
    - **Bidirectional**: looks at the words *before and after* each word at the same time
    - **Pre-trained**: Already knows general language patterns
    - **Context-aware**: Understands "bank" (river) vs "bank" (financial)

    > 💡 Plain BERT is **not** trained to compare sentences — its raw vectors work poorly for search.
    > Models such as **sentence-transformers** (e.g. all-MiniLM-L6-v2, 384D), **BGE** and
    > **Qwen3-Embedding** are BERT-style models fine-tuned for similarity. When this page says
    > "BERT", read it as **"a model you run locally"**.
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🎮 BERT Embedding Process")
        
        text_input = st.text_input("Enter text to see BERT embedding:", "The cat sat on the mat")
        
        if text_input:
            # Simulate BERT embedding (simplified)
            st.markdown("**Step 1: Tokenization** *(simplified: split on spaces — real BERT splits rare words into pieces, e.g. \"embeddings\" → \"em\", \"##bed\", \"##ding\", \"##s\")*")
            tokens = text_input.split()
            st.write(f"Tokens: {tokens}")

            st.markdown("**Step 2: Add Special Tokens** — `[CLS]` marks the start, `[SEP]` the end")
            tokens_with_special = ["[CLS]"] + tokens + ["[SEP]"]
            st.write(f"With special tokens: {tokens_with_special}")

            st.markdown("**Step 3: Generate 768D Embedding** *(simulated random values — see 🔬 Try real embeddings for real ones)*")
            # Simulate embedding values
            embedding = np.random.randn(768) * 0.1
            st.write(f"Embedding shape: {embedding.shape}")
            st.write(f"Sample values: {embedding[:5]}")
            
            # Visualize embedding dimensions
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=embedding[:50],  # Show first 50 dimensions
                mode='lines+markers',
                name='BERT Embedding',
                line=dict(color='blue', width=2)
            ))
            fig.update_layout(
                title='BERT Embedding (First 50 Dimensions)',
                xaxis_title='Dimension',
                yaxis_title='Value'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### 📊 BERT Characteristics")
        
        # Performance metrics
        metrics = {
            "Dimensions": "768",
            "Model Size": "110M parameters",
            "Training Data": "Books + Wikipedia",
            "Context Window": "512 tokens",
            "Languages": "English (mBERT: 104)"
        }
        
        for metric, value in metrics.items():
            st.metric(metric, value)
        
        st.markdown("#### ✅ BERT Strengths")
        st.success("""
        - **Context Awareness**: Understands word meaning based on context
        - **Bidirectional**: Better understanding than unidirectional models
        - **Pre-trained**: Ready to use without training from scratch
        - **Fine-tunable**: Can be adapted for specific tasks
        """)
        
        st.markdown("#### ❌ BERT Limitations")
        st.warning("""
        - **Fixed Length**: All sentences become 768 dimensions
        - **Computational Cost**: Expensive to run
        - **Context Window**: Limited to 512 tokens
        - **Static**: Doesn't update with new information
        """)
        
        st.markdown("#### 🎯 Best Use Cases")
        st.info("""
        - Local development and testing
        - Privacy-sensitive applications
        - Domain-specific fine-tuning
        - Cost-sensitive projects
        """)

def show_openai_details():
    st.markdown("""
    ### OpenAI Embeddings (1536D) - Modern Language Understanding
    
    OpenAI's current embedding models are **text-embedding-3-small (1536D)** and
    **text-embedding-3-large (3072D)** (Jan 2024; they replaced ada-002, which was 1536D).
    Both support **Matryoshka-style shortening** via the `dimensions=` parameter
    (e.g. 3072 → 256) with only a small quality loss.

    > ⚠️ 2026 reality check: on public leaderboards (MTEB/MMTEB) OpenAI's models are now
    > mid-table. Open models (Qwen3-Embedding, EmbeddingGemma, BGE-M3) and Gemini
    > Embedding / Voyage / Cohere often score higher — always benchmark on YOUR documents.

    **Key Features:**
    - **1536 Dimensions** (3-small) / **3072** (3-large), shortenable
    - **Semantic Understanding**: Excellent at finding similar meanings
    - **Multilingual**: Works across many languages
    - **Optimized**: Specifically tuned for retrieval tasks
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🎮 OpenAI Embedding Process")
        
        text_input = st.text_input("Enter text for OpenAI embedding:", "Machine learning is fascinating", key="openai_input")
        
        if text_input:
            # SIMULATED values below — no API call is made on this page
            st.markdown("**Step 1: Send to OpenAI API** (openai>=1.0 SDK)")
            st.code(f"""
from openai import OpenAI
client = OpenAI()
response = client.embeddings.create(
    input="{text_input}",
    model="text-embedding-3-small",   # or text-embedding-3-large
    # dimensions=512,                 # optional Matryoshka shortening
)
vector = response.data[0].embedding   # list[float], len 1536
            """, language="python")
            
            st.markdown("**Step 2: Extract 1536D Embedding** *(simulated random values for illustration)*")
            # Simulate embedding values
            embedding = np.random.randn(1536) * 0.1
            st.write(f"Embedding shape: {embedding.shape}")
            st.write(f"Sample values: {embedding[:5]}")
            
            # Visualize embedding dimensions
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=embedding[:50],  # Show first 50 dimensions
                mode='lines+markers',
                name='OpenAI Embedding',
                line=dict(color='green', width=2)
            ))
            fig.update_layout(
                title='OpenAI Embedding (First 50 Dimensions)',
                xaxis_title='Dimension',
                yaxis_title='Value'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### 📊 OpenAI Characteristics")
        
        # Performance metrics
        metrics = {
            "Dimensions": "1536",
            "Model Size": "Not disclosed",
            "Successor of": "ada-002 (2022)",
            "Context Window": "8191 tokens",
            "Languages": "100+ languages"
        }
        
        for metric, value in metrics.items():
            st.metric(metric, value)
        
        st.markdown("#### ✅ OpenAI Strengths")
        st.success("""
        - **Semantic Understanding**: Excellent at finding similar meanings
        - **Multilingual**: Works across many languages
        - **Optimized**: Specifically tuned for retrieval tasks
        - **Consistent**: Produces stable, reliable embeddings
        """)
        
        st.markdown("#### ❌ OpenAI Limitations")
        st.warning("""
        - **API Dependency**: Requires internet connection
        - **Cost**: Pay per API call
        - **Privacy**: Text sent to external service
        - **Rate Limits**: Limited requests per minute
        """)
        
        st.markdown("#### 🎯 Best Use Cases")
        st.info("""
        - Production search systems
        - Multilingual applications
        - Best semantic understanding
        - Cloud-based applications
        """)

def show_model_comparison():
    st.markdown("### 📊 BERT vs OpenAI Embeddings Comparison")
    
    # Create comparison table
    comparison_data = {
        "Feature": ["Dimensions", "Model Size", "API Required", "Cost", "Privacy", "Context Window", "Best For"],
        "BERT": ["768", "110M params", "No", "Free (local)", "Local processing", "512 tokens", "Development"],
        "OpenAI": ["1536 / 3072", "Not disclosed", "Yes", "Pay per use", "External service", "8191 tokens", "Production"]
    }
    
    df = pd.DataFrame(comparison_data)
    st.table(df)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🎯 Performance Comparison")
        
        # Simulate similarity scores for same documents
        documents = ["The cat sat on the mat", "A feline rested on the rug", "The dog ran in the park"]
        
        st.markdown("**Similarity to \"The cat sat on the mat\"** *(illustrative numbers)*:")

        # Illustrative only — not measured
        bert_similarities = [1.0, 0.85, 0.23]
        openai_similarities = [1.0, 0.92, 0.18]

        for i, doc in enumerate(documents):
            st.write(f"**{doc}**")
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Local model", f"{bert_similarities[i]:.2f}")
            with col_b:
                st.metric("OpenAI", f"{openai_similarities[i]:.2f}")

        st.info(
            "💡 What matters is the **ranking** (the feline sentence beats the dog sentence), not the raw "
            "score — each model has its own score range, so 0.85 from one isn't \"worse\" than 0.92 from another. "
            "See 🔬 Try real embeddings for measured numbers."
        )
    
    with col2:
        st.markdown("#### 💾 Memory Usage Comparison")
        
        dimensions = st.slider("Vector dimensions:", 100, 2000, 768)
        num_vectors = st.slider("Number of vectors:", 1000, 1000000, 100000)
        
        bert_memory = dimensions * num_vectors * 4  # 32-bit float
        openai_memory = 1536 * num_vectors * 4      # text-embedding-3-small default (can be shortened with dimensions=)
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("BERT Storage", f"{bert_memory / (1024**2):.1f} MB")
        with col_b:
            st.metric("OpenAI Storage", f"{openai_memory / (1024**2):.1f} MB")
        
        if bert_memory < openai_memory:
            st.success(f"💡 BERT saves {((openai_memory - bert_memory) / openai_memory * 100):.1f}% storage!")
        else:
            st.warning("OpenAI uses more storage due to higher dimensions")

def show_model_selection_guide():
    st.markdown("### 🎯 When to Use Each Model")
    st.caption(
        "\"BERT\" below means **a model you run yourself** (sentence-transformers, BGE, Qwen3-Embedding…); "
        "\"OpenAI\" means **a hosted embedding API**. In 2026 the best open models match or beat the APIs on "
        "public benchmarks — the real trade-off is **convenience vs control/cost**, so test on your own data."
    )

    use_case = st.selectbox(
        "Select your use case:",
        [
            "Local Development",
            "Production Search System", 
            "Multilingual Application",
            "Privacy-Sensitive Project",
            "High-Volume Processing",
            "Best Accuracy Needed",
            "Cost-Sensitive Project"
        ]
    )
    
    if use_case == "Local Development":
        st.success("""
        **Recommended: BERT**
        
        ✅ **Why BERT:**
        - No API costs during development
        - Can run offline
        - Easy to test and iterate
        - Good for prototyping
        
        ❌ **Why not OpenAI:**
        - API costs add up during development
        - Requires internet connection
        - Rate limits can slow development
        """)
        
    elif use_case == "Production Search System":
        st.success("""
        **Recommended: OpenAI**
        
        ✅ **Why OpenAI:**
        - Better semantic understanding
        - Optimized for search tasks
        - Consistent, reliable embeddings
        - Handles complex queries well
        
        ❌ **Why not BERT:**
        - May need fine-tuning for optimal performance
        - Lower semantic accuracy
        - Requires more computational resources
        """)
        
    elif use_case == "Multilingual Application":
        st.success("""
        **Recommended: OpenAI**
        
        ✅ **Why OpenAI:**
        - Better multilingual support
        - Consistent across languages
        - Handles code-switching well
        - Pre-trained on diverse data
        
        ❌ **Why not BERT:**
        - May need language-specific models
        - Varying quality across languages
        - More complex setup for multilingual
        """)
        
    elif use_case == "Privacy-Sensitive Project":
        st.success("""
        **Recommended: BERT**
        
        ✅ **Why BERT:**
        - Data stays local
        - No external API calls
        - Full control over processing
        - Compliance with data regulations
        
        ❌ **Why not OpenAI:**
        - Text sent to external service
        - Potential privacy concerns
        - Data leaves your control
        """)
        
    elif use_case == "High-Volume Processing":
        st.success("""
        **Recommended: BERT**
        
        ✅ **Why BERT:**
        - Lower cost per embedding
        - No API rate limits
        - Can batch process efficiently
        - Predictable costs
        
        ❌ **Why not OpenAI:**
        - API costs scale with volume
        - Rate limits may slow processing
        - Unpredictable costs at scale
        """)
        
    elif use_case == "Best Accuracy Needed":
        st.success("""
        **Recommended: Benchmark 2–3 candidates on your own documents**

        ✅ **How:**
        - Write ~50 real questions with the passage that should answer each
        - Embed with each candidate (e.g. a large open model and one API model)
        - Pick the one that puts the right passage in the top 5 most often (**recall@5**)

        ⚠️ **Why not just pick the leaderboard winner:**
        - Public leaderboards (MTEB) use generic data, not yours
        - Open models (Qwen3-Embedding, BGE-M3) and APIs (Gemini, Voyage, Cohere, OpenAI) trade places by domain and language
        """)
        
    elif use_case == "Cost-Sensitive Project":
        st.success("""
        **Recommended: BERT**
        
        ✅ **Why BERT:**
        - Free to run locally
        - No per-request costs
        - Predictable infrastructure costs
        - Good ROI for many use cases
        
        ❌ **Why not OpenAI:**
        - Pay per API call
        - Costs can add up quickly
        - Unpredictable monthly bills
        """)
    
    # Decision matrix
    st.markdown("### 📋 Quick Decision Matrix")
    
    decision_data = {
        "Factor": ["Local Processing", "Best Accuracy", "Multilingual", "Privacy", "Cost at scale", "Zero setup"],
        "Local model": ["✅", "⚠️ depends on model", "⚠️ pick a multilingual one", "✅", "✅", "❌"],
        "Embedding API": ["❌", "⚠️ depends on model", "✅", "❌", "❌", "✅"]
    }

    df = pd.DataFrame(decision_data)
    st.table(df)


def _embedding_takeaways():
    key_takeaways([
        "An embedding model turns text into a fixed-length vector; similar meaning → nearby vectors.",
        "You must embed documents **and** queries with the **same model** — vectors from different models can't be compared.",
        "Changing model later means re-embedding everything, so choose deliberately.",
        "Local = private and free per call; API = no setup. Quality depends on the specific model, so benchmark.",
    ])

def show_index_types():
    st.markdown('<h2 class="section-header">🏗️ Index Types</h2>', unsafe_allow_html=True)

    plain_english(
        "Without an index, a search compares your query with **every** stored vector — fine for "
        "10,000 vectors, too slow for 100 million. An **index** is a pre-built shortcut that checks only "
        "a small, promising fraction. The price: it can occasionally miss a true best match. That's why "
        "these are called **approximate** nearest neighbour (ANN) indexes.",
        analogy="Finding a house: instead of knocking on every door in the country, you take the motorway "
        "to the right city, then main roads to the right street, then walk (that's HNSW).",
    )
    st.markdown(
        "**Key word — recall:** the share of the *true* top results the index actually returns. "
        "Recall 0.95 = it found 95 of the real top-100. Index tuning is always speed vs recall."
    )

    index_type = st.selectbox(
        "Choose an index type to explore:",
        ["HNSW (Hierarchical Navigable Small World)", "LSH (Locality-Sensitive Hashing)", 
         "Product Quantization", "Comparison & Selection Guide"]
    )
    
    if "HNSW" in index_type:
        show_hnsw_details()
    elif "LSH" in index_type:
        show_lsh_details()
    elif "Product Quantization" in index_type:
        show_pq_details()
    elif "Comparison" in index_type:
        show_index_comparison()

    _index_takeaways()

def show_hnsw_details():
    st.markdown("""
    ### HNSW - Hierarchical Navigable Small World
    
    HNSW builds a **graph**: every vector is linked to a few of its nearest neighbours.
    It stacks several layers of these graphs, each sparser than the one below.

    **How it works:**
    - **Level 0 (Dense)**: every vector, each linked to its closest neighbours (local streets)
    - **Level 1 (Medium)**: a random subset with longer links (main roads)
    - **Level 2 (Sparse)**: a handful of vectors with very long links (motorways)

    **How a search runs:** start at the top level, hop to whichever neighbour is closest to the
    query, drop down a level when no hop gets closer, and repeat until level 0. You visit a few
    hundred vectors instead of millions.
    """)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 🎮 Interactive HNSW Visualization")

        num_vectors = st.slider("Number of vectors:", 10, 100, 30)

        # Generate random 2D points (2D so we can draw it; real vectors have hundreds of dims)
        rng = np.random.default_rng(42)
        points = rng.random((num_vectors, 2))
        level1_idx = rng.choice(num_vectors, max(3, num_vectors // 3), replace=False)
        level2_idx = rng.choice(level1_idx, max(2, len(level1_idx) // 3), replace=False)

        def knn_edges(idx, k):
            """Line segments linking each point in `idx` to its k nearest neighbours in `idx`."""
            pts = points[idx]
            d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
            xs, ys = [], []
            for i in range(len(idx)):
                for j in np.argsort(d[i])[1:k + 1]:
                    xs += [pts[i, 0], pts[j, 0], None]
                    ys += [pts[i, 1], pts[j, 1], None]
            return xs, ys

        level_to_show = st.radio("Show level:", ["All", "Level 0", "Level 1", "Level 2"],
                                 horizontal=True, key="hnsw_level")
        fig = go.Figure()
        layers = [
            ("Level 0 (Dense)", np.arange(num_vectors), 3, "royalblue", 1, 7),
            ("Level 1 (Medium)", level1_idx, 2, "green", 2, 10),
            ("Level 2 (Sparse)", level2_idx, 1, "red", 3, 14),
        ]
        for i, (name, idx, k, color, width, size) in enumerate(layers):
            if level_to_show not in ("All", f"Level {i}"):
                continue
            ex, ey = knn_edges(idx, min(k, len(idx) - 1))
            fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=color, width=width),
                                     name=f"{name} links", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=points[idx, 0], y=points[idx, 1], mode="markers",
                                     marker=dict(size=size, color=color), name=f"{name} nodes"))

        fig.update_layout(
            title='HNSW layers: each node links to its nearest neighbours',
            xaxis_title='Dimension 1',
            yaxis_title='Dimension 2',
            height=500
        )

        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"{num_vectors} vectors on level 0, {len(level1_idx)} on level 1, {len(level2_idx)} on level 2. "
            "Switch between levels to see the graph get sparser — and the links get longer — as you go up."
        )

    with col2:
        st.markdown("#### 📊 HNSW Characteristics")

        metrics = {
            "Search Complexity": "≈ O(log n)",
            "Construction Time": "O(n log n)",
            "Memory Usage": "High (vectors + graph links)",
            "Accuracy": "Very High (recall 0.95–0.99)",
            "Update Speed": "Inserts OK; deletes costly",
            "Best For": "Default choice for most apps"
        }
        
        for metric, value in metrics.items():
            st.metric(metric, value)
        
        st.markdown("#### ✅ HNSW Strengths")
        st.success("""
        - **Excellent Performance**: Very fast search in high dimensions
        - **High Accuracy**: Finds very similar vectors
        - **Production Ready**: Used in many production systems
        - **Scalable**: Works well with millions of vectors
        """)
        
        st.markdown("#### ❌ HNSW Limitations")
        st.warning("""
        - **Memory Intensive**: the graph links add memory on top of the vectors
        - **Build Time**: indexing millions of vectors takes minutes to hours
        - **Deletes**: removed vectors leave holes; the graph needs periodic cleanup
        - **Parameters**: `m` (links per node), `ef_construct`, `ef` (search breadth) trade speed vs recall
        """)
        
        st.markdown("#### 🎯 Best Use Cases")
        st.info("""
        - Production similarity search
        - High-dimensional embeddings
        - When accuracy is critical
        - Large-scale applications
        """)

def show_lsh_details():
    st.markdown("""
    ### LSH - Locality-Sensitive Hashing
    
    LSH puts similar vectors into the same "buckets" using special hash functions.
    Think of it like a smart filing system where similar documents go in the same folder.

    **How it works (random-hyperplane LSH, the classic version for cosine):**
    - Draw a few random flat "walls" (hyperplanes) through the space
    - For each wall, ask: is the vector on the **left (0)** or the **right (1)**?
    - The answers form a short code like `01` — that code is the bucket
    - Vectors pointing in similar directions usually land on the same side of every wall → same bucket
    - At search time, hash the query and only compare it with vectors in its bucket
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🎮 Interactive LSH Demonstration")
        
        # Create sample vectors
        vectors = [
            [0.8, 0.6, 0.1],  # Movie: Action + Comedy
            [0.7, 0.5, 0.2],  # Similar movie
            [0.1, 0.2, 0.9],  # Movie: Romance
            [0.2, 0.1, 0.8],  # Similar romance movie
            [0.9, 0.1, 0.1],  # Movie: Pure action
        ]
        
        vector_names = ["Action-Comedy 1", "Action-Comedy 2", "Romance 1", "Romance 2", "Pure Action"]

        n_planes = st.slider("Number of random hyperplanes (bits per bucket code):", 1, 3, 2, key="lsh_planes")
        seed = st.number_input("Random seed (change it to draw different walls):", 0, 99, 0, key="lsh_seed")

        # Random-hyperplane LSH: bit = which side of each random plane the (centred) vector falls on
        V = np.array(vectors)
        centred = V - V.mean(axis=0)  # centre first so the planes through the origin can split the data
        planes = np.random.default_rng(int(seed)).normal(size=(n_planes, 3))
        bits = (centred @ planes.T > 0).astype(int)
        hashes = ["".join(map(str, row)) for row in bits]

        # Create visualization
        fig = go.Figure()

        palette = ['red', 'green', 'blue', 'orange', 'purple', 'brown', 'pink', 'gray']
        for vector, name, hash_val in zip(vectors, vector_names, hashes):
            fig.add_trace(go.Scatter3d(
                x=[vector[0]],
                y=[vector[1]],
                z=[vector[2]],
                mode='markers+text',
                marker=dict(size=10, color=palette[int(hash_val, 2) % len(palette)]),
                text=[name],
                textposition="top center",
                name=f"Bucket {hash_val}"
            ))
        
        fig.update_layout(
            scene=dict(
                xaxis_title="Action",
                yaxis_title="Comedy", 
                zaxis_title="Romance"
            ),
            title="LSH Bucket Assignment"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Show bucket contents
        st.markdown("#### 🪣 Bucket Contents")
        buckets = {}
        for vector, name, hash_val in zip(vectors, vector_names, hashes):
            if hash_val not in buckets:
                buckets[hash_val] = []
            buckets[hash_val].append(name)
        
        for bucket_id, movies in sorted(buckets.items()):
            st.write(f"**Bucket `{bucket_id}`**: {', '.join(movies)}")
        st.caption(
            "Try: **1 hyperplane** → only 2 buckets, so unlike movies get lumped together. "
            "**3 hyperplanes** → more buckets, but similar movies sometimes get split apart. "
            "Change the seed to see that LSH is random — real systems use several hash tables and merge the results."
        )
    
    with col2:
        st.markdown("#### 📊 LSH Characteristics")
        
        metrics = {
            "Search Complexity": "O(1) average",
            "Construction Time": "O(n)",
            "Memory Usage": "Low",
            "Accuracy": "Good (approximate)",
            "Update Speed": "Fast",
            "Best For": "High-dimensional data"
        }
        
        for metric, value in metrics.items():
            st.metric(metric, value)
        
        st.markdown("#### ✅ LSH Strengths")
        st.success("""
        - **Very Fast**: O(1) average search time
        - **Memory Efficient**: Low memory usage
        - **Scalable**: Works with huge datasets
        - **Fast Updates**: Easy to add new vectors
        """)
        
        st.markdown("#### ❌ LSH Limitations")
        st.warning("""
        - **Approximate**: May miss some similar vectors
        - **Parameter Sensitive**: Requires careful tuning
        - **Hash Collisions**: Different vectors may hash to same bucket
        - **Quality Trade-off**: Speed vs accuracy balance
        - **Rarely the default today**: for dense text embeddings, HNSW usually gives better recall for the same speed
        """)

        st.markdown("#### 🎯 Best Use Cases")
        st.info("""
        - Large-scale near-duplicate detection (e.g. MinHash for documents)
        - When approximate results are OK
        - Streaming data where vectors arrive constantly
        - Memory-constrained environments
        """)

def show_pq_details():
    st.markdown("""
    ### Product Quantization - The Compression Approach
    
    Product Quantization compresses vectors into short codes by splitting them into 
    sub-vectors and replacing each with a code. Think of it like using ZIP codes 
    instead of full addresses.
    
    **How it works:**
    - Split vector into sub-vectors
    - Create codebook for each sub-vector
    - Replace sub-vectors with codes
    - Store only the codes
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🎮 Interactive PQ Demonstration")
        
        raw = st.text_input("Original 8-number vector (edit me):", "0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8",
                            key="pq_vector")
        try:
            original_vector = [float(x) for x in raw.split(",")]
            assert len(original_vector) == 8
        except (ValueError, AssertionError):
            st.warning("Please enter exactly 8 comma-separated numbers — using the default.")
            original_vector = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

        # Split into sub-vectors
        sub_vectors = [original_vector[:4], original_vector[4:]]

        # Codebooks: 4 "typical" sub-vectors per half. Real PQ learns these with k-means
        # (usually 256 per sub-space, so each code fits in 1 byte).
        codebooks = [
            np.array([[0.0, 0.1, 0.1, 0.2], [0.1, 0.2, 0.3, 0.3], [0.5, 0.5, 0.5, 0.5], [0.9, 0.8, 0.7, 0.6]]),
            np.array([[0.1, 0.1, 0.1, 0.1], [0.4, 0.4, 0.5, 0.5], [0.5, 0.6, 0.7, 0.9], [0.9, 0.9, 0.9, 0.9]]),
        ]
        with st.expander("📖 See the codebooks (the 'dictionary' of typical sub-vectors)"):
            for s, cb in enumerate(codebooks, 1):
                st.markdown(f"**Codebook {s}**")
                st.table(pd.DataFrame(cb, index=[f"code {i}" for i in range(4)],
                                      columns=[f"d{4 * (s - 1) + j + 1}" for j in range(4)]))

        codes, recon = [], []
        for s, (sub, cb) in enumerate(zip(sub_vectors, codebooks), 1):
            dists = np.linalg.norm(cb - np.array(sub), axis=1)
            code = int(np.argmin(dists))
            codes.append(code)
            recon.extend(cb[code].tolist())
            st.markdown(f"**Sub-vector {s}** `{sub}` → nearest codebook entry is **code {code}** "
                        f"`{cb[code].tolist()}` (gap {dists[code]:.3f})")

        st.markdown(f"**Stored PQ code**: `{codes}` — two small integers instead of eight floats")
        err = float(np.linalg.norm(np.array(original_vector) - np.array(recon)))

        # Show compression
        original_size = len(original_vector) * 4  # 32-bit floats
        pq_size = len(codes) * 1  # 1 byte per code

        st.markdown("#### 💾 Compression Results")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Original Size", f"{original_size} bytes")
        with col_b:
            st.metric("PQ Size", f"{pq_size} bytes")
        with col_c:
            st.metric("Reconstruction error", f"{err:.3f}")

        compression_ratio = (original_size - pq_size) / original_size * 100
        st.success(f"💡 Compression saves {compression_ratio:.1f}% storage!")

        # Visualization: original vs what we can rebuild from the codes
        fig = go.Figure()
        dims = [f'Dim {i+1}' for i in range(len(original_vector))]
        fig.add_trace(go.Bar(name='Original', x=dims, y=original_vector, marker_color='blue'))
        fig.add_trace(go.Bar(name='Rebuilt from PQ codes', x=dims, y=recon, marker_color='orange'))

        fig.update_layout(
            title='Original vs reconstructed vector',
            xaxis_title='Dimension',
            yaxis_title='Value',
            barmode='group',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)
        st.caption("Try a vector unlike any codebook entry (e.g. `0.9, 0.1, 0.9, 0.1, …`) — the error jumps. "
                   "That lost detail is the accuracy PQ trades for size.")
    
    with col2:
        st.markdown("#### 📊 PQ Characteristics")
        
        metrics = {
            "Search Complexity": "O(n) over tiny codes (fast)",
            "Construction Time": "O(n) + k-means training",
            "Memory Usage": "Very Low",
            "Accuracy": "Good (with some loss)",
            "Update Speed": "Medium",
            "Best For": "Large datasets"
        }
        
        for metric, value in metrics.items():
            st.metric(metric, value)
        
        st.markdown("#### ✅ PQ Strengths")
        st.success("""
        - **Massive Compression**: 75-90% storage savings
        - **Fast Distance**: Quick distance calculations
        - **Scalable**: Works with huge datasets
        - **Memory Efficient**: Very low memory usage
        """)
        
        st.markdown("#### ❌ PQ Limitations")
        st.warning("""
        - **Accuracy Loss**: Some precision is lost
        - **Complex Setup**: Requires careful parameter tuning
        - **Codebook Size**: Must choose appropriate codebook size
        - **Reconstruction**: Cannot perfectly reconstruct original
        """)
        
        st.markdown("#### 🎯 Best Use Cases")
        st.info("""
        - Large-scale datasets with memory constraints
        - When some accuracy loss is acceptable
        - Mobile and embedded applications
        - Cost-sensitive deployments
        """)

def show_index_comparison():
    st.markdown("### 📊 Index Type Comparison")
    
    # Comparison table
    comparison_data = {
        "Index Type": ["HNSW", "LSH", "Product Quantization", "KD-Tree"],
        "Search Speed": ["Very Fast", "Very Fast", "Fast", "Medium"],
        "Memory Usage": ["High", "Low", "Very Low", "Medium"],
        "Accuracy": ["Very High", "Good", "Good", "High"],
        "Construction": ["Slow", "Fast", "Medium", "Medium"],
        "Updates": ["Slow", "Fast", "Medium", "Slow"],
        "Best For": ["Production", "Large scale", "Memory constrained", "Low dimensions"]
    }
    
    df = pd.DataFrame(comparison_data)
    st.table(df)

    st.info("""
    **🧭 What real vector databases do (2026):**
    - **HNSW is the default** in Qdrant, Weaviate, Milvus, pgvector, Elasticsearch/OpenSearch and Chroma.
    - **Compression is layered on top**, not used instead: HNSW + scalar (int8), binary, or product quantization,
      then the top hits are **re-scored** with full-precision vectors.
    - **IVF** (inverted file: cluster the vectors, search only the nearest clusters) is the other common family,
      often combined with PQ (FAISS `IVF-PQ`).
    - **KD-trees** only work well below ~20 dimensions — not for text embeddings (384+).
    - **LSH** is mostly used for near-duplicate detection rather than embedding search.
    """)

    st.markdown("### 🎯 Selection Guide")
    
    use_case = st.selectbox(
        "What's your primary concern?",
        ["Best Accuracy", "Fastest Speed", "Lowest Memory", "Easiest to Use", "Large Dataset"]
    )
    
    if use_case == "Best Accuracy":
        st.success("**Recommended: HNSW** (raise `ef` for higher recall) — or exact search if you have < ~50k vectors")
    elif use_case == "Fastest Speed":
        st.success("**Recommended: HNSW + quantization** — compressed vectors in RAM, re-score the top hits")
    elif use_case == "Lowest Memory":
        st.success("**Recommended: Product or binary quantization** (alone, or on top of HNSW/IVF) — massive memory savings")
    elif use_case == "Easiest to Use":
        st.success("**Recommended: your database's default (HNSW)** — works well out of the box; tune later")
    elif use_case == "Large Dataset":
        st.success("**Recommended: HNSW + quantization, or IVF-PQ** for billions of vectors on limited RAM")


def _index_takeaways():
    key_takeaways([
        "An index is a shortcut: search a small, promising part of the data instead of all of it.",
        "**Recall** measures how many true best matches the shortcut still finds.",
        "HNSW (layered neighbour graph) is the default almost everywhere.",
        "Quantization/PQ shrinks vectors; it's usually combined with HNSW, not chosen instead of it.",
    ])

# Query Types Module
def show_query_types():
    st.markdown('<h2 class="section-header">🔍 Query Types</h2>', unsafe_allow_html=True)

    plain_english(
        "There are two basic questions you can ask a vector database: **\"give me the top K closest\"** "
        "(KNN) or **\"give me everything closer than X\"** (range). Either can be answered **exactly** "
        "(check every vector — slow at scale) or **approximately** with an index (ANN — what production systems do).",
        analogy="KNN = \"show me the 5 nearest coffee shops\". Range = \"show me every coffee shop within 1 km\" "
        "(could be 0, could be 40). ANN = asking a local who *probably* knows the 5 nearest, instantly.",
    )
    
    query_type = st.selectbox(
        "Choose a query type to explore:",
        ["K-Nearest Neighbors (KNN)", "Range Queries", "Approximate Nearest Neighbors (ANN)", "Query Comparison"]
    )
    
    if "KNN" in query_type:
        show_knn_demo()
    elif "Range" in query_type:
        show_range_queries()
    elif "ANN" in query_type:
        show_ann_demo()
    elif "Comparison" in query_type:
        show_query_comparison()

    query_takeaways()

def show_performance_optimization():
    st.markdown('<h2 class="section-header">⚡ Performance Optimization</h2>', unsafe_allow_html=True)

    plain_english(
        "Vector search has three costs: **memory** (vectors must fit in RAM to be fast), **compute** "
        "(one multiply per dimension per comparison) and **query work** (how many vectors each search touches). "
        "Most real-world wins come from **quantization** (smaller numbers) and **a good index** (fewer comparisons).",
    )
    
    optimization_type = st.selectbox(
        "Choose an optimization area:",
        ["Memory Optimization", "Computational Optimization", "Query Optimization", "Performance Monitoring"]
    )
    
    if "Memory" in optimization_type:
        show_memory_optimization()
    elif "Computational" in optimization_type:
        show_computational_optimization()
    elif "Query" in optimization_type:
        show_query_optimization()
    elif "Monitoring" in optimization_type:
        show_performance_monitoring()

    performance_takeaways()

def show_popular_technologies():
    st.markdown('<h2 class="section-header">🌐 Popular Technologies</h2>', unsafe_allow_html=True)

    plain_english(
        "All of these store vectors and find the nearest ones — they differ in **where they run** and "
        "**what else they do**. Qdrant and Chroma are open-source (run yourself, or use their cloud), "
        "Pinecone is managed-only (no servers to run, pay per use), and pgvector adds vector search to the "
        "PostgreSQL database you may already have.",
    )
    st.markdown("""
    | If you… | Start with |
    |---|---|
    | are prototyping on a laptop | **Chroma** (pip install, runs in-process) |
    | already run PostgreSQL | **pgvector** (one extension, joins with your tables) |
    | want an open-source dedicated vector DB with strong filtering | **Qdrant** |
    | want zero servers to manage | **Pinecone** (or Qdrant/Chroma Cloud) |
    """)
    
    technology = st.selectbox(
        "Choose a vector database technology:",
        ["Qdrant", "Pinecone", "PG Vector", "Chroma", "Technology Comparison"]
    )
    
    if technology == "Qdrant":
        show_qdrant_details()
    elif technology == "Pinecone":
        show_pinecone_details()
    elif technology == "PG Vector":
        show_pgvector_details()
    elif technology == "Chroma":
        show_chroma_details()
    elif technology == "Technology Comparison":
        show_technology_comparison()

def show_real_world_examples():
    st.markdown('<h2 class="section-header">💼 Real-World Examples</h2>', unsafe_allow_html=True)

    plain_english(
        "Every example below is the same recipe: **turn items into vectors → store them → turn the user's "
        "input into a vector → return the nearest items**. Only the *items* change (products, movies, documents, images).",
    )
    st.caption(
        "The demo vectors here are **typed by hand** with only 5 readable dimensions so you can see why items match. "
        "Real embeddings have 384–3072 learned dimensions that aren't human-readable."
    )
    
    example_type = st.selectbox(
        "Choose a real-world example:",
        ["E-commerce Product Search", "Recommendation Systems", "Document Retrieval", "Image Similarity Search", "Use Case Comparison"]
    )
    
    if "E-commerce" in example_type:
        show_ecommerce_example()
    elif "Recommendation" in example_type:
        show_recommendation_example()
    elif "Document" in example_type:
        show_document_example()
    elif "Image" in example_type:
        show_image_example()
    elif "Comparison" in example_type:
        show_usecase_comparison()
