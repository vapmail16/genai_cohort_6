import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import random

# Import our custom modules
from app_modules import (
    show_embedding_models, show_index_types,
    show_query_types, show_performance_optimization,
    show_popular_technologies, show_real_world_examples
)
from qdrant_lab import show_qdrant_pdf_lab
from similarity_theory_page import show_similarity_math_theory
from vector_evolution_page import show_vector_evolution
from teaching_helpers import plain_english, key_takeaways

# Page configuration
st.set_page_config(
    page_title="Vector Databases Interactive Tutorial",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .section-header {
        font-size: 2rem;
        font-weight: bold;
        margin-top: 2rem;
        margin-bottom: 1rem;
        color: #2c3e50;
    }
    .metric-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3498db;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Navigation
def main():
    st.markdown('<h1 class="main-header">🔍 Vector Databases Interactive Tutorial</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("📚 Learning Modules")
    
    page = st.sidebar.selectbox(
        "Choose a module:",
        [
            "🏠 Home",
            "📐 Vector Fundamentals", 
            "🎯 Similarity Metrics",
            "📐 Similarity math (theory & examples)",
            "🧠 Embedding Models",
            "🏗️ Index Types",
            "🔍 Query Types",
            "⚡ Performance Optimization",
            "🌐 Popular Technologies",
            "💼 Real-World Examples",
            "📦 Qdrant PDF lab (live)",
            "🧭 Evolution & 2026 updates",
        ]
    )
    
    if page == "🏠 Home":
        show_home()
    elif page == "📐 Vector Fundamentals":
        show_vector_fundamentals()
    elif page == "🎯 Similarity Metrics":
        show_similarity_metrics()
    elif page == "📐 Similarity math (theory & examples)":
        show_similarity_math_theory()
    elif page == "🧠 Embedding Models":
        show_embedding_models()
    elif page == "🏗️ Index Types":
        show_index_types()
    elif page == "🔍 Query Types":
        show_query_types()
    elif page == "⚡ Performance Optimization":
        show_performance_optimization()
    elif page == "🌐 Popular Technologies":
        show_popular_technologies()
    elif page == "💼 Real-World Examples":
        show_real_world_examples()
    elif page == "📦 Qdrant PDF lab (live)":
        show_qdrant_pdf_lab()
    elif page == "🧭 Evolution & 2026 updates":
        show_vector_evolution()

def show_home():
    st.markdown("""
    ## Welcome to the Vector Databases Interactive Tutorial! 🚀
    
    This interactive application will help you understand vector databases through hands-on examples,
    visualizations, and practical demonstrations.
    """)

    plain_english(
        "A normal database finds rows that **match exactly** (`WHERE city = 'Paris'`). "
        "A **vector database** finds things that are **similar in meaning**. An AI model turns each "
        "piece of text (or image) into a list of numbers called a **vector**; texts with similar "
        "meaning get similar numbers. The vector database stores those lists and, given a question, "
        "quickly returns the closest ones.",
        analogy="A librarian who shelves books by *what they're about*, not by title. Ask for "
        "\"books like this one\" and they walk to the right shelf instead of checking every book.",
    )

    st.markdown("""
    #### The whole idea in 4 steps
    1. **Embed** — a model turns text into a vector, e.g. `"refund policy"` → `[0.12, -0.03, …]` (384 numbers)
    2. **Store** — the vector DB saves the vector plus the original text ("payload")
    3. **Search** — your question is embedded the same way, and the DB finds the nearest vectors
    4. **Use** — show the results, or hand them to an LLM to write an answer (that's **RAG**)

    ### Suggested learning path
    | Step | Module | You'll be able to… |
    |---|---|---|
    | 1 | 📐 Vector Fundamentals | explain what a vector and a dimension are |
    | 2 | 🎯 Similarity Metrics → 📐 Similarity math | say how "closeness" is measured |
    | 3 | 🧠 Embedding Models | explain where the numbers come from |
    | 4 | 🏗️ Index Types → 🔍 Query Types | explain how search stays fast with millions of vectors |
    | 5 | ⚡ Performance Optimization | estimate memory and pick quantization |
    | 6 | 🌐 Popular Technologies → 💼 Real-World Examples | choose a database for a use case |
    | 7 | 📦 Qdrant PDF lab | store a real PDF and search it |
    | 8 | 🧭 Evolution & 2026 updates | know what changed recently |

    ### What You'll Learn:
    - **Vector Fundamentals**: Understanding dimensions, embeddings, and vector operations
    - **Similarity Metrics**: Cosine similarity, Euclidean distance, and when to use each
    - **Similarity math (theory)**: Formulas, worked numbers, comparison table, Qdrant tie-in (pairs with the interactive metrics page)
    - **Embedding Models**: BERT, OpenAI, and other popular models
    - **Index Types**: HNSW, LSH, and other indexing strategies
    - **Query Types**: KNN, range queries, and approximate search
    - **Performance Optimization**: Memory, computation, and query optimization
    - **Popular Technologies**: Qdrant, Pinecone, PG Vector, and Chroma
    - **Real-World Examples**: Practical applications and use cases
    - **Qdrant PDF lab**: Ingest a PDF (offline in-memory or Qdrant Cloud), inspect stored vectors and run a search
    - **Evolution & 2026 updates**: What changed recently (hybrid search, quantization, new models)

    ### How to Use This Tutorial:
    1. **Navigate** through modules using the sidebar
    2. **Interact** with visualizations and examples
    3. **Experiment** with different parameters
    4. **Learn** through hands-on practice
    
    ### Getting Started:
    Start with "Vector Fundamentals" to build your foundation, then explore other modules based on your interests.
    
    ---
    
    **Pro Tip**: Use the sidebar to navigate between modules. Each module builds on previous concepts!
    """)

def show_vector_fundamentals():
    st.markdown('<h2 class="section-header">📐 Vector Fundamentals</h2>', unsafe_allow_html=True)

    plain_english(
        "A vector is just a **list of numbers**. Each position in the list (a **dimension**) "
        "describes one quality of the thing. Two things whose lists are similar are similar things.",
        analogy="A recipe card that only lists amounts: `[sugar=0.8, salt=0.1, spice=0.6]`. "
        "Two cards with similar amounts are probably similar dishes — you don't need to read the names.",
    )

    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        ### What are Vectors?
        
        Vectors are mathematical objects that represent data points in multi-dimensional space.
        Each vector contains a list of numbers that describe different features or characteristics.
        
        **Example**: A movie vector might be:
        `[0.8, 0.6, 0.1, 0.2]` representing:
        - Action: 0.8 (high)
        - Comedy: 0.6 (medium)
        - Romance: 0.1 (low)
        - Horror: 0.2 (low)

        **Where do real vectors come from?** In this movie example *we* chose what each number
        means. With AI **embeddings**, a model chooses: `all-MiniLM-L6-v2` turns any sentence into
        **384 numbers**. No single number has a human name like "Action" — but sentences with
        similar meaning still end up with similar lists. That's the property vector search relies on.
        """)
        
        # Interactive vector creation
        st.markdown("### 🎮 Create Your Own Vector")
        
        dimensions = st.slider("Number of dimensions:", 2, 10, 4)
        
        vector_values = []
        for i in range(dimensions):
            value = st.slider(f"Dimension {i+1}:", 0.0, 1.0, 0.5)
            vector_values.append(value)
        
        st.write("Your vector:", vector_values)
        
        # Visualize the vector
        if dimensions <= 3:
            fig = go.Figure()
            
            if dimensions == 2:
                fig.add_trace(go.Scatter(
                    x=[0, vector_values[0]], 
                    y=[0, vector_values[1]],
                    mode='lines+markers',
                    name='Vector',
                    line=dict(color='red', width=5),
                    marker=dict(size=10)
                ))
                fig.update_layout(
                    xaxis_title="Dimension 1",
                    yaxis_title="Dimension 2",
                    title="2D Vector Visualization"
                )
            elif dimensions == 3:
                fig.add_trace(go.Scatter3d(
                    x=[0, vector_values[0]], 
                    y=[0, vector_values[1]], 
                    z=[0, vector_values[2]],
                    mode='lines+markers',
                    name='Vector',
                    line=dict(color='red', width=5),
                    marker=dict(size=10)
                ))
                fig.update_layout(
                    scene=dict(
                        xaxis_title="Dimension 1",
                        yaxis_title="Dimension 2",
                        zaxis_title="Dimension 3"
                    ),
                    title="3D Vector Visualization"
                )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("""
        ### Understanding Dimensions
        
        **Dimensions** represent the number of numerical values in a vector.
        
        #### Dimension Types:
        - **Low (1-10)**: Simple features, coordinates (e.g. latitude, longitude)
        - **Medium (10-1000)**: Traditional ML features; small text models (384D)
        - **High (1000+)**: Large embedding models (OpenAI 1536D / 3072D)

        More dimensions = more room to capture subtle meaning, but each vector costs more memory
        and each comparison takes longer. Cost grows **linearly**: 2× the dimensions ≈ 2× the memory.

        #### The Curse of Dimensionality (in plain words):
        As dimensions increase:
        - Space gets so big that random points are **all roughly the same distance apart**,
          so "nearest" stops meaning much — for *random* data
        - Distance calculations take longer (one multiply per dimension)
        - Exact search gets slow, so we use **indexes** (see 🏗️ Index Types)

        Real embeddings escape the worst of this because meaningful text isn't random — similar
        sentences really do cluster together.
        """)

        # Dimension comparison
        st.markdown("### 📊 Dimension Comparison")

        dimension_type = st.selectbox(
            "Select dimension type:",
            ["Low (2D)", "Medium (384D)", "High (1536D)"]
        )

        if dimension_type == "Low (2D)":
            st.info("✅ Easy to visualize and very fast — but 2 numbers can't capture what a sentence means.")
        elif dimension_type == "Medium (384D)":
            st.success("✅ Typical small embedding model (e.g. all-MiniLM-L6-v2, used in the PDF lab). "
                       "Good quality, cheap to store and run on a laptop.")
        else:
            st.warning("⚖️ Typical large embedding model (e.g. OpenAI text-embedding-3-small). "
                       "Often a bit more accurate, but 4× the memory of 384D. Quantization helps (see ⚡ Performance).")
        
        # Storage comparison
        st.markdown("### 💾 Storage Comparison")
        
        dimensions = st.slider("Vector dimensions:", 100, 2000, 768)
        num_vectors = st.slider("Number of vectors:", 1000, 1000000, 100000)
        
        storage_32bit = dimensions * num_vectors * 4  # 32-bit float
        storage_8bit = dimensions * num_vectors * 1   # 8-bit quantized
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("32-bit Storage", f"{storage_32bit / (1024**2):.1f} MB")
        with col_b:
            st.metric("8-bit Storage", f"{storage_8bit / (1024**2):.1f} MB")
        
        savings = ((storage_32bit - storage_8bit) / storage_32bit) * 100
        st.success(f"💡 Quantization saves {savings:.1f}% storage!")
        st.caption(
            "How it's calculated: dimensions × vectors × bytes per number (4 bytes for a 32-bit float, "
            "1 byte for 8-bit). Real databases also store the original text and an index, so plan for more."
        )

    key_takeaways([
        "A vector is a list of numbers; each position is a dimension.",
        "Embedding models create vectors where **similar meaning → similar numbers**.",
        "Memory ≈ dimensions × number of vectors × 4 bytes (float32).",
        "Quantization (8-bit) cuts that by ~75% with a small accuracy cost.",
    ])

def show_similarity_metrics():
    st.markdown('<h2 class="section-header">🎯 Similarity Metrics</h2>', unsafe_allow_html=True)

    plain_english(
        "A similarity metric is the **rule for deciding how close two vectors are**. Different rules "
        "answer different questions: *do they point the same way?* (cosine), *how far apart are they?* "
        "(Euclidean, Manhattan), *how strongly do they overlap?* (dot product).",
    )
    st.markdown(
        "**Short answer for AI text search:** use **cosine**. It's the default in most vector databases, "
        "and with normalized embeddings (length 1) cosine and dot product give the **same ranking**."
    )

    # Metric selection
    metric_type = st.selectbox(
        "Choose a similarity metric to explore:",
        ["Cosine Similarity", "Euclidean Distance", "Dot Product", "Manhattan Distance"]
    )
    
    if metric_type == "Cosine Similarity":
        show_cosine_similarity()
    elif metric_type == "Euclidean Distance":
        show_euclidean_distance()
    elif metric_type == "Dot Product":
        show_dot_product()
    elif metric_type == "Manhattan Distance":
        show_manhattan_distance()

    key_takeaways([
        "**Cosine** = same direction (taste/topic); ignores intensity. Default for text embeddings.",
        "**Dot product** = overlap × strength; equals cosine when vectors are normalized.",
        "**Euclidean** = straight-line gap; put features on the same scale first.",
        "**Manhattan** = sum of gaps; one big difference doesn't dominate as much.",
    ])

    st.markdown("#### 🌍 Where you meet each one in real life")
    st.markdown("""
    | Metric | Real-world example (in simple words) |
    |---|---|
    | **Cosine** | **Music app:** one friend plays 10 jazz songs a day, another plays 100. Different *amounts*, same *taste* — cosine says they're a match and recommends the same new jazz album to both. **Search:** a short question and a long article about the same topic still match. |
    | **Dot product** | **Job portal:** a job needs strong Python and SQL. A candidate who is strong in *exactly those* skills scores highest. Being "a little good at everything" scores lower. **Shopping:** popular, strongly-liked products get an extra push in recommendations. |
    | **Euclidean** | **Taxi app:** find the drivers closest to you "as the crow flies" on the map. **Property site:** find homes like this one by price, size and rooms — after putting them on the same scale, so square feet don't drown out bedrooms. |
    | **Manhattan** | **City walking:** in a grid city like New York you can't cut through buildings — you walk 3 blocks east + 4 blocks north = 7 blocks. **Report cards:** add up the mark difference in each subject to see how different two students are overall. |
    """)

def show_cosine_similarity():
    st.markdown("""
    ### Cosine Similarity - The Angle-Based Approach
    
    Cosine similarity measures the **angle** between two vectors, not their magnitude.
    It's perfect for finding similar **patterns** regardless of intensity.
    
    **Formula**: `cos(θ) = (A·B) / (||A|| × ||B||)`
    **Range**: [-1, 1] where 1 = identical direction, 0 = perpendicular, -1 = opposite
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🎮 Interactive Example")
        
        # Create two vectors
        st.markdown("**Vector A (Person 1's movie preferences):**")
        a1 = st.slider("Action movies:", 0.0, 1.0, 0.8)
        a2 = st.slider("Comedy movies:", 0.0, 1.0, 0.6)
        a3 = st.slider("Romance movies:", 0.0, 1.0, 0.1)
        a4 = st.slider("Horror movies:", 0.0, 1.0, 0.2)
        
        vector_a = [a1, a2, a3, a4]
        
        st.markdown("**Vector B (Person 2's movie preferences):**")
        b1 = st.slider("Action movies:", 0.0, 1.0, 0.4, key="b1")
        b2 = st.slider("Comedy movies:", 0.0, 1.0, 0.3, key="b2")
        b3 = st.slider("Romance movies:", 0.0, 1.0, 0.1, key="b3")
        b4 = st.slider("Horror movies:", 0.0, 1.0, 0.1, key="b4")
        
        vector_b = [b1, b2, b3, b4]
        
        # Calculate cosine similarity
        dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
        norm_a = math.sqrt(sum(a * a for a in vector_a))
        norm_b = math.sqrt(sum(b * b for b in vector_b))
        cosine_sim = dot_product / (norm_a * norm_b) if norm_a != 0 and norm_b != 0 else 0
        
        st.markdown("#### 📊 Results")
        st.metric("Cosine Similarity", f"{cosine_sim:.3f}")
        
        if cosine_sim > 0.8:
            st.success("🎯 Very similar preferences!")
        elif cosine_sim > 0.5:
            st.info("👍 Somewhat similar preferences")
        elif cosine_sim > 0.0:
            st.warning("🤔 Different preferences")
        else:
            st.error("❌ Opposite preferences")
    
    with col2:
        st.markdown("#### 📈 Visualization")
        
        # Create radar chart
        categories = ['Action', 'Comedy', 'Romance', 'Horror']
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=vector_a + [vector_a[0]],  # Close the radar chart
            theta=categories + [categories[0]],
            fill='toself',
            name='Person A',
            line_color='blue'
        ))
        
        fig.add_trace(go.Scatterpolar(
            r=vector_b + [vector_b[0]],
            theta=categories + [categories[0]],
            fill='toself',
            name='Person B',
            line_color='red'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title="Movie Preference Comparison"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        #### 💡 Key Insights
        
        **Why Cosine Similarity?**
        - Ignores magnitude (how strong preferences are)
        - Focuses on pattern (what they prefer)
        - Perfect for recommendation systems
        - Works well with normalized embeddings
        
        **Try this:** set Person B to exactly **half** of Person A on every slider
        (e.g. A = 0.8, 0.6, 0.2, 0.4 and B = 0.4, 0.3, 0.1, 0.2). Cosine stays at **1.000** —
        same *taste*, just less intense. Euclidean distance would call them different.

        **Why the score never goes negative here:** the sliders only go from 0 to 1, so the
        vectors can't point in opposite directions. Real embeddings have negative numbers too.
        """)

def show_euclidean_distance():
    st.markdown("""
    ### Euclidean Distance - The Straight-Line Approach
    
    Euclidean distance measures the **straight-line distance** between two points.
    It's perfect when you care about **actual values**, not just patterns.
    
    **Formula**: `√(Σ(Aᵢ - Bᵢ)²)`
    **Range**: [0, ∞) where 0 = identical, larger = more different
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🎮 Interactive Example")
        
        st.markdown("**House A Features:**")
        a1 = st.slider("Price ($1000s):", 100, 1000, 500, key="price_a")
        a2 = st.slider("Size (sq ft):", 1000, 5000, 2000, key="size_a")
        a3 = st.slider("Bedrooms:", 1, 6, 3, key="bed_a")
        a4 = st.slider("Bathrooms:", 1, 4, 2, key="bath_a")
        
        vector_a = [a1, a2, a3, a4]
        
        st.markdown("**House B Features:**")
        b1 = st.slider("Price ($1000s):", 100, 1000, 600, key="price_b")
        b2 = st.slider("Size (sq ft):", 1000, 5000, 2200, key="size_b")
        b3 = st.slider("Bedrooms:", 1, 6, 4, key="bed_b")
        b4 = st.slider("Bathrooms:", 1, 4, 3, key="bath_b")
        
        vector_b = [b1, b2, b3, b4]

        scale = st.checkbox(
            "Scale every feature to 0–1 first (recommended)", value=False, key="euclid_scale",
            help="Divides each feature by its slider range so price, size and rooms count equally.",
        )
        ranges = [900, 4000, 5, 3]  # slider max - min for price, size, bedrooms, bathrooms
        mins = [100, 1000, 1, 1]
        if scale:
            va = [(v - m) / r for v, m, r in zip(vector_a, mins, ranges)]
            vb = [(v - m) / r for v, m, r in zip(vector_b, mins, ranges)]
        else:
            va, vb = vector_a, vector_b

        # Calculate Euclidean distance
        sq = [(a - b) ** 2 for a, b in zip(va, vb)]
        euclidean_dist = math.sqrt(sum(sq))

        st.markdown("#### 📊 Results")
        st.metric("Euclidean Distance", f"{euclidean_dist:.3f}" if scale else f"{euclidean_dist:.2f}")

        # thresholds depend on whether features were scaled
        t1, t2, t3 = (0.15, 0.35, 0.6) if scale else (100, 300, 500)
        if euclidean_dist < t1:
            st.success("🏠 Very similar houses!")
        elif euclidean_dist < t2:
            st.info("👍 Somewhat similar houses")
        elif euclidean_dist < t3:
            st.warning("🤔 Different houses")
        else:
            st.error("❌ Very different houses")

        total = sum(sq) or 1.0
        shares = {f: s / total * 100 for f, s in zip(['Price', 'Size', 'Bedrooms', 'Bathrooms'], sq)}
        st.markdown("**How much each feature contributes to the distance:**")
        st.write(" · ".join(f"{f}: **{p:.0f}%**" for f, p in shares.items()))
        if not scale and shares['Size'] > 50:
            st.warning(
                "⚠️ **Size dominates!** Square feet are in the thousands, so a 200 sq ft gap outweighs "
                "an extra bedroom completely. Tick *Scale every feature* above and watch the shares even out. "
                "Lesson: Euclidean distance needs features on **the same scale**. (AI embeddings are already "
                "on one scale, so this problem doesn't arise there.)"
            )
    
    with col2:
        st.markdown("#### 📈 Visualization")
        
        # Create bar chart comparing features
        features = ['Price', 'Size', 'Bedrooms', 'Bathrooms']
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='House A',
            x=features,
            y=vector_a,
            marker_color='blue'
        ))
        
        fig.add_trace(go.Bar(
            name='House B',
            x=features,
            y=vector_b,
            marker_color='red'
        ))
        
        fig.update_layout(
            title='House Feature Comparison',
            xaxis_title='Features',
            yaxis_title='Values',
            barmode='group'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        #### 💡 Key Insights
        
        **Why Euclidean Distance?**
        - Considers actual values and magnitudes
        - Perfect for coordinates and measurements
        - Good for when scale matters
        - Works well with raw feature vectors **once they're on the same scale**

        **Real-world example**: House A ($500k, 2000 sq ft) vs House B ($600k, 2200 sq ft)
        are similar in the same market segment, even though they're not identical.

        **Watch out:** the chart's bars for Bedrooms and Bathrooms are almost invisible next to
        Size — that's exactly what happens to them inside the distance too, unless you scale.
        """)

def show_dot_product():
    st.markdown("""
    ### Dot Product - The Raw Similarity Approach
    
    Dot product multiplies corresponding elements and sums them up.
    It's perfect when you want **raw compatibility** without normalization.
    
    **Formula**: `A·B = Σ(Aᵢ × Bᵢ)`
    **Range**: [-∞, ∞] (no fixed range)
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🎮 Interactive Example")
        
        st.markdown("**Job Requirements (Importance):**")
        j1 = st.slider("Python skills:", 0.0, 1.0, 0.9, key="job_python")
        j2 = st.slider("SQL skills:", 0.0, 1.0, 0.8, key="job_sql")
        j3 = st.slider("AWS skills:", 0.0, 1.0, 0.6, key="job_aws")
        j4 = st.slider("Communication:", 0.0, 1.0, 0.7, key="job_comm")
        
        job_vector = [j1, j2, j3, j4]
        
        st.markdown("**Candidate A Skills:**")
        c1 = st.slider("Python skills:", 0.0, 1.0, 0.8, key="cand_python")
        c2 = st.slider("SQL skills:", 0.0, 1.0, 0.9, key="cand_sql")
        c3 = st.slider("AWS skills:", 0.0, 1.0, 0.5, key="cand_aws")
        c4 = st.slider("Communication:", 0.0, 1.0, 0.6, key="cand_comm")
        
        candidate_vector = [c1, c2, c3, c4]
        
        # Calculate dot product
        dot_product = sum(j * c for j, c in zip(job_vector, candidate_vector))
        
        st.markdown("#### 📊 Results")
        st.metric("Dot Product Score", f"{dot_product:.3f}")
        
        if dot_product > 2.5:
            st.success("🎯 Excellent match!")
        elif dot_product > 2.0:
            st.info("👍 Good match")
        elif dot_product > 1.5:
            st.warning("🤔 Fair match")
        else:
            st.error("❌ Poor match")
    
    with col2:
        st.markdown("#### 📈 Visualization")
        
        # Create horizontal bar chart
        skills = ['Python', 'SQL', 'AWS', 'Communication']
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Job Requirements',
            x=job_vector,
            y=skills,
            orientation='h',
            marker_color='lightblue'
        ))
        
        fig.add_trace(go.Bar(
            name='Candidate Skills',
            x=candidate_vector,
            y=skills,
            orientation='h',
            marker_color='lightcoral'
        ))
        
        fig.update_layout(
            title='Job-Candidate Skill Alignment',
            xaxis_title='Skill Level',
            yaxis_title='Skills',
            barmode='group',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        #### 💡 Key Insights
        
        **Why Dot Product?**
        - Rewards alignment with what's most important
        - No normalization - raw compatibility score
        - Good for weighted features
        - Works well with unnormalized vectors
        
        **Real-world example**: Job values Python (0.9) and SQL (0.8) highly.
        Candidate A excels in these areas, getting a high dot product score
        even if they're weaker in less important skills.

        **The catch — try it:** move all four candidate sliders to **1.0**. The score jumps,
        because dot product rewards *bigger numbers*, not just the right *pattern*. Someone who
        claims 1.0 at everything always wins. Cosine fixes this by dividing by the lengths.
        """)

def show_manhattan_distance():
    st.markdown("""
    ### Manhattan Distance - The City Block Approach
    
    Manhattan distance sums up the absolute differences between corresponding elements.
    It's perfect when you want a **robust measure** that's less affected by outliers.
    
    **Formula**: `Σ|Aᵢ - Bᵢ|`
    **Range**: [0, ∞) where 0 = identical
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🎮 Interactive Example")
        
        st.markdown("**Student A Test Scores:**")
        a1 = st.slider("Math:", 0, 100, 85, key="math_a")
        a2 = st.slider("Science:", 0, 100, 90, key="sci_a")
        a3 = st.slider("English:", 0, 100, 78, key="eng_a")
        a4 = st.slider("History:", 0, 100, 82, key="hist_a")
        
        vector_a = [a1, a2, a3, a4]
        
        st.markdown("**Student B Test Scores:**")
        b1 = st.slider("Math:", 0, 100, 80, key="math_b")
        b2 = st.slider("Science:", 0, 100, 95, key="sci_b")
        b3 = st.slider("English:", 0, 100, 85, key="eng_b")
        b4 = st.slider("History:", 0, 100, 75, key="hist_b")
        
        vector_b = [b1, b2, b3, b4]
        
        # Calculate Manhattan distance
        manhattan_dist = sum(abs(a - b) for a, b in zip(vector_a, vector_b))
        
        st.markdown("#### 📊 Results")
        st.metric("Manhattan Distance", f"{manhattan_dist}")
        
        if manhattan_dist < 20:
            st.success("🎓 Very similar performance!")
        elif manhattan_dist < 40:
            st.info("👍 Somewhat similar performance")
        elif manhattan_dist < 60:
            st.warning("🤔 Different performance")
        else:
            st.error("❌ Very different performance")
    
    with col2:
        st.markdown("#### 📈 Visualization")
        
        # Create line chart showing differences
        subjects = ['Math', 'Science', 'English', 'History']
        differences = [abs(a - b) for a, b in zip(vector_a, vector_b)]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Score Differences',
            x=subjects,
            y=differences,
            marker_color='orange'
        ))
        
        fig.update_layout(
            title='Subject-wise Score Differences',
            xaxis_title='Subjects',
            yaxis_title='Absolute Difference',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        #### 💡 Key Insights
        
        **Why Manhattan Distance?**
        - Treats all differences equally
        - Less sensitive to outliers than Euclidean
        - Good for discrete features
        - Easy to interpret (total difference)
        
        **Real-world example**: Student A and B have similar overall performance
        with small differences in each subject. Manhattan distance captures
        the total difference across all subjects.

        **Manhattan vs Euclidean in one example:** one subject 20 points apart vs four subjects
        5 points apart each. Manhattan scores both as **20**. Euclidean squares the gaps first,
        so the single big gap (√400 = 20) looks twice as bad as the four small ones (√100 = 10).
        """)

if __name__ == "__main__":
    main()
