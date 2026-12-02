import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math
import random
from datetime import datetime

# Import our custom modules
from teaching_helpers import plain_english
from app_modules import (
    show_rag_fundamentals, show_rag_architectures, show_implementation_strategies,
    show_real_world_applications, show_performance_optimization, show_best_practices
)
from rag_lab import show_rag_lab
from advanced_rag_tab import show_advanced_rag
from modern_rag_pages import show_rag_evolution, show_modern_retrieval, show_vectorless_rag

# Page configuration
st.set_page_config(
    page_title="RAG Understanding - Interactive Tutorial",
    page_icon="🤖",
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
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #dc3545;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Navigation
def main():
    st.markdown('<h1 class="main-header">🤖 RAG Understanding - Interactive Tutorial</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("📚 Learning Modules")
    
    page = st.sidebar.selectbox(
        "Choose a module:",
        [
            "🏠 Home",
            "🔍 RAG Fundamentals", 
            "🏗️ RAG Architectures",
            "⚙️ Implementation Strategies",
            "🌍 Real-World Applications",
            "⚡ Performance & Optimization",
            "📋 Best Practices & Tips",
            "🤖 Live RAG Demo (Qdrant + OpenAI)",
            "🚀 Advanced RAG",
            "🧭 RAG Evolution & 2026 Radar",
            "🔀 Hybrid Search & Retrieval Eval",
            "🌳 Vectorless RAG",
        ]
    )
    
    if page == "🏠 Home":
        show_home()
    elif page == "🔍 RAG Fundamentals":
        show_rag_fundamentals()
    elif page == "🏗️ RAG Architectures":
        show_rag_architectures()
    elif page == "⚙️ Implementation Strategies":
        show_implementation_strategies()
    elif page == "🌍 Real-World Applications":
        show_real_world_applications()
    elif page == "⚡ Performance & Optimization":
        show_performance_optimization()
    elif page == "📋 Best Practices & Tips":
        show_best_practices()
    elif page == "🤖 Live RAG Demo (Qdrant + OpenAI)":
        show_rag_lab()
    elif page == "🚀 Advanced RAG":
        show_advanced_rag()
    elif page == "🧭 RAG Evolution & 2026 Radar":
        show_rag_evolution()
    elif page == "🔀 Hybrid Search & Retrieval Eval":
        show_modern_retrieval()
    elif page == "🌳 Vectorless RAG":
        show_vectorless_rag()

def show_home():
    st.markdown("""
    ## Welcome to the RAG Understanding Interactive Tutorial! 🚀
    
    This comprehensive interactive application will help you master Retrieval-Augmented Generation (RAG)
    through hands-on examples, visualizations, and practical demonstrations.
    """)

    plain_english(
        "An LLM like ChatGPT only knows what it saw in training — not your company's policies, today's "
        "news or the PDF on your desk. **RAG** fixes that: before the model answers, we **search** your "
        "documents for the most relevant passages and **paste them into the prompt**. The model then "
        "answers from that evidence and can cite where it came from.",
        analogy="An **open-book exam**. Without RAG the student answers from memory (and sometimes "
        "makes things up). With RAG they first look up the right pages, then write the answer.",
    )

    st.markdown("""
    #### The whole idea in 4 steps
    1. **Prepare (once)** — split documents into chunks, embed each chunk, store them in a vector database
    2. **Retrieve** — embed the user's question and fetch the closest chunks
    3. **Augment** — put those chunks into the prompt: *"Answer using only this context…"*
    4. **Generate** — the LLM writes the answer, ideally with citations

    **Real-world example:** an HR chatbot. An employee asks *"How many days of parental leave do I get?"* —
    RAG finds the paragraph in the HR policy PDF and the bot answers from it, instead of guessing.

    ### Suggested learning path
    | Step | Module | You'll be able to… |
    |---|---|---|
    | 1 | 🔍 RAG Fundamentals | explain RAG and its parts |
    | 2 | 🤖 Live RAG Demo | run real RAG over a PDF and compare answers with and without it |
    | 3 | 🏗️ RAG Architectures | tell naive RAG from HyDE, corrective, graph and agentic RAG |
    | 4 | 🔀 Hybrid Search & Retrieval Eval | combine keyword + meaning search and measure retrieval quality |
    | 5 | 🚀 Advanced RAG | see production patterns, enterprise concerns and RAGAS evaluation |
    | 6 | ⚙️ Implementation → ⚡ Performance → 📋 Best Practices | plan, tune and ship a RAG system |
    | 7 | 🌍 Real-World Applications | match RAG patterns to business problems |
    | 8 | 🌳 Vectorless RAG → 🧭 Evolution & 2026 | know the newer alternatives and what changed |

    > **Prerequisite:** the Live demo searches PDFs you ingested in the **Vector DB tutorial**
    > (`vector_db_understanding` → 📦 Qdrant PDF lab), and needs an OpenAI API key for the answer step.

    ### What You'll Learn:
    - **RAG Fundamentals**: Understanding the core concepts, components, and how RAG works
    - **RAG Architectures**: 9 different RAG patterns from Naive to Agentic RAG
    - **Implementation Strategies**: Step-by-step guides for building RAG systems
    - **Real-World Applications**: Practical examples and use cases
    - **Performance & Optimization**: Making your RAG systems fast and efficient
    - **Best Practices**: Industry tips and common pitfalls to avoid
    - **🤖 Live RAG Demo**: End-to-end pipeline using real Qdrant Cloud + OpenAI — ask questions
      against documents you ingested, compare RAG vs No-RAG, inspect retrieved chunks, and
      compare prompt strategies side-by-side
    - **🚀 Advanced RAG**: Production pipeline, latest principles, enterprise patterns, RAGAS evaluation and pitfalls
    - **🧭 RAG Evolution & 2026 Radar**: How RAG developed and what's new
    - **🔀 Hybrid Search & Retrieval Eval**: Keyword + semantic search, and how to measure retrieval
    - **🌳 Vectorless RAG**: Navigating long documents with an LLM instead of vector similarity

    ### How to Use This Tutorial:
    1. **Navigate** through modules using the sidebar
    2. **Interact** with visualizations and examples
    3. **Experiment** with different parameters and configurations
    4. **Learn** through hands-on practice and real-world scenarios
    
    ### Getting Started:
    Start with "RAG Fundamentals" to build your foundation, then explore other modules based on your interests.
    
    ---
    
    **Pro Tip**: Each module builds on previous concepts, so we recommend following the order in the sidebar!
    
    ### 🎯 Quick Navigation Guide:
    
    **For Beginners:**
    - Start with RAG Fundamentals
    - Explore the first few RAG Architectures
    - Try Implementation Strategies
    
    **For Intermediate Users:**
    - Jump to specific RAG Architectures
    - Focus on Performance & Optimization
    - Study Real-World Applications
    
    **For Advanced Users:**
    - Deep dive into Agentic RAG
    - Master Performance & Optimization
    - Review Best Practices for production systems
    """)

if __name__ == "__main__":
    main()
