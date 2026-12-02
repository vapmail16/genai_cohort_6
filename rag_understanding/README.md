# RAG Understanding - Interactive Tutorial 🤖

An interactive Streamlit application designed to help you learn and understand Retrieval-Augmented Generation (RAG) through hands-on examples, visualizations, and practical demonstrations.

## 🆕 Dec 2026 update — what changed

**Bug fixes**
- The LLM now receives the **full chunk text** (`payload["text"]`). Before, only the 200-char `text_preview` was sent — half of every 400-char chunk was lost. Old collections still work (fallback to `text_preview`) but **re-ingest** to get the fix.
- Citations now show **source_file + page** (ingestion previously stored neither, so sources showed "unknown" and metadata filters had nothing to filter).
- HyDE path in the Live RAG Demo crashed (`RagResult` import + dict-as-answer) — fixed.
- Embedding model and cross-encoder are loaded **once** (were reloaded on every query).

**New features**
- **Hybrid search** (dense + BM25-style sparse, fused with RRF in one Qdrant call): sidebar "Retrieval mode = hybrid" in the Live RAG Demo; `rag_pipeline.retrieve_hybrid()`.
- **Cross-encoder re-rank toggle** in the Live RAG Demo (over-fetch 20 → keep top-K).
- **Retrieval evaluation** (recall@k, MRR, nDCG — no LLM judge): `rag_pipeline.evaluate_retriever()` + page "🔀 Hybrid Search & Retrieval Eval".
- **🌳 Vectorless RAG** page (`vectorless_rag.py`): BM25 and PageIndex-style tree search where the LLM navigates the document's table of contents. Needs only an OpenAI key — no Qdrant.
- **🧭 RAG Evolution & 2026 Radar** page: timeline 2020→2026, naive → advanced → agentic, tech radar, "which approach when", enterprise/banking controls.

**Run it end to end**
1. Vector app → 📦 Qdrant PDF lab → upload PDF → tick **Hybrid**, chunking **sentence**, collection `cohort_pdf_hybrid` → Ingest.
2. RAG app → 🤖 Live RAG Demo → collection `cohort_pdf_hybrid`, Retrieval mode **hybrid**, optional re-rank → Ask.
3. RAG app → 🔀 Hybrid Search & Retrieval Eval → compare dense / sparse / hybrid; run the eval.
4. RAG app → 🌳 Vectorless RAG → upload the same PDF → ask in `tree` mode.

**Tests:** `pytest -m "not slow"` (fully offline: real PDF → in-memory Qdrant → retrieval → stubbed LLM).

## 🚀 Features

- **Interactive RAG Fundamentals**: Learn core concepts with hands-on examples
- **8 RAG Architectures**: Explore from Naive RAG to Agentic RAG with detailed explanations
- **Implementation Strategies**: Step-by-step guides for building RAG systems
- **Real-World Applications**: Practical examples and use cases
- **Performance Optimization**: Techniques for making RAG systems fast and efficient
- **Best Practices**: Industry tips and common pitfalls to avoid
- **Visual Learning**: Rich visualizations and interactive examples
- **Progressive Learning**: Modules that build on each other

## 📋 Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

## 🛠️ Installation

1. **Navigate** to the project directory:
   ```bash
   cd rag_understanding
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🎯 Running the Application

### Option 1: Using the run script (Recommended)
```bash
python run_app.py
```

### Option 2: Direct Streamlit command
```bash
streamlit run streamlit_app.py
```

3. **Open your browser** and go to the URL shown in the terminal (usually `http://localhost:8501`)

4. **Start learning!** Use the sidebar to navigate between different modules

## 📚 Learning Modules

### 🏠 Home
- Introduction and overview
- Navigation guide
- Quick start recommendations

### 🔍 RAG Fundamentals
- **What is RAG?**: Core concepts and why RAG matters
- **Core Components**: The 3 main parts of RAG systems
- **How RAG Works**: Step-by-step process explanation
- **Interactive Demo**: Hands-on simulation of RAG process

### 🏗️ RAG Architectures
- **Naive RAG**: The simple starting point
- **Multimodal RAG**: Working with text, images, audio, and video
- **HyDE RAG**: The "guess first" approach
- **Corrective RAG**: Quality control and fact-checking
- **Graph RAG**: Understanding relationships and connections
- **Hybrid RAG**: Combining multiple methods
- **Adaptive RAG**: Smart chameleon that adapts to questions
- **Agentic RAG**: Team of specialized experts

### ⚙️ Implementation Strategies *(Coming Soon)*
- Step-by-step implementation guides
- Code examples and templates
- Testing and validation strategies
- Deployment considerations

### 🌍 Real-World Applications *(Coming Soon)*
- Company knowledge management
- Customer support systems
- Research and analysis tools
- Content creation assistance
- Educational applications

### ⚡ Performance & Optimization *(Coming Soon)*
- Memory optimization techniques
- Query optimization strategies
- Caching and indexing
- Monitoring and analytics

### 📋 Best Practices & Tips *(Coming Soon)*
- Industry best practices
- Common pitfalls to avoid
- Production deployment tips
- Maintenance and updates

## 🎮 How to Use

1. **Start with RAG Fundamentals** to build your foundation
2. **Explore RAG Architectures** to understand different approaches
3. **Use the interactive examples** to experiment with different parameters
4. **Navigate between modules** using the sidebar
5. **Follow the progressive learning path** for best results

## 💡 Teaching Tips

- **Use the interactive examples** to demonstrate concepts live
- **Encourage experimentation** with different parameters
- **Connect to real-world examples** using the provided scenarios
- **Show the visualizations** to make abstract concepts concrete
- **Use the comparison tools** to help students understand trade-offs

## 🔧 Customization

You can customize the app by:
- Adding new examples in the respective modules
- Modifying the visualizations
- Adding new RAG architectures
- Including additional implementation strategies
- Creating new interactive examples

## 📖 Educational Use

This application is perfect for:
- **Computer Science courses** covering RAG and AI systems
- **Machine Learning workshops** on retrieval and generation
- **Data Science training** on modern AI techniques
- **Technical presentations** on RAG concepts
- **Self-paced learning** for understanding RAG systems
- **Corporate training** on AI and knowledge management

## 🤝 Contributing

Feel free to:
- Add new interactive examples
- Improve existing visualizations
- Add new RAG architectures
- Fix bugs or issues
- Suggest new features
- Share your teaching experiences

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Troubleshooting

**App won't start?**
- Make sure you have Python 3.7+ installed
- Check that all dependencies are installed: `pip install -r requirements.txt`
- Try running: `streamlit run streamlit_app.py --server.port 8501`

**Visualizations not showing?**
- Make sure you have a stable internet connection (for Plotly)
- Try refreshing the browser page
- Check the browser console for any JavaScript errors

**Performance issues?**
- The app works best with modern browsers
- Close other browser tabs to free up memory
- Some visualizations may be slow with large datasets

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Review the Streamlit documentation
3. Check that all dependencies are properly installed

## 🎯 Learning Path Recommendations

### For Beginners:
1. Start with RAG Fundamentals
2. Explore Naive RAG and Multimodal RAG
3. Try the Interactive Demo
4. Move to Implementation Strategies

### For Intermediate Users:
1. Jump to specific RAG Architectures
2. Focus on Performance & Optimization
3. Study Real-World Applications
4. Review Best Practices

### For Advanced Users:
1. Deep dive into Agentic RAG
2. Master Performance & Optimization
3. Review Best Practices for production systems
4. Contribute to the project!

---

**Happy Learning! 🎉**

Use this interactive tutorial to master RAG systems and become an expert in modern AI and knowledge management techniques.
