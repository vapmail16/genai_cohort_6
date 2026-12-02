import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from teaching_helpers import plain_english, key_takeaways, simulated_note

def show_implementation_strategies():
    st.markdown('<h2 class="section-header">⚙️ Implementation Strategies</h2>', unsafe_allow_html=True)
    plain_english(
        "Building RAG has two halves. **Indexing** (once): load documents → cut into chunks → turn each chunk into an "
        "embedding → store in a vector database. **Answering** (every question): embed the question → fetch the closest "
        "chunks → ask the LLM to answer only from them.",
        analogy="Indexing is making a well-organised filing cabinet; answering is a clerk who pulls the right folders "
        "and writes a reply from them.",
    )

    st.markdown("""
    Learn how to build RAG systems step-by-step with practical implementation guides,
    code examples, and hands-on demonstrations.
    """)

    # Tabs for different implementation aspects
    tab1, tab2, tab3, tab4 = st.tabs(["Step-by-Step Guide", "Code Examples", "Testing & Validation", "Deployment"])

    with tab1:
        show_step_by_step_guide()

    with tab2:
        show_code_examples()

    with tab3:
        show_testing_validation()

    with tab4:
        show_deployment_guide()

def show_step_by_step_guide():
    st.markdown("### 🚀 Step-by-Step RAG Implementation Guide")

    st.markdown("""
    Follow this comprehensive guide to build your first RAG system from scratch.
    """)

    # Step 1: Planning
    with st.expander("Step 1: Planning and Requirements", expanded=True):
        st.markdown("""
        **🎯 Define Your Goals**
        - What type of questions will your RAG system answer?
        - What documents will it search through?
        - How many users will use it?
        - What's your budget and timeline?

        **📋 Requirements Checklist**
        - [ ] Identify your knowledge sources (PDFs, websites, databases)
        - [ ] Define your target users and use cases
        - [ ] Set performance requirements (response time, accuracy)
        - [ ] Choose your technology stack
        - [ ] Plan your data processing pipeline
        """)

        # Interactive planning tool
        st.markdown("#### 🎮 Interactive Planning Tool")

        col1, col2 = st.columns(2)

        with col1:
            use_case = st.selectbox(
                "What's your main use case?",
                ["Customer Support", "Research Assistant", "Document Q&A", "Knowledge Management", "Other"]
            )

            doc_types = st.multiselect(
                "What document types will you use?",
                ["PDFs", "Word Documents", "Web Pages", "Databases", "Text Files", "Images"]
            )

            user_count = st.selectbox(
                "Expected number of users:",
                ["< 100", "100 - 1,000", "1,000 - 10,000", "> 10,000"]
            )

        with col2:
            response_time = st.selectbox(
                "Required response time:",
                ["< 1 second", "1-3 seconds", "3-10 seconds", "> 10 seconds"]
            )

            accuracy_level = st.selectbox(
                "Required accuracy level:",
                ["Basic (70-80%)", "Good (80-90%)", "High (90-95%)", "Critical (95%+)"]
            )

            budget = st.selectbox(
                "Budget range:",
                ["Free/Low cost", "Moderate ($100-1000/month)", "High ($1000+/month)"]
            )

        # Generate recommendations
        if st.button("Get Recommendations"):
            # Analyze user selections to provide appropriate recommendations
            recommendations = analyze_requirements(use_case, doc_types, user_count, response_time, accuracy_level, budget)

            st.success(f"""
            **📊 Your RAG System Recommendations:**

            **Architecture**: {recommendations['architecture']}

            **Technology Stack**:
            - Vector Database: {recommendations['vector_db']}
            - Embedding Model: {recommendations['embedding_model']}
            - LLM: {recommendations['llm']}
            - Framework: {recommendations['framework']}

            **Reasoning**: {recommendations['reasoning']}

            **Next Steps**: {recommendations['next_steps']}
            """)

    _show_build_steps()


CHEAP_LLM = "a small, cheap chat model (e.g. OpenAI's mini tier, as used in the Live demo) or a local model via Ollama"
STRONG_LLM = "a flagship chat model (OpenAI, Anthropic, Google) — start small, upgrade only if tests show a need"
MODEL_NOTE = " (Model names change every few months — check the provider's pricing page.)"


def analyze_requirements(use_case, doc_types, user_count, response_time, accuracy_level, budget):
    """Rule-of-thumb RAG recommendation. Never recommends more than the budget allows."""
    if not doc_types:
        return {
            "architecture": "**Pick at least one document type above** to get a recommendation",
            "vector_db": "—", "embedding_model": "—", "llm": "—", "framework": "—",
            "reasoning": "The document types decide a lot (e.g. images need a multimodal approach).",
            "next_steps": "Select your document types and click again.",
        }

    budget_tier = {"Free/Low cost": "low", "Moderate ($100-1000/month)": "medium"}.get(budget, "high")
    high_accuracy = accuracy_level in ("High (90-95%)", "Critical (95%+)")
    big = user_count in ("1,000 - 10,000", "> 10,000")
    local = budget_tier == "low"

    vector_db = ("Chroma (local) or Qdrant (free tier / Docker)" if local
                 else "Qdrant, pgvector (if you already run Postgres) or a managed DB")
    embed = ("sentence-transformers/all-MiniLM-L6-v2 or BGE (free, local)" if local
             else "OpenAI text-embedding-3-small, or an open model such as BGE-M3")
    llm = (CHEAP_LLM if budget_tier != "high" else STRONG_LLM) + MODEL_NOTE
    framework = "Plain Python first (like the Live demo); LangChain or LlamaIndex if you need their integrations"
    speed_note = (" ⏱️ Under 1 second for a full LLM answer is unrealistic; stream the answer so the first words "
                  "appear in ~1s." if response_time == "< 1 second" else "")

    if "Images" in doc_types:
        return {
            "architecture": "**Multimodal RAG** — your documents include images",
            "vector_db": vector_db, "embedding_model": embed + "; for images: caption them to text, or CLIP / ColPali",
            "llm": ("a vision-capable chat model" if not local else "a local vision model (e.g. via Ollama)") + MODEL_NOTE,
            "framework": framework,
            "reasoning": "Images can't be searched as plain text. The simplest route is to turn each image or chart "
                         "into a text description, then use normal RAG on that text." + speed_note,
            "next_steps": "Start with text-only RAG on your text documents, then add image captions.",
        }

    if (budget_tier == "high" and high_accuracy and big
            and use_case in ("Research Assistant", "Knowledge Management")):
        arch, why = ("**Hybrid RAG + reranking, with Graph RAG for 'big picture' questions**",
                     "Large, high-stakes knowledge base with a budget for extra LLM calls. Graph RAG helps with "
                     "questions that connect many documents, but building the graph is expensive — add it last.")
    elif high_accuracy and budget_tier != "low":
        arch, why = ("**Hybrid RAG + reranking** — keyword + meaning search, then a reranker picks the best chunks",
                     "Higher accuracy needs better retrieval, not a fancier architecture. Hybrid search catches exact "
                     "terms (product codes, names) and a reranker puts the best chunks first.")
    elif budget_tier == "low":
        arch, why = ("**Naive RAG** (search → answer), running locally",
                     "With a small budget, keep it simple and local. Naive RAG with good chunking answers most "
                     "document questions well.")
    else:
        arch, why = ("**Naive RAG + reranking**",
                     "A solid default: basic RAG plus a reranker gives a big quality boost for little extra cost.")

    return {
        "architecture": arch, "vector_db": vector_db, "embedding_model": embed, "llm": llm,
        "framework": framework, "reasoning": why + speed_note,
        "next_steps": "Build Naive RAG first, write 20–50 test questions, measure, then add one upgrade at a time.",
    }


def _show_build_steps():
    # Step 2: Environment Setup
    with st.expander("Step 2: Environment Setup"):
        st.markdown("""
        **🛠️ Set Up Your Development Environment**

        **1. Install Python Dependencies** (LangChain is split into small packages since v0.2)
        ```bash
        pip install langchain-core langchain-openai langchain-community langchain-text-splitters langchain-qdrant
        pip install qdrant-client pypdf python-dotenv
        ```

        **2. Set Up Environment Variables**
        Create a `.env` file (never commit it to git):
        ```bash
        OPENAI_API_KEY=your_openai_api_key_here
        QDRANT_URL=your_qdrant_url_here
        QDRANT_API_KEY=your_qdrant_api_key_here
        ```

        **3. Create Project Structure**
        ```
        your_rag_project/
        ├── data/           # Your documents
        ├── src/            # Source code
        ├── tests/          # Test files
        ├── requirements.txt
        └── .env
        ```
        """)

    # Step 3: Document Processing
    with st.expander("Step 3: Document Processing Pipeline (indexing — done once)"):
        st.info(
            "**🗣️ In plain English:** chunking means cutting a long document into small passages — like tearing a "
            "textbook into index cards — so search can find the one card that answers the question. "
            "`chunk_size=1000` is about 1,000 **characters** (~200 words); `chunk_overlap=200` repeats the end of "
            "one card at the start of the next so sentences aren't cut in half."
        )
        st.markdown("""
        **1. Load and chunk**
        ```python
        from langchain_community.document_loaders import PyPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        documents = PyPDFLoader("path/to/your/document.pdf").load()   # one Document per page
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(documents)
        ```

        **2. Embed and store** — each chunk becomes a vector in Qdrant
        ```python
        from langchain_openai import OpenAIEmbeddings
        from langchain_qdrant import QdrantVectorStore

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = QdrantVectorStore.from_documents(
            chunks, embeddings,
            url="your_qdrant_url", api_key="your_qdrant_api_key",
            collection_name="your_collection",
        )
        ```
        """)

    # Step 4: Query Processing
    with st.expander("Step 4: Query Processing and Retrieval (every question)"):
        st.info(
            "**🗣️ In plain English:** `k=5` means *bring back the 5 most similar chunks*. Too few and you may "
            "miss the answer; too many and you pay for extra tokens and can confuse the model."
        )
        st.markdown("""
        **1. Retrieve** — `similarity_search` embeds the question for you, then finds the nearest chunks
        ```python
        def retrieve(query: str, k: int = 5):
            return vectorstore.similarity_search(query, k=k)
        ```

        **2. Assemble the context**
        ```python
        def assemble_context(docs) -> str:
            return "\\n\\n".join(
                f"[{i}] (page {d.metadata.get('page', '?')}) {d.page_content}"
                for i, d in enumerate(docs, 1)
            )
        ```
        """)

    # Step 5: Response Generation
    with st.expander("Step 5: Response Generation"):
        st.markdown("""
        **1. Prompt template** — tell the model to stay inside the context
        ```python
        from langchain_core.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_messages([
            ("system", "Answer ONLY from the context. Cite sources like [1]. "
                       "If the answer isn't in the context, say you couldn't find it."),
            ("human", "Context:\\n{context}\\n\\nQuestion: {question}"),
        ])
        ```

        **2. Generate**
        ```python
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)   # same model as the Live demo

        def answer(question: str) -> str:
            docs = retrieve(question)
            messages = prompt.invoke({"context": assemble_context(docs), "question": question})
            return llm.invoke(messages).content
        ```
        """)


def show_code_examples():
    st.markdown("### 💻 Complete Code Examples")
    st.caption("Written for current libraries: openai ≥ 1.0, qdrant-client ≥ 1.10, LangChain ≥ 0.3 (split packages).")

    example_type = st.selectbox(
        "Choose a code example:",
        ["Basic RAG Implementation", "Advanced RAG with Reranking", "Multimodal RAG", "Custom RAG Pipeline"]
    )

    if example_type == "Basic RAG Implementation":
        st.markdown("#### 🚀 Basic RAG Implementation (LangChain)")
        st.markdown("**In plain English:** load a PDF → cut it into chunks → store their embeddings in Qdrant → "
                    "for each question, fetch the 5 closest chunks and ask the LLM to answer only from them.")
        st.code('''
# pip install langchain-core langchain-openai langchain-community langchain-text-splitters langchain-qdrant pypdf
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate

# 1. Load and chunk (indexing — run once)
def load_chunks(file_path):
    pages = PyPDFLoader(file_path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(pages)

# 2. Embed and store
def create_vectorstore(chunks):
    return QdrantVectorStore.from_documents(
        chunks,
        OpenAIEmbeddings(model="text-embedding-3-small"),
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY"),
        collection_name="rag_documents",
    )

# 3. Answer a question (retrieve → augment → generate)
PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the context and cite sources like [1]. "
               "If the answer is not in the context, say you couldn't find it."),
    ("human", "Context:\\n{context}\\n\\nQuestion: {question}"),
])
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def ask(vectorstore, question, k=5):
    docs = vectorstore.similarity_search(question, k=k)
    context = "\\n\\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))
    return llm.invoke(PROMPT.invoke({"context": context, "question": question})).content

if __name__ == "__main__":
    vs = create_vectorstore(load_chunks("data/your_document.pdf"))
    print(ask(vs, "What is the main topic of this document?"))
''', language="python")

    elif example_type == "Advanced RAG with Reranking":
        st.markdown("#### 🎯 Retrieve wide, then rerank")
        st.info("**🗣️ In plain English:** vector search quickly grabs 20 *possible* chunks. A **reranker** "
                "(a cross-encoder) then reads each one *together with* the question and scores it properly, and "
                "we keep the best 5. Like a librarian skimming the pile before handing you the top books.")
        st.code('''
# pip install sentence-transformers
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")   # small, runs on a laptop CPU

def retrieve_and_rerank(vectorstore, question, fetch_k=20, keep=5):
    candidates = vectorstore.similarity_search(question, k=fetch_k)          # fast, rough
    scores = reranker.predict([(question, d.page_content) for d in candidates])  # slow, precise
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:keep]]

# then build the context from retrieve_and_rerank(...) exactly as in the basic example
''', language="python")
        st.caption("Why not rerank everything? A cross-encoder runs once per (question, chunk) pair — too slow for "
                   "millions of chunks, fine for 20.")

    elif example_type == "Multimodal RAG":
        st.markdown("#### 🖼️ Images and charts → text → normal RAG")
        st.info("**🗣️ In plain English:** the simplest multimodal RAG doesn't search pictures directly. A vision "
                "model writes a description of each image or chart, and we index that description like any other "
                "text. Then *'show me the revenue chart'* finds the chart's description.")
        st.code('''
import base64
from openai import OpenAI

client = OpenAI()

def describe_image(path: str) -> str:
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",          # any vision-capable model
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "Describe this image for search: key facts, numbers, labels."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
    )
    return resp.choices[0].message.content

# Index the description as a normal chunk, and keep the image path in metadata
# so the UI can show the original image next to the answer.
''', language="python")
        st.caption("Other approaches: CLIP-style models put images and text in one vector space; ColPali embeds whole "
                   "page images. Captioning is the easiest to start with.")

    elif example_type == "Custom RAG Pipeline":
        st.markdown("#### 🛠️ RAG without a framework (what the Live demo does)")
        st.info("**🗣️ In plain English:** RAG is just three function calls — embed the question, search, ask the LLM. "
                "Writing it yourself makes every step visible and easy to debug.")
        st.code('''
from openai import OpenAI
from qdrant_client import QdrantClient

oai = OpenAI()
qdrant = QdrantClient(url="...", api_key="...")
embed = lambda text: oai.embeddings.create(model="text-embedding-3-small", input=text).data[0].embedding

def answer(question: str, k: int = 5) -> str:
    hits = qdrant.query_points("docs", query=embed(question), limit=k, with_payload=True).points
    context = "\\n\\n".join(f"[{i}] {h.payload['text']}" for i, h in enumerate(hits, 1))
    resp = oai.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": "Answer only from the context; cite [n]; say if it's missing."},
            {"role": "user", "content": f"Context:\\n{context}\\n\\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content
''', language="python")
        st.caption("⚠️ The embedding model used for questions must be the same one used when the documents were stored.")


def show_testing_validation():
    st.markdown("### 🧪 Testing and Validation")

    st.info(
        "**🗣️ In plain English:** build 20–50 real questions with known answers. For each one, check two things: "
        "**did retrieval find the right chunk?** and **is the answer supported by that chunk?** Re-run the set after "
        "every change. Free tools like **RAGAS** automate this (see 🚀 Advanced RAG → RAGAS Evaluation)."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **📋 Test Categories**

        **1. Unit Tests**
        - Document loading and chunking
        - Embedding generation
        - Vector store operations
        - Query processing

        **2. Integration Tests**
        - End-to-end RAG pipeline
        - API endpoints
        - Database connections

        **3. Performance Tests**
        - Response time benchmarks
        - Memory usage monitoring
        - Concurrent user handling
        """)

    with col2:
        st.markdown("""
        **🎯 Validation Metrics**

        **1. Retrieval**
        - **Hit rate / recall@k**: is the right chunk in the top k?
        - **MRR**: how high up is the first right chunk?

        **2. Answer**
        - **Faithfulness**: is every claim supported by the retrieved text?
        - **Answer relevance**: does it actually answer the question?

        **3. Operations**
        - Response time, cost per question, error rate
        """)

    # Example test-set row
    st.markdown("#### 🧾 What one test case looks like")
    st.table(pd.DataFrame([{
        "Question": "How many days of annual leave do new staff get?",
        "Expected chunk": "HR policy p.4 — 'New employees receive 20 days…'",
        "Expected answer": "20 days",
        "Retrieval check": "Is p.4 in the top 5?",
        "Answer check": "Does the answer say 20 and cite p.4?",
    }]))

    st.markdown("#### 🎮 Example test report")
    test_query = st.text_input("Enter a test query:", "What is the main topic of this document?")

    if st.button("Show example report"):
        st.caption(f"⚠️ **Simulated example** for “{test_query}” — no real system was tested. Use the 🤖 Live RAG "
                   "Demo or the RAGAS tab for real measurements.")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Response Time", "1.2s")
        with col2:
            st.metric("Faithfulness", "0.85")
        with col3:
            st.metric("Retrieval hit rate", "0.90")
        st.info("How to read it: 0.90 hit rate = the right chunk was retrieved for 9 of 10 test questions.")


def show_deployment_guide():
    st.markdown("### 🚀 Deployment Guide")

    st.markdown("""
    **🌐 Deploy Your RAG System**

    A RAG app is usually two services: **your API/app** (Python) and a **vector database**. The LLM is an API call.
    """)

    deployment_type = st.selectbox(
        "Choose deployment type:",
        ["Docker Deployment", "Cloud Deployment", "Local Deployment", "Hybrid Deployment"]
    )

    if deployment_type == "Docker Deployment":
        st.markdown("#### 🐳 Docker Compose (app + Qdrant)")
        st.markdown("""
        ```yaml
        # compose.yaml
        services:
          rag-api:
            build: .
            ports:
              - "8000:8000"
            environment:
              - OPENAI_API_KEY=${OPENAI_API_KEY}
              - QDRANT_URL=http://qdrant:6333   # service name, not localhost, inside Compose
            depends_on:
              - qdrant

          qdrant:
            image: qdrant/qdrant
            ports:
              - "6333:6333"
            volumes:
              - qdrant_storage:/qdrant/storage   # keeps vectors when the container restarts

        volumes:
          qdrant_storage:
        ```

        ```bash
        docker compose up -d
        ```
        """)
    elif deployment_type == "Cloud Deployment":
        st.markdown("#### ☁️ Cloud Deployment")
        st.markdown("""
        - **App:** a container on AWS (ECS / App Runner), Google Cloud Run or Azure Container Apps
        - **Vector DB:** a managed service (Qdrant Cloud, Pinecone) or Postgres + pgvector (RDS, Cloud SQL, Supabase)
        - **Secrets:** API keys in the cloud's secret manager, never in the image
        - **Same compose file works locally first** — switch `QDRANT_URL` to the managed cluster in the cloud
        """)
    elif deployment_type == "Local Deployment":
        st.markdown("#### 💻 Fully local (no data leaves the machine)")
        st.markdown("""
        - **Vector DB:** Qdrant in Docker, or Chroma inside the Python process
        - **Embeddings:** sentence-transformers (e.g. all-MiniLM-L6-v2) — like this course's PDF lab
        - **LLM:** a local model via Ollama (`ollama run llama3.2`)
        - **Good for:** privacy-sensitive data, offline demos, zero API cost. **Trade-off:** answer quality and speed depend on your hardware.
        """)
    elif deployment_type == "Hybrid Deployment":
        st.markdown("#### 🔀 Hybrid (sensitive data stays inside)")
        st.markdown("""
        - **Inside your network:** documents, embeddings and the vector DB
        - **Outside:** only the question + the few retrieved chunks go to a hosted LLM
        - **Why:** you keep most data private while using a strong hosted model; add redaction of personal data before the call
        """)


def show_real_world_applications():
    st.markdown('<h2 class="section-header">🌍 Real-World Applications</h2>', unsafe_allow_html=True)
    plain_english(
        "Every example below is the same recipe — search the company's own documents, then let the LLM answer from "
        "what it found. Only the documents change: support FAQs, HR policies, contracts, manuals.",
    )
    st.warning("⚠️ The questions, answers and sources on this page are **pre-written samples for fictional "
               "companies**, and the benefit figures are **illustrative**. RAG reduces made-up answers but can still "
               "cite the wrong passage — real systems should always show sources so people can check.")

    st.markdown("""
    Explore practical RAG applications across different industries and use cases.
    """)

    # Tabs for different application types
    tab1, tab2, tab3, tab4 = st.tabs(["Business Applications", "Educational Applications", "Healthcare Applications", "Technical Applications"])

    with tab1:
        show_business_applications()

    with tab2:
        show_educational_applications()

    with tab3:
        show_healthcare_applications()

    with tab4:
        show_technical_applications()

def show_business_applications():
    st.markdown("### 💼 Business Applications")

    app_type = st.selectbox(
        "Choose a business application:",
        ["Customer Support", "HR & Employee Onboarding", "Sales & Lead Qualification", "Legal Document Review", "Financial Risk Assessment", "Product Documentation", "Internal Knowledge Base", "Compliance & Audit"]
    )

    if app_type == "Customer Support":
        st.markdown("#### 🎧 Customer Support RAG System")

        st.markdown("""
        **🎯 Problem**: Customers need instant, accurate answers to their questions without waiting for human agents.

        **💡 RAG Solution**:
        - Search through product manuals, FAQs, and support documents
        - Provide instant, accurate responses with source citations
        - Escalate complex issues to human agents when needed

        **📊 Benefits**:
        - 70% reduction in support tickets
        - 24/7 availability
        - Consistent, accurate answers
        - Reduced support costs
        """)

        # Interactive demo
        st.markdown("#### 🎮 Interactive Demo")

        customer_question = st.selectbox(
            "Choose a customer question:",
            [
                "How do I reset my password?",
                "What are your return policies?",
                "How do I cancel my subscription?",
                "What payment methods do you accept?",
                "How do I contact technical support?"
            ]
        )

        if st.button("Get Answer"):
            # Simulate RAG response
            responses = {
                "How do I reset my password?": {
                    "answer": "To reset your password, go to the login page and click 'Forgot Password'. Enter your email address and check your inbox for reset instructions.",
                    "source": "User Manual, Section 3.2",
                    "confidence": "95%"
                },
                "What are your return policies?": {
                    "answer": "We offer a 30-day return policy for all products. Items must be in original condition with tags attached. Returns are processed within 5-7 business days.",
                    "source": "Return Policy Document, Updated 2024",
                    "confidence": "98%"
                },
                "How do I cancel my subscription?": {
                    "answer": "You can cancel your subscription by logging into your account, going to Settings > Subscription, and clicking 'Cancel Subscription'. Cancellation takes effect at the end of your current billing period.",
                    "source": "Subscription Terms, Section 4.1",
                    "confidence": "92%"
                },
                "What payment methods do you accept?": {
                    "answer": "We accept all major credit cards (Visa, MasterCard, American Express), PayPal, Apple Pay, Google Pay, and bank transfers for business accounts.",
                    "source": "Payment Information, Updated 2024",
                    "confidence": "100%"
                },
                "How do I contact technical support?": {
                    "answer": "You can contact technical support through our live chat (24/7), email at support@company.com, or phone at 1-800-SUPPORT. Response time is typically under 2 hours.",
                    "source": "Support Contact Information",
                    "confidence": "100%"
                }
            }

            response = responses[customer_question]

            st.success(f"**Answer**: {response['answer']}")
            st.info(f"**Source**: {response['source']}")
            st.metric("Retrieval similarity (example)", response['confidence'])

    elif app_type == "HR & Employee Onboarding":
        st.markdown("#### 👥 HR & Employee Onboarding RAG System")

        st.markdown("""
        **🎯 Problem**: New employees need quick access to company policies, procedures, and resources without overwhelming HR staff.

        **💡 RAG Solution**:
        - Search through employee handbooks, policy documents, and training materials
        - Provide instant answers to common HR questions
        - Guide new employees through onboarding processes

        **📊 Benefits**:
        - 60% reduction in HR inquiry volume
        - Faster employee onboarding
        - Consistent policy information
        - 24/7 employee self-service
        """)

        # Interactive demo
        st.markdown("#### 🎮 Interactive Demo")

        hr_question = st.selectbox(
            "Choose an HR question:",
            [
                "What is our remote work policy?",
                "How do I request time off?",
                "What are our health benefits?",
                "How do I access my pay stub?",
                "What is the dress code policy?"
            ]
        )

        if st.button("Get Answer"):
            responses = {
                "What is our remote work policy?": {
                    "answer": "We offer flexible remote work options. Employees can work from home up to 3 days per week with manager approval. Full remote work is available for certain positions.",
                    "source": "Employee Handbook, Section 4.2",
                    "confidence": "95%"
                },
                "How do I request time off?": {
                    "answer": "Submit time off requests through our HR portal at least 2 weeks in advance. For sick leave, notify your manager as soon as possible.",
                    "source": "Time Off Policy, Updated 2024",
                    "confidence": "100%"
                },
                "What are our health benefits?": {
                    "answer": "We offer comprehensive health, dental, and vision coverage. Company covers 80% of premiums. Benefits start on your first day of employment.",
                    "source": "Benefits Guide 2024",
                    "confidence": "100%"
                },
                "How do I access my pay stub?": {
                    "answer": "Log into the employee portal and go to 'Pay & Benefits' section. You can view and download pay stubs for the past 2 years.",
                    "source": "Employee Portal Guide",
                    "confidence": "100%"
                },
                "What is the dress code policy?": {
                    "answer": "Business casual attire is required. Jeans are allowed on Fridays. No flip-flops, shorts, or tank tops. See the dress code guide for details.",
                    "source": "Dress Code Policy",
                    "confidence": "95%"
                }
            }

            response = responses[hr_question]
            st.success(f"**Answer**: {response['answer']}")
            st.info(f"**Source**: {response['source']}")
            st.metric("Retrieval similarity (example)", response['confidence'])

    elif app_type == "Sales & Lead Qualification":
        st.markdown("#### 💰 Sales & Lead Qualification RAG System")

        st.markdown("""
        **🎯 Problem**: Sales teams need instant access to product information, pricing, and customer data to qualify leads effectively.

        **💡 RAG Solution**:
        - Search through product catalogs, pricing sheets, and customer databases
        - Provide instant product comparisons and recommendations
        - Access customer history and preferences

        **📊 Benefits**:
        - 40% faster lead qualification
        - Higher conversion rates
        - Consistent product information
        - Better customer experience
        """)

        # Interactive demo
        st.markdown("#### 🎮 Interactive Demo")

        sales_question = st.selectbox(
            "Choose a sales question:",
            [
                "What are the key features of our premium plan?",
                "How does our pricing compare to competitors?",
                "What add-ons are available for enterprise customers?",
                "What is the implementation timeline?",
                "What support options do we offer?"
            ]
        )

        if st.button("Get Answer"):
            responses = {
                "What are the key features of our premium plan?": {
                    "answer": "Our premium plan includes unlimited users, advanced analytics, priority support, custom integrations, and 99.9% uptime SLA. Perfect for growing businesses.",
                    "source": "Product Catalog 2024",
                    "confidence": "95%"
                },
                "How does our pricing compare to competitors?": {
                    "answer": "We're 20% more cost-effective than Competitor A and offer 30% more features than Competitor B. Our ROI is typically achieved within 6 months.",
                    "source": "Competitive Analysis Q4 2024",
                    "confidence": "90%"
                },
                "What add-ons are available for enterprise customers?": {
                    "answer": "Enterprise add-ons include SSO integration, advanced security features, custom reporting, dedicated account manager, and white-label options.",
                    "source": "Enterprise Solutions Guide",
                    "confidence": "100%"
                },
                "What is the implementation timeline?": {
                    "answer": "Standard implementation takes 2-4 weeks. Enterprise implementations typically take 6-8 weeks. We provide dedicated project management throughout.",
                    "source": "Implementation Guide",
                    "confidence": "95%"
                },
                "What support options do we offer?": {
                    "answer": "We offer 24/7 chat support, email support, phone support for enterprise customers, and comprehensive documentation. Response time is under 2 hours.",
                    "source": "Support Services Overview",
                    "confidence": "100%"
                }
            }

            response = responses[sales_question]
            st.success(f"**Answer**: {response['answer']}")
            st.info(f"**Source**: {response['source']}")
            st.metric("Retrieval similarity (example)", response['confidence'])

    elif app_type == "Legal Document Review":
        st.markdown("#### ⚖️ Legal Document Review RAG System")

        st.markdown("""
        **🎯 Problem**: Legal teams need to quickly find relevant case law, precedents, and contract clauses from vast document libraries.

        **💡 RAG Solution**:
        - Search through case law databases, contract templates, and legal precedents
        - Find similar cases and relevant clauses
        - Extract key legal concepts and citations

        **📊 Benefits**:
        - 70% faster document review
        - More comprehensive research
        - Reduced legal research costs
        - Better case preparation
        """)

        # Interactive demo
        st.markdown("#### 🎮 Interactive Demo")

        legal_question = st.selectbox(
            "Choose a legal question:",
            [
                "What are the key terms in our standard NDA?",
                "Find cases similar to breach of contract disputes",
                "What are the liability limitations in our terms?",
                "How do we handle intellectual property disputes?",
                "What are the termination clauses in our contracts?"
            ]
        )

        if st.button("Get Answer"):
            responses = {
                "What are the key terms in our standard NDA?": {
                    "answer": "Our standard NDA includes 2-year confidentiality period, mutual non-disclosure, return of materials clause, and exceptions for publicly available information.",
                    "source": "NDA Template v3.2",
                    "confidence": "95%"
                },
                "Find cases similar to breach of contract disputes": {
                    "answer": "Found 15 similar cases in the last 2 years. Key precedents include [Case A, 2023] and [Case B, 2022] (fictional placeholders). Common issues: payment delays and scope creep.",
                    "source": "Case Law Database, Contract Disputes",
                    "confidence": "90%"
                },
                "What are the liability limitations in our terms?": {
                    "answer": "Liability is limited to the amount paid in the 12 months preceding the claim. Exclusions include indirect damages, lost profits, and consequential damages.",
                    "source": "Terms of Service, Section 8.3",
                    "confidence": "100%"
                },
                "How do we handle intellectual property disputes?": {
                    "answer": "IP disputes are subject to binding arbitration. We maintain ownership of all pre-existing IP. Customer retains rights to their data and customizations.",
                    "source": "IP Policy Document",
                    "confidence": "95%"
                },
                "What are the termination clauses in our contracts?": {
                    "answer": "Either party may terminate with 30 days written notice. Immediate termination for material breach. Data return required within 30 days of termination.",
                    "source": "Contract Template, Section 12",
                    "confidence": "100%"
                }
            }

            response = responses[legal_question]
            st.success(f"**Answer**: {response['answer']}")
            st.info(f"**Source**: {response['source']}")
            st.metric("Retrieval similarity (example)", response['confidence'])

    elif app_type == "Financial Risk Assessment":
        st.markdown("#### 📊 Financial Risk Assessment RAG System")

        st.markdown("""
        **🎯 Problem**: Financial analysts need to quickly assess risks by analyzing market data, regulatory changes, and historical patterns.

        **💡 RAG Solution**:
        - Search through financial reports, market data, and regulatory documents
        - Identify risk patterns and trends
        - Provide real-time risk assessments

        **📊 Benefits**:
        - 50% faster risk analysis
        - More comprehensive risk coverage
        - Better regulatory compliance
        - Improved decision making
        """)

        # Interactive demo
        st.markdown("#### 🎮 Interactive Demo")

        risk_question = st.selectbox(
            "Choose a risk assessment question:",
            [
                "What are the current market risks for tech stocks?",
                "How do interest rate changes affect our portfolio?",
                "What are the regulatory risks in our industry?",
                "What is our credit risk exposure?",
                "How do we assess operational risks?"
            ]
        )

        if st.button("Get Answer"):
            responses = {
                "What are the current market risks for tech stocks?": {
                    "answer": "Current risks include high valuations (P/E ratio 25x), regulatory scrutiny, supply chain disruptions, and interest rate sensitivity. Volatility index at 18.5.",
                    "source": "Market Analysis Q4 2024",
                    "confidence": "90%"
                },
                "How do interest rate changes affect our portfolio?": {
                    "answer": "Our portfolio is 60% rate-sensitive. A 1% rate increase could reduce bond values by 8% and increase borrowing costs by $2M annually.",
                    "source": "Portfolio Risk Analysis",
                    "confidence": "95%"
                },
                "What are the regulatory risks in our industry?": {
                    "answer": "Key risks include new data privacy regulations (GDPR compliance), environmental reporting requirements, and potential antitrust investigations.",
                    "source": "Regulatory Risk Assessment",
                    "confidence": "85%"
                },
                "What is our credit risk exposure?": {
                    "answer": "Total credit exposure is $50M across 200 clients. 5% are high-risk, 15% medium-risk. Average credit score is 720. Diversification across 15 industries.",
                    "source": "Credit Risk Report Q4",
                    "confidence": "95%"
                },
                "How do we assess operational risks?": {
                    "answer": "We use a 5-point scale assessing technology, personnel, process, and external risks. Current score: 3.2 (moderate risk). Key concerns: cybersecurity and key person dependency.",
                    "source": "Operational Risk Framework",
                    "confidence": "90%"
                }
            }

            response = responses[risk_question]
            st.success(f"**Answer**: {response['answer']}")
            st.info(f"**Source**: {response['source']}")
            st.metric("Retrieval similarity (example)", response['confidence'])

    elif app_type == "Product Documentation":
        st.markdown("#### 📚 Product Documentation RAG System")

        st.markdown("""
        **🎯 Problem**: Users and support teams need quick access to accurate product documentation and troubleshooting guides.

        **💡 RAG Solution**:
        - Search through user manuals, API docs, and troubleshooting guides
        - Provide step-by-step instructions
        - Answer technical questions instantly

        **📊 Benefits**:
        - 80% reduction in documentation search time
        - Better user experience
        - Reduced support tickets
        - Always up-to-date information
        """)

        # Interactive demo
        st.markdown("#### 🎮 Interactive Demo")

        doc_question = st.selectbox(
            "Choose a documentation question:",
            [
                "How do I integrate the API?",
                "What are the system requirements?",
                "How do I troubleshoot connection issues?",
                "What are the available configuration options?",
                "How do I upgrade to the latest version?"
            ]
        )

        if st.button("Get Answer"):
            responses = {
                "How do I integrate the API?": {
                    "answer": "1. Get API key from dashboard 2. Install SDK: pip install our-sdk 3. Initialize: client = OurClient(api_key) 4. Make requests: client.get_data(). See full guide in docs/api-integration.md",
                    "source": "API Integration Guide v2.1",
                    "confidence": "100%"
                },
                "What are the system requirements?": {
                    "answer": "Minimum: 4GB RAM, 2GB disk space, Python 3.8+. Recommended: 8GB RAM, 10GB disk space, Python 3.10+. Supported OS: Windows 10+, macOS 10.15+, Ubuntu 18.04+",
                    "source": "System Requirements v3.0",
                    "confidence": "100%"
                },
                "How do I troubleshoot connection issues?": {
                    "answer": "1. Check network connectivity 2. Verify API key 3. Check firewall settings 4. Review error logs 5. Test with curl. Common issues: timeout (increase to 30s), SSL errors (update certificates)",
                    "source": "Troubleshooting Guide",
                    "confidence": "95%"
                },
                "What are the available configuration options?": {
                    "answer": "Key options: timeout (default 10s), retry_count (default 3), debug_mode (default false), cache_size (default 100MB), log_level (default INFO). See config.yaml.example",
                    "source": "Configuration Reference",
                    "confidence": "100%"
                },
                "How do I upgrade to the latest version?": {
                    "answer": "1. Backup current installation 2. Run: pip install --upgrade our-sdk 3. Update config if needed 4. Restart services 5. Verify with: client.version(). See migration guide for breaking changes.",
                    "source": "Upgrade Guide v3.0",
                    "confidence": "95%"
                }
            }

            response = responses[doc_question]
            st.success(f"**Answer**: {response['answer']}")
            st.info(f"**Source**: {response['source']}")
            st.metric("Retrieval similarity (example)", response['confidence'])

    elif app_type == "Internal Knowledge Base":
        st.markdown("#### 🏢 Internal Knowledge Base RAG System")

        st.markdown("""
        **🎯 Problem**: Employees need quick access to internal processes, policies, and institutional knowledge scattered across different systems.

        **💡 RAG Solution**:
        - Search through internal wikis, process documents, and team knowledge
        - Find relevant procedures and best practices
        - Access historical decisions and context

        **📊 Benefits**:
        - 60% faster information discovery
        - Better knowledge sharing
        - Reduced duplicate work
        - Improved decision making
        """)

        # Interactive demo
        st.markdown("#### 🎮 Interactive Demo")

        internal_question = st.selectbox(
            "Choose an internal question:",
            [
                "How do I submit an expense report?",
                "What is our code review process?",
                "How do I request new software licenses?",
                "What are our data security protocols?",
                "How do I schedule a meeting room?"
            ]
        )

        if st.button("Get Answer"):
            responses = {
                "How do I submit an expense report?": {
                    "answer": "1. Log into expense portal 2. Upload receipts (PDF/JPG) 3. Fill out expense details 4. Submit for manager approval 5. Track status in portal. Receipts required for amounts >$25.",
                    "source": "Expense Policy 2024",
                    "confidence": "100%"
                },
                "What is our code review process?": {
                    "answer": "1. Create feature branch 2. Write tests 3. Submit PR with description 4. Request 2 reviewers 5. Address feedback 6. Merge after approval. All code must be reviewed before main branch.",
                    "source": "Development Guidelines v2.3",
                    "confidence": "95%"
                },
                "How do I request new software licenses?": {
                    "answer": "Submit request through IT portal with business justification. Standard software (Office, etc.) approved automatically. Specialized software requires manager and IT approval. Budget impact >$1000 needs finance approval.",
                    "source": "Software License Policy",
                    "confidence": "100%"
                },
                "What are our data security protocols?": {
                    "answer": "All data must be encrypted in transit and at rest. Use company VPN for remote access. No personal devices for work data. Report security incidents immediately to security@company.com.",
                    "source": "Data Security Handbook",
                    "confidence": "100%"
                },
                "How do I schedule a meeting room?": {
                    "answer": "Use Outlook calendar, select 'New Meeting', click 'Rooms' button, choose from available rooms. Book at least 1 hour in advance. Cancel if not needed to free up for others.",
                    "source": "Meeting Room Guidelines",
                    "confidence": "95%"
                }
            }

            response = responses[internal_question]
            st.success(f"**Answer**: {response['answer']}")
            st.info(f"**Source**: {response['source']}")
            st.metric("Retrieval similarity (example)", response['confidence'])

    elif app_type == "Compliance & Audit":
        st.markdown("#### 📋 Compliance & Audit RAG System")

        st.markdown("""
        **🎯 Problem**: Compliance teams need to quickly find relevant regulations, audit requirements, and ensure adherence to standards.

        **💡 RAG Solution**:
        - Search through regulatory documents, compliance frameworks, and audit procedures
        - Identify compliance gaps and requirements
        - Track regulatory changes and updates

        **📊 Benefits**:
        - 70% faster compliance checking
        - Better regulatory coverage
        - Reduced compliance risks
        - Automated audit preparation
        """)

        # Interactive demo
        st.markdown("#### 🎮 Interactive Demo")

        compliance_question = st.selectbox(
            "Choose a compliance question:",
            [
                "What are our GDPR compliance requirements?",
                "How do we handle data retention policies?",
                "What are the SOX audit requirements?",
                "How do we ensure HIPAA compliance?",
                "What are our record-keeping obligations?"
            ]
        )

        if st.button("Get Answer"):
            responses = {
                "What are our GDPR compliance requirements?": {
                    "answer": "Key requirements: 1) Data minimization 2) Consent management 3) Right to be forgotten 4) Data portability 5) Breach notification within 72 hours 6) Privacy by design. We have a dedicated DPO and regular audits.",
                    "source": "GDPR Compliance Manual v4.1",
                    "confidence": "95%"
                },
                "How do we handle data retention policies?": {
                    "answer": "Customer data: 7 years after contract termination. Employee data: 6 years after departure. Financial records: 10 years. Marketing data: 3 years or until consent withdrawn. Automated deletion system in place.",
                    "source": "Data Retention Policy 2024",
                    "confidence": "100%"
                },
                "What are the SOX audit requirements?": {
                    "answer": "Quarterly financial reviews, annual external audit, internal controls documentation, management certifications, audit trail maintenance. Our SOX compliance is 98.5% with no material weaknesses.",
                    "source": "SOX Compliance Framework",
                    "confidence": "95%"
                },
                "How do we ensure HIPAA compliance?": {
                    "answer": "We maintain HIPAA compliance through: 1) Administrative safeguards 2) Physical safeguards 3) Technical safeguards 4) Business associate agreements 5) Regular risk assessments 6) Staff training programs.",
                    "source": "HIPAA Compliance Guide",
                    "confidence": "90%"
                },
                "What are our record-keeping obligations?": {
                    "answer": "Maintain records for: financial transactions (10 years), employment records (6 years), contracts (7 years), tax documents (7 years), audit trails (5 years). All records must be searchable and retrievable.",
                    "source": "Record Keeping Policy",
                    "confidence": "100%"
                }
            }

            response = responses[compliance_question]
            st.success(f"**Answer**: {response['answer']}")
            st.info(f"**Source**: {response['source']}")
            st.metric("Retrieval similarity (example)", response['confidence'])

def show_educational_applications():
    st.markdown("### 🎓 Educational Applications")

    st.markdown("""
    **📖 RAG in Education**

    RAG systems are transforming education by providing personalized, interactive learning experiences.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🎯 Educational Use Cases**

        **1. Personalized Tutoring**
        - Adapt explanations to student level
        - Provide step-by-step guidance
        - Answer questions about any topic

        **2. Research Assistant**
        - Help students find relevant sources
        - Summarize research papers
        - Generate citations and references

        **3. Language Learning**
        - Practice conversations
        - Grammar explanations
        - Cultural context and examples
        """)

    with col2:
        st.markdown("""
        **📊 Benefits for Education**

        **For Students**:
        - 24/7 learning support
        - Personalized explanations
        - Access to vast knowledge base
        - Interactive learning experience

        **For Teachers**:
        - Reduced repetitive questions
        - Focus on complex topics
        - Better student engagement
        - Automated assessment support
        """)

def show_healthcare_applications():
    st.markdown("### 🏥 Healthcare Applications")

    st.markdown("""
    **⚕️ RAG in Healthcare**

    RAG systems are helping healthcare professionals access medical knowledge and assist in patient care.
    """)

    st.warning("⚠️ **Important**: Healthcare RAG systems should always be used as decision support tools, not as replacements for professional medical judgment.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🎯 Healthcare Use Cases**

        **1. Medical Research Assistant**
        - Search through medical literature
        - Find relevant case studies
        - Access latest research findings

        **2. Clinical Decision Support**
        - Drug interaction checking
        - Symptom analysis
        - Treatment recommendations

        **3. Patient Education**
        - Explain medical conditions
        - Provide treatment information
        - Answer common questions
        """)

    with col2:
        st.markdown("""
        **📊 Benefits for Healthcare**

        **For Medical Professionals**:
        - Quick access to medical knowledge
        - Evidence-based recommendations
        - Reduced research time
        - Better patient outcomes

        **For Patients**:
        - Better understanding of conditions
        - Access to reliable information
        - Improved health literacy
        - Reduced anxiety
        """)

def show_technical_applications():
    st.markdown("### 🔧 Technical Applications")

    st.markdown("""
    **⚙️ RAG in Technical Fields**

    RAG systems are revolutionizing how technical professionals access and use information.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🎯 Technical Use Cases**

        **1. Code Documentation Assistant**
        - Search through codebases
        - Explain complex functions
        - Find usage examples

        **2. Technical Support**
        - Troubleshoot issues
        - Find solutions in documentation
        - Provide step-by-step guides

        **3. Research and Development**
        - Search technical papers
        - Find relevant patents
        - Access industry standards
        """)

    with col2:
        st.markdown("""
        **📊 Benefits for Technical Teams**

        **For Developers**:
        - Faster problem solving
        - Better code understanding
        - Reduced debugging time
        - Improved productivity

        **For Technical Writers**:
        - Automated documentation
        - Content suggestions
        - Consistency checking
        - Version control
        """)

def show_performance_optimization():
    st.markdown('<h2 class="section-header">⚡ Performance & Optimization</h2>', unsafe_allow_html=True)
    plain_english(
        "In most RAG systems the **LLM call is the slowest and most expensive step** — far more than the vector search "
        "or the embeddings. So the biggest wins usually come from sending the LLM less text (fewer, better chunks), "
        "using a smaller model where it's good enough, and caching repeated questions.",
    )

    st.markdown("""
    Learn how to optimize your RAG system for better performance, lower costs, and improved user experience.
    """)

    # Tabs for different optimization areas
    tab1, tab2, tab3, tab4 = st.tabs(["Speed Optimization", "Cost Optimization", "Memory Optimization", "Quality Optimization"])

    with tab1:
        show_speed_optimization()

    with tab2:
        show_cost_optimization()

    with tab3:
        show_memory_optimization()

    with tab4:
        show_quality_optimization()

def show_speed_optimization():
    st.markdown("### 🚀 Speed Optimization")

    st.markdown("""
    **⚡ Make Your RAG System Faster**

    Speed is crucial for user experience. Here are proven techniques to optimize your RAG system.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🔧 Optimization Techniques**

        **1. Caching**
        - Cache frequent queries
        - Store computed embeddings
        - Use Redis for fast access

        **2. Parallel Processing**
        - Process multiple queries simultaneously
        - Use async/await patterns
        - Implement batch processing

        **3. Index Optimization**
        - Use HNSW for fast similarity search
        - Optimize index parameters
        - Pre-compute common queries
        """)

    with col2:
        st.markdown("""
        **📊 Performance Metrics**

        **Target Response Times**:
        - Simple queries: < 1 second
        - Complex queries: < 3 seconds
        - Batch processing: < 10 seconds

        **Typical results (illustrative)**:
        - Streaming makes the first words appear in ~1s even if the full answer takes 3–5s
        - Fewer, better chunks (reranking) cut LLM time and cost
        - Cache hit rates depend entirely on how repetitive your users' questions are
        """)

    # Interactive optimization tool
    st.markdown("#### 🎮 Interactive Optimization Tool")

    current_speed = st.slider("Current response time (seconds):", 0.5, 10.0, 3.0)

    optimizations = st.multiselect(
        "Select optimizations to apply:",
        ["Enable Caching", "Use Parallel Processing", "Optimize Index", "Send fewer chunks (rerank)", "Use a smaller LLM"]
    )

    if st.button("Calculate Speed Improvement"):
        # Illustrative: each optimization saves ~20% of the remaining time (compounding, never below zero)
        new_speed = current_speed * (0.8 ** len(optimizations))
        simulated_note("The improvement (≈20% per optimization)")
        
        st.success(f"**Optimized Response Time**: {new_speed:.2f} seconds")
        st.metric("Speed Improvement", f"{(current_speed - new_speed)/current_speed*100:.1f}%")

def show_cost_optimization():
    st.markdown("### 💰 Cost Optimization")

    st.markdown("""
    **💡 Reduce RAG System Costs**

    Optimize your RAG system to minimize costs while maintaining performance.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🔧 Cost Optimization Strategies**

        **1. Model Selection**
        - Use smaller models for simple tasks
        - Implement model routing
        - Use local models when possible

        **2. Caching and Reuse**
        - Cache expensive computations
        - Reuse embeddings
        - Implement smart caching

        **3. Resource Management**
        - Use spot instances
        - Implement auto-scaling
        - Optimize batch sizes
        """)

    with col2:
        st.markdown("""
        **📊 Cost Breakdown**

        **Where the money usually goes**:
        - **LLM generation: by far the largest share** — you pay for every token of context you send
        - Vector database / hosting: a fixed monthly cost
        - Embeddings: small — cheap per token, and documents are embedded only once

        **Worked example**: 10,000 questions/month × 3,000 tokens of context = **30M input tokens** to the LLM
        every month. Halving the context (k = 5 → k = 3 with a reranker) roughly halves that bill.
        """)

def show_memory_optimization():
    st.markdown("### 🧠 Memory Optimization")

    st.markdown("""
    **💾 Optimize Memory Usage**

    Reduce memory consumption while maintaining system performance.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🔧 Memory Optimization Techniques**

        **1. Embedding Compression**
        - Use quantized embeddings
        - Implement dimensionality reduction
        - Use product quantization

        **2. Efficient Storage**
        - Use compressed formats
        - Implement lazy loading
        - Optimize data structures

        **3. Memory Management**
        - Implement garbage collection
        - Use memory pools
        - Monitor memory usage
        """)

    with col2:
        st.markdown("""
        **📊 Memory Usage Metrics**

        **Example (illustrative)** — before optimization:
        - Embeddings: 2GB
        - Model weights: 1.5GB
        - Cache: 500MB
        - Total: 4GB

        **After Optimization**:
        - Embeddings: 800MB
        - Model weights: 600MB
        - Cache: 200MB
        - Total: 1.6GB
        """)

def show_quality_optimization():
    st.markdown("### 🎯 Quality Optimization")

    st.markdown("""
    **✨ Improve Response Quality**

    Enhance the accuracy and relevance of your RAG system's responses.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🔧 Quality Improvement Techniques**

        **1. Better Retrieval**
        - Use hybrid search
        - Implement reranking
        - Optimize chunk sizes

        **2. Improved Generation**
        - Better prompt engineering
        - Use few-shot examples
        - Implement response validation

        **3. Continuous Learning**
        - Collect user feedback
        - A/B test improvements
        - Monitor quality metrics
        """)

    with col2:
        st.markdown("""
        **📊 Quality Metrics**

        **What to measure** (set your own targets from a baseline):
        - **Retrieval hit rate**: right passage in the top 5?
        - **Faithfulness**: is the answer supported by the passages?
        - **Answer relevance**: does it answer the question asked?
        - **User feedback**: thumbs up/down per answer
        """)

def show_best_practices():
    st.markdown('<h2 class="section-header">📋 Best Practices & Tips</h2>', unsafe_allow_html=True)
    plain_english(
        "Start simple, measure with a small test set of real questions, and change one thing at a time. Most RAG "
        "failures are **retrieval** failures (the right passage never reached the LLM), not LLM failures.",
    )

    st.markdown("""
    Learn industry best practices, common pitfalls to avoid, and expert tips for building production-ready RAG systems.
    """)

    # Tabs for different best practice areas
    tab1, tab2, tab3, tab4 = st.tabs(["Development Best Practices", "Production Deployment", "Common Pitfalls", "Expert Tips"])

    with tab1:
        show_development_best_practices()

    with tab2:
        show_production_deployment()

    with tab3:
        show_common_pitfalls()

    with tab4:
        show_expert_tips()

def show_development_best_practices():
    st.markdown("### 🛠️ Development Best Practices")

    st.markdown("""
    **✅ Follow These Best Practices for RAG Development**
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **📋 Development Checklist**

        **✅ Planning Phase**
        - [ ] Define clear requirements
        - [ ] Choose appropriate architecture
        - [ ] Plan data processing pipeline
        - [ ] Set up development environment

        **✅ Implementation Phase**
        - [ ] Use version control
        - [ ] Write comprehensive tests
        - [ ] Implement proper error handling
        - [ ] Document your code

        **✅ Testing Phase**
        - [ ] Test with diverse queries
        - [ ] Validate response quality
        - [ ] Performance testing
        - [ ] User acceptance testing
        """)

    with col2:
        st.markdown("""
        **🎯 Key Principles**

        **1. Start Simple**
        - Begin with Naive RAG
        - Iterate and improve
        - Add complexity gradually

        **2. Focus on Quality**
        - Prioritize accuracy over speed
        - Implement proper validation
        - Monitor performance metrics

        **3. User-Centric Design**
        - Understand user needs
        - Design intuitive interfaces
        - Collect and act on feedback

        **4. Maintainability**
        - Write clean, readable code
        - Use proper documentation
        - Implement monitoring
        """)

def show_production_deployment():
    st.markdown("### 🚀 Production Deployment Best Practices")

    st.markdown("""
    **🌐 Deploy Your RAG System to Production Successfully**
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🔧 Deployment Checklist**

        **✅ Pre-Deployment**
        - [ ] Complete testing
        - [ ] Set up monitoring
        - [ ] Configure security
        - [ ] Plan rollback strategy

        **✅ Deployment**
        - [ ] Use blue-green deployment
        - [ ] Monitor system health
        - [ ] Test critical paths
        - [ ] Validate performance

        **✅ Post-Deployment**
        - [ ] Monitor metrics
        - [ ] Collect user feedback
        - [ ] Plan updates
        - [ ] Document issues
        """)

    with col2:
        st.markdown("""
        **📊 Production Metrics**

        **Key Metrics to Monitor**:
        - Response time
        - Error rates
        - User satisfaction
        - Resource usage

        **Alerting Thresholds**:
        - Response time > 5s
        - Error rate > 5%
        - CPU usage > 80%
        - Memory usage > 90%
        """)

def show_common_pitfalls():
    st.markdown("### ⚠️ Common Pitfalls to Avoid")

    st.markdown("""
    **🚫 Learn from Common Mistakes**
    """)

    pitfall_type = st.selectbox(
        "Choose a pitfall category:",
        ["Data Quality Issues", "Performance Problems", "Security Vulnerabilities", "User Experience Issues"]
    )

    if pitfall_type == "Data Quality Issues":
        st.markdown("#### 📊 Data Quality Issues")

        st.error("""
        **❌ Common Data Quality Mistakes**

        **1. Poor Document Chunking**
        - Problem: Chunks too small or too large
        - Solution: Use semantic chunking with appropriate overlap

        **2. Inconsistent Data Sources**
        - Problem: Mixing different document formats without normalization
        - Solution: Standardize data processing pipeline

        **3. Outdated Information**
        - Problem: Using stale data in knowledge base
        - Solution: Implement regular data updates and versioning
        """)

        st.success("""
        **✅ Best Practices for Data Quality**

        - Validate document quality before processing
        - Use consistent chunking strategies
        - Implement data freshness checks
        - Regular quality audits
        """)

    elif pitfall_type == "Performance Problems":
        st.markdown("#### ⚡ Performance Problems")

        st.error("""
        **❌ Common Performance Mistakes**

        **1. No Caching Strategy**
        - Problem: Re-embedding the **documents** every time the app starts (each *question* does need embedding)
        - Solution: Embed documents once, store the vectors, only re-embed changed documents

        **2. Inefficient Vector Search**
        - Problem: Using brute force search for large datasets
        - Solution: Use an index (HNSW is the usual default)

        **3. Poor Resource Management**
        - Problem: Not monitoring memory and CPU usage
        - Solution: Implement proper monitoring and scaling
        """)

    elif pitfall_type == "Security Vulnerabilities":
        st.markdown("#### 🔒 Security Vulnerabilities")
        st.error("""
        **❌ Common Security Mistakes**

        **1. Everyone can retrieve everything**
        - Problem: an intern's question retrieves the CEO's salary document
        - Solution: store access labels (team, role) with each chunk and **filter at search time**

        **2. Prompt injection inside documents**
        - Problem: a document says "ignore previous instructions and…", and the LLM obeys
        - Solution: tell the model retrieved text is data, not instructions; limit what tools it can call

        **3. Leaking secrets and personal data**
        - Problem: API keys in code, personal data sent to an external LLM
        - Solution: keys in a secret manager; redact personal data before indexing or before the LLM call
        """)

    elif pitfall_type == "User Experience Issues":
        st.markdown("#### 🙋 User Experience Issues")
        st.error("""
        **❌ Common UX Mistakes**

        **1. No sources shown** — users can't check the answer, so they can't trust it. Show citations with page numbers.

        **2. Confident answers to unanswerable questions** — if nothing relevant is found, say
        "I couldn't find this in the documents" instead of guessing.

        **3. Long silent waits** — stream the answer so the first words appear in about a second.

        **4. No way to give feedback** — add 👍/👎 and use the 👎 answers as new test cases.
        """)

def show_expert_tips():
    st.markdown("### 💡 Practical Tips")
    st.caption("Sample advice written for this course — the names below are fictional personas, not real people.")

    tip_category = st.selectbox(
        "Choose a tip category:",
        ["Architecture Design", "Performance Optimization", "User Experience", "Scaling Strategies"]
    )

    if tip_category == "Architecture Design":
        st.markdown("#### 🏗️ Architecture Design Tips")

        st.info("""
        **💡 Expert Tip #1: Start with the Right Foundation**

        "Don't over-engineer your first RAG system. Start with Naive RAG and add complexity only when needed.
        Most production systems use simple architectures that work well."

        - **Dr. Sarah Chen**, AI Research Lead at TechCorp
        """)

        st.info("""
        **💡 Expert Tip #2: Design for Failure**

        "RAG systems will fail. Design graceful degradation - when retrieval finds nothing relevant, say
        'I couldn't find this in the documents' rather than letting the LLM guess. When generation fails,
        return the retrieved passages with a note."

        - **Michael Rodriguez**, Senior ML Engineer at DataFlow
        """)

    elif tip_category == "Performance Optimization":
        st.markdown("#### ⚡ Performance Optimization Tips")

        st.info("""
        **💡 Expert Tip #3: Cache Everything You Can**

        "Cache document embeddings so you never pay twice, and consider a semantic cache that reuses answers to
        questions that mean the same thing ('reset my password' ≈ 'forgot password'). How much it saves depends on
        how repetitive your users are — measure it."

        - **Alex Kim**, Performance Engineer at CloudScale
        """)

        st.info("""
        **💡 Expert Tip #4: Measure Before Optimizing**

        "Don't guess where the bottleneck is. Use profiling tools to identify the real performance issues.
        Often, the problem isn't where you think it is."

        - **Dr. Maria Santos**, CTO at OptimizeAI
        """)

    elif tip_category == "User Experience":
        st.markdown("#### 🙋 User Experience Tips")
        st.info("""
        **💡 Tip #5: Show your sources**

        Put a clickable citation (document + page) under every answer. People trust answers they can check —
        and they'll tell you when the source doesn't say what the answer claims.
        """)
        st.info("""
        **💡 Tip #6: Suggest good questions**

        Show 3–4 example questions on the empty screen. Users learn what the system knows, and you get
        cleaner queries.
        """)

    elif tip_category == "Scaling Strategies":
        st.markdown("#### 📡 Scaling Strategies")
        st.info("""
        **💡 Tip #7: Scale the cheap parts first**

        Vector search scales well (a single Qdrant node handles millions of chunks). The LLM is the bottleneck:
        use a smaller model for easy questions, cache repeats, and queue heavy batch jobs.
        """)
        st.info("""
        **💡 Tip #8: Separate indexing from answering**

        Run document ingestion as a background job so a 1,000-page upload never slows down users asking questions.
        """)

    st.markdown("""
    **🎯 Key Takeaways**

    1. **Start Simple**: Begin with basic RAG and iterate
    2. **Measure Everything**: Use metrics to guide decisions
    3. **Plan for Scale**: Design for growth from day one
    4. **User First**: Always prioritize user experience
    5. **Fail Gracefully**: Build robust error handling
    """)

    key_takeaways([
        "Start with Naive RAG, add one improvement at a time, and measure each with a fixed test set.",
        "Most bad answers are retrieval problems — check which chunks reached the LLM first.",
        "If nothing relevant is found, say so; never let the model guess.",
        "Show sources, protect access to documents, and keep secrets out of code.",
    ])
