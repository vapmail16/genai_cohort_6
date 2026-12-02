"""
qdrant_pdf_pipeline.py — PDF ingestion pipeline for Qdrant
===========================================================
What students learn:
  - How a real ingestion pipeline works: PDF → text → chunks → vectors → storage
  - Why we split text into chunks (embedding models have token limits)
  - Fixed-size vs sentence-aware chunking, and what "overlap" does
  - "Contextual chunking": prefixing each chunk with document/page context
  - How Sentence-Transformers turns text into a list of floats (a vector)
  - How Qdrant stores a vector alongside a payload (FULL text + metadata)
  - Hybrid collections: a dense vector AND a sparse (BM25-style) vector per point
  - Quantization: int8 compression of vectors to cut memory ~4x

Pipeline flow (also shown in the Streamlit "📦 Qdrant PDF lab"):
  PDF bytes
    └─ extract_pages_from_pdf()     → [(page_no, text), ...]
         └─ chunk_pages()            → chunks with page numbers
              └─ embed_texts()       → dense vectors (one per chunk)
              └─ sparse_encode()     → sparse keyword vectors (hybrid only)
                   └─ ingest_pdf_to_qdrant()
                        ├─ ensure_collection()   → create collection if absent
                        └─ client.upsert()       → store vectors + payload

Payload stored per point (the RAG app depends on these fields):
  text          FULL chunk text (what the LLM sees at answer time)
  text_preview  first 200 chars (for tables in the UI)
  source_file   original file name  → citations + metadata filtering
  page          1-based page number → page-level citations
  chunk_index, char_len, embed_model, chunking

Run as CLI (reads QDRANT_URL / QDRANT_API_KEY from .env):
    python qdrant_pdf_pipeline.py path/to/file.pdf [--hybrid] [--chunking sentence]
    python qdrant_pdf_pipeline.py path/to/file.pdf --qdrant-url :memory:   # no server
"""

from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Callable

from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from sparse_bm25 import sparse_encode

DENSE_NAME = "dense"   # named dense vector in hybrid collections
SPARSE_NAME = "bm25"   # named sparse vector in hybrid collections

EmbedFn = Callable[[list[str]], list[list[float]]]


# ── Client helper ────────────────────────────────────────────────────────────
def make_client(qdrant_url: str, api_key: str | None = None) -> QdrantClient:
    """
    `:memory:` → in-process Qdrant (no server, great for offline demos/tests).
    Anything else → HTTP REST (Qdrant Cloud or docker on localhost:6333).
    """
    if (qdrant_url or "").strip() == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(url=qdrant_url, api_key=api_key)


# ── Step 1: Chunking ──────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """
    Fixed-size character windows with overlap (the classic "naive" chunker).

    Why overlap? The end of chunk N and the start of chunk N+1 share `overlap`
    characters so a sentence split across a boundary still has context.
    """
    text = text.strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size - 1))
    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end >= n:
            break
        start += step
    return chunks


_SENT_SPLIT = re.compile(r"(?<=[.!?;:])\s+|\n{2,}")


def chunk_text_sentences(text: str, chunk_size: int = 400, overlap_sentences: int = 1) -> list[str]:
    """
    Sentence-aware chunking: pack whole sentences up to ~chunk_size characters.
    Never cuts a sentence in half (unless one sentence alone exceeds chunk_size).
    The last `overlap_sentences` sentences are repeated at the start of the next chunk.

    Teaching point: retrieval quality improves when each chunk is a complete thought.
    """
    text = re.sub(r"[ \t]+", " ", (text or "")).strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    for sent in sentences:
        if len(sent) > chunk_size:  # very long sentence → fall back to fixed windows
            if current:
                chunks.append(" ".join(current))
                current = []
            chunks.extend(chunk_text(sent, chunk_size, overlap=min(50, chunk_size // 4)))
            continue
        candidate = " ".join(current + [sent])
        if current and len(candidate) > chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences > 0 else []
            # If the carried-over overlap plus the new sentence is still too long, drop overlap
            if len(" ".join(current + [sent])) > chunk_size:
                current = []
        current.append(sent)
    if current:
        chunks.append(" ".join(current))
    return chunks


# ── Step 2: Extract text from a PDF (page-aware) ─────────────────────────────
def _reader(source: str | Path | BinaryIO | bytes) -> PdfReader:
    if isinstance(source, (str, Path)):
        return PdfReader(str(source))
    if isinstance(source, bytes):
        return PdfReader(BytesIO(source))
    return PdfReader(source)


def extract_pages_from_pdf(source: str | Path | BinaryIO | bytes) -> list[tuple[int, str]]:
    """Return [(page_number_1_based, page_text), ...] skipping empty pages."""
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(_reader(source).pages, start=1):
        t = page.extract_text() or ""
        if t.strip():
            pages.append((i, t))
    return pages


def extract_text_from_pdf(source: str | Path | BinaryIO | bytes) -> str:
    """Read every page of a PDF and join the text with blank lines."""
    return "\n\n".join(t for _, t in extract_pages_from_pdf(source))


def chunk_pages(
    pages: list[tuple[int, str]],
    *,
    chunking: str = "fixed",
    chunk_size: int = 400,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """Chunk page by page so every chunk keeps its page number (for citations)."""
    out: list[dict[str, Any]] = []
    for page_no, text in pages:
        if chunking == "sentence":
            parts = chunk_text_sentences(text, chunk_size=chunk_size, overlap_sentences=1)
        elif chunking == "fixed":
            parts = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        else:
            raise ValueError("chunking must be 'fixed' or 'sentence'")
        out.extend({"page": page_no, "text": p} for p in parts)
    return out


def contextualize(chunk: str, *, source_file: str, page: int) -> str:
    """
    Contextual chunking (cheap version): prepend where the chunk came from
    before embedding. Production versions (e.g. Anthropic's "Contextual
    Retrieval", 2024) ask an LLM to write a 1-2 sentence situating summary.
    The stored `text` payload stays the raw chunk; only the EMBEDDED text changes.
    """
    return f"[Document: {source_file} | Page {page}]\n{chunk}"


# ── Step 3: Embedding model (loaded ONCE per process) ────────────────────────
def default_embed_model_name() -> str:
    # all-MiniLM-L6-v2 → 384-dim vectors; fast, CPU-friendly, ~80 MB download.
    # 2026 upgrades to try: BAAI/bge-small-en-v1.5, google/embeddinggemma-300m,
    # Qwen/Qwen3-Embedding-0.6B (remember: re-ingest when you change models!)
    return "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=4)
def _cached_encoder(name: str):
    from sentence_transformers import SentenceTransformer  # heavy (PyTorch) → lazy
    return SentenceTransformer(name)


def _load_encoder(model_name: str | None = None):
    """
    Load the embedding model once and reuse it (lru_cache).
    First call downloads weights to ~/.cache/huggingface/ ; later calls are instant.
    Returns (model, resolved_name).
    """
    name = model_name or default_embed_model_name()
    return _cached_encoder(name), name


def embed_texts(
    texts: list[str],
    model_name: str | None = None,
) -> tuple[list[list[float]], int, str]:
    """
    Run text chunks through the embedding model.
    Returns (vectors, dimension, model_name). Vectors are L2-normalised so
    cosine == dot product.
    """
    model, resolved = _load_encoder(model_name)
    if not texts:
        return [], model.get_sentence_embedding_dimension(), resolved
    vectors = model.encode(
        texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True
    )
    return vectors.tolist(), int(vectors.shape[1]), resolved


# ── Result object ────────────────────────────────────────────────────────────
@dataclass
class IngestResult:
    collection_name: str
    points_upserted: int
    vector_dim: int
    model_name: str
    points_preview: list[dict[str, Any]]
    hybrid: bool = False
    chunking: str = "fixed"


# ── Qdrant collection helpers ─────────────────────────────────────────────────
def _collection_exists(client: QdrantClient, name: str) -> bool:
    return any(c.name == name for c in client.get_collections().collections)


def collection_is_hybrid(client: QdrantClient, name: str) -> bool:
    """True when the collection has a named dense vector + a sparse vector."""
    try:
        params = client.get_collection(name).config.params
    except Exception:
        return False
    return isinstance(params.vectors, dict) and bool(params.sparse_vectors)


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_dim: int,
    distance: qm.Distance = qm.Distance.COSINE,
    *,
    hybrid: bool = False,
    quantization: str | None = None,
) -> None:
    """
    Create the collection if missing.
      hybrid=False → one unnamed dense vector (classic)
      hybrid=True  → named dense vector "dense" + sparse vector "bm25" (IDF modifier)
      quantization="int8" → scalar quantization (4x smaller vectors in RAM,
                            originals kept on disk for rescoring)
    Refuses to silently mix layouts: a hybrid ingest into a dense-only collection
    raises a clear error (use a different collection name or clear it first).
    """
    if _collection_exists(client, collection_name):
        if hybrid != collection_is_hybrid(client, collection_name):
            want = "hybrid" if hybrid else "dense-only"
            raise ValueError(
                f"Collection {collection_name!r} exists with a different layout. "
                f"You asked for {want}. Use another collection name or delete it first."
            )
        return

    quant_cfg = None
    if quantization == "int8":
        quant_cfg = qm.ScalarQuantization(
            scalar=qm.ScalarQuantizationConfig(type=qm.ScalarType.INT8, quantile=0.99, always_ram=True)
        )
    elif quantization not in (None, "", "none"):
        raise ValueError("quantization must be None or 'int8'")

    dense_params = qm.VectorParams(size=vector_dim, distance=distance)
    if hybrid:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={DENSE_NAME: dense_params},
            sparse_vectors_config={SPARSE_NAME: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
            quantization_config=quant_cfg,
        )
    else:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=dense_params,
            quantization_config=quant_cfg,
        )
    # Payload index → fast metadata filtering on source_file (e.g. one tenant/doc)
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # local :memory: mode warns that indexes are no-ops
            client.create_payload_index(
                collection_name=collection_name,
                field_name="source_file",
                field_schema=qm.PayloadSchemaType.KEYWORD,
            )
    except Exception:
        pass  # local :memory: mode ignores payload indexes — fine for demos


def delete_qdrant_collection(*, qdrant_url: str, api_key: str | None, collection_name: str) -> str:
    """Drop an entire collection (all vectors + payloads)."""
    client = make_client(qdrant_url, api_key)
    if not _collection_exists(client, collection_name):
        return f"Collection {collection_name!r} does not exist — nothing to delete."
    client.delete_collection(collection_name=collection_name)
    return f"Deleted collection {collection_name!r}. You can ingest again to recreate it."


# ── Main ingest function ─────────────────────────────────────────────────────
def ingest_pdf_to_qdrant(
    pdf_source: str | Path | BinaryIO | bytes,
    *,
    qdrant_url: str = "http://localhost:6333",
    api_key: str | None = None,
    collection_name: str = "cohort_pdf_demo",
    chunk_size: int = 400,
    overlap: int = 50,
    embed_model: str | None = None,
    preview_dims: int = 12,
    source_name: str | None = None,
    chunking: str = "fixed",
    hybrid: bool = False,
    quantization: str | None = None,
    contextual: bool = False,
    client: QdrantClient | None = None,
    embed_fn: EmbedFn | None = None,
) -> IngestResult:
    """
    End-to-end: PDF → Qdrant.

    New in this version:
      - stores the FULL chunk text in payload["text"] (the RAG app sends this to the LLM)
      - stores source_file + page for citations and metadata filtering
      - chunking="sentence" for sentence-aware chunks
      - hybrid=True stores dense + sparse vectors (for hybrid search)
      - quantization="int8" compresses vectors
      - contextual=True embeds "[Document | Page] + chunk"
      - client / embed_fn can be injected (tests, :memory: demos, other models)
    """
    if source_name is None:
        source_name = Path(pdf_source).name if isinstance(pdf_source, (str, Path)) else "uploaded.pdf"

    pages = extract_pages_from_pdf(pdf_source)
    chunks = chunk_pages(pages, chunking=chunking, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError("No text extracted from PDF (empty or image-only? try OCR first)")

    texts_to_embed = [
        contextualize(c["text"], source_file=source_name, page=c["page"]) if contextual else c["text"]
        for c in chunks
    ]
    if embed_fn is not None:
        vectors = embed_fn(texts_to_embed)
        dim, model_name = len(vectors[0]), getattr(embed_fn, "model_name", "custom")
    else:
        vectors, dim, model_name = embed_texts(texts_to_embed, model_name=embed_model)

    client = client or make_client(qdrant_url, api_key)
    ensure_collection(client, collection_name, dim, hybrid=hybrid, quantization=quantization)

    points: list[qm.PointStruct] = []
    preview: list[dict[str, Any]] = []
    for i, (vec, chunk, embedded_text) in enumerate(zip(vectors, chunks, texts_to_embed)):
        pid = str(uuid.uuid4())
        text = chunk["text"]
        payload = {
            "text": text,  # FULL chunk — fixes the old 200-char truncation bug
            "text_preview": text[:200] + ("…" if len(text) > 200 else ""),
            "source_file": source_name,
            "page": chunk["page"],
            "chunk_index": i,
            "char_len": len(text),
            "embed_model": model_name,
            "chunking": chunking,
        }
        if hybrid:
            idx, vals = sparse_encode(embedded_text)
            vector: Any = {
                DENSE_NAME: vec,
                SPARSE_NAME: qm.SparseVector(indices=idx, values=vals),
            }
        else:
            vector = vec
        points.append(qm.PointStruct(id=pid, vector=vector, payload=payload))
        preview.append({
            "id": pid,
            "chunk_index": i,
            "page": chunk["page"],
            "dimensions": dim,
            "vector_first_k": vec[:preview_dims],
            "text_preview": payload["text_preview"],
        })

    # Upsert in batches — large PDFs can exceed request-size limits in one call
    for start in range(0, len(points), 256):
        client.upsert(collection_name=collection_name, points=points[start:start + 256])

    return IngestResult(
        collection_name=collection_name,
        points_upserted=len(points),
        vector_dim=dim,
        model_name=model_name,
        points_preview=preview,
        hybrid=hybrid,
        chunking=chunking,
    )


# ── Scroll helper: read stored points back out ───────────────────────────────
def scroll_points_with_vectors(
    client: QdrantClient,
    collection_name: str,
    limit: int = 20,
    *,
    with_vectors: bool = True,
) -> list[dict[str, Any]]:
    """Retrieve up to `limit` points with their raw dense vectors."""
    records, _next = client.scroll(
        collection_name=collection_name,
        limit=limit,
        with_payload=True,
        with_vectors=with_vectors,
    )
    out: list[dict[str, Any]] = []
    for r in records:
        vec = r.vector
        if isinstance(vec, dict):  # named vectors (hybrid) → pick the dense one
            vec = vec.get(DENSE_NAME) or next(
                (v for v in vec.values() if isinstance(v, list)), None
            )
        out.append({
            "id": r.id,
            "payload": r.payload or {},
            "vector": list(vec) if vec is not None else None,
            "dimensions": len(vec) if vec is not None else None,
        })
    return out


def summarize_vector(vec: list[float] | None, head: int = 16) -> dict[str, Any]:
    """First `head` floats + L2 norm (≈1.0 for normalised embeddings)."""
    if not vec:
        return {"head": [], "l2_norm": None}
    h = min(head, len(vec))
    l2 = math.sqrt(sum(x * x for x in vec))
    return {"head": vec[:h], "l2_norm": l2, "length": len(vec)}


# ── CLI ──────────────────────────────────────────────────────────────────────
def main() -> None:
    import argparse
    import os

    from vector_db_env import load_vector_db_env

    load_vector_db_env()
    parser = argparse.ArgumentParser(description="Ingest a PDF into Qdrant.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--qdrant-url", default=None, help="URL, or ':memory:' for in-process")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--chunking", choices=["fixed", "sentence"], default="fixed")
    parser.add_argument("--hybrid", action="store_true", help="store dense + sparse vectors")
    parser.add_argument("--quantization", choices=["none", "int8"], default="none")
    parser.add_argument("--contextual", action="store_true")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    q_url = args.qdrant_url or os.getenv("QDRANT_URL", "").strip() or "http://localhost:6333"
    q_key = args.api_key if args.api_key is not None else os.getenv("QDRANT_API_KEY", "").strip() or None
    default_coll = "cohort_pdf_hybrid" if args.hybrid else "cohort_pdf_demo"
    q_coll = args.collection or os.getenv("QDRANT_COLLECTION", "").strip() or default_coll

    result = ingest_pdf_to_qdrant(
        args.pdf, qdrant_url=q_url, api_key=q_key, collection_name=q_coll,
        chunk_size=args.chunk_size, overlap=args.overlap, embed_model=args.model,
        chunking=args.chunking, hybrid=args.hybrid,
        quantization=None if args.quantization == "none" else args.quantization,
        contextual=args.contextual,
    )
    print(f"Collection: {result.collection_name}  (hybrid={result.hybrid}, chunking={result.chunking})")
    print(f"Points: {result.points_upserted}  |  dim: {result.vector_dim}  |  model: {result.model_name}")
    for row in result.points_preview[:5]:
        print(row)


if __name__ == "__main__":
    main()
