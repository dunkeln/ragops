# RAGOps Bench

**RAGOps Bench** is a reusable, production-style benchmarking harness for Retrieval-Augmented Generation (RAG) systems. The project is designed to surface the real engineering challenges companies face when putting RAG into production—specifically **latency (time), retrieval relevance, and cost**—and to make those tradeoffs measurable, debuggable, and reproducible.

## Scope of the Project

RAGOps Bench is not a “chat-with-your-documents” app. Its scope is to provide tooling for **retrieval engineering** and **RAG observability**, with three core capabilities:

### 1) Ingestion & Indexing (Reproducible Artifacts)
- Structure-aware ingestion for **PDFs and Markdown** (page-aware and heading-aware chunking).
- Optional **multimodal ingestion** via image extraction and LLM-based captioning.
- Deterministic chunk IDs and rich metadata (source, page/heading, modality, index version).
- Build and persist FAISS vector indexes that can be treated as production artifacts.

### 2) Retrieval Debugging (Observability)
- Inspect top-k retrieval results with scores and provenance.
- Compare **semantic (FAISS)** vs **lexical (BM25)** vs **hybrid** retrieval.
- Surface common failure modes (e.g., poor chunking, layout issues, lexical mismatches).
- Provide structured outputs suitable for logging and analysis.

### 3) Benchmarking & Evaluation (Quality, Time, Cost)
- Run batch benchmarks over a labeled question set.
- Measure:
  - Retrieval quality (Recall@k, MRR)
  - End-to-end latency (p50/p95, per-stage breakdown: embed, search, rerank, generate)
  - Token usage and estimated cost per query.
- Produce machine-readable reports for regression testing and analysis.

## Intended Use
RAGOps Bench is meant to be used in three ways:

1. **Tuning Tool:** Experiment with chunk sizes, overlap, retrieval modes, and reranking to produce a high-quality, versioned FAISS index.
2. **Reusable Harness:** A general-purpose CLI for diagnosing and improving RAG systems across projects.
3. **Infra Component:** A retrieval layer that can be embedded inside larger systems (e.g., an APM/CloudWatch agent or runbook assistant), with telemetry emitted to DuckDB or CloudWatch for downstream analytics.

## Non-Goals
- This is not a full end-user chatbot.
- This is not a centralized SaaS RAG platform.
- This does not replace production vector databases; it focuses on evaluation and reproducibility.

## High-Level Architecture
```
Docs (PDF/MD/Images)
        ↓
Ingestion → Chunking → Embeddings → FAISS Index
        ↓
Retrieval (BM25 / FAISS / Hybrid)
        ↓
Benchmarking (Quality, Latency, Cost)
        ↓
Reports + Logs (DuckDB / CloudWatch)
```

## Roadmap (Optional)
- Add reranking backends (cross-encoder).
- Support pluggable backends (LlamaIndex, Qdrant, Milvus).
- Add lightweight FastAPI demo on top of the CLI.