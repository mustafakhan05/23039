# src Package

This Python package contains the core modules for the CEP Agentic Hybrid RAG system, organized into specialized sub-packages.

## Sub-Packages

| Sub-Package | Description | Key Modules |
|-------------|-------------|-------------|
| **agents** | Four-agent LangGraph state machine implementing query classification, dynamic tool selection, evidence grading, and grounded synthesis | planner, router, grader, synthesizer |
| **retrieval** | Hybrid retrieval pipeline combining dense semantic search (FAISS), sparse lexical search (BM25), reciprocal rank fusion (RRF), cross-encoder reranking, and metadata filtering | dense_index, bm25_index, rrf_fusion, cross_encoder_reranker, metadata_filter |
| **ingestion** | Document ingestion pipeline: layout-aware PDF parsing, recursive chunking with section awareness, metadata assignment, and vector/Berkeley PMID indexing | parser, chunker, ingest |
| **temporal** | Temporal conflict resolution for clinical/regulatory document corpora: superseded policy detection and effective-date-based filtering | temporal_conflict_resolver |
| **safety** | Abstention guardrail and hallucination prevention: >= 90% claim verification threshold; safe output "Insufficient verified evidence" when threshold not met | abstention_guardrail |
| **evaluation** | Three-way ablation study evaluation and 50-question golden evaluation dataset with stratified categories (single-hop, multi-hop, temporal conflict, unanswerable) | golden_dataset, metrics, ablation_study |
| **tools** | Tool implementations for dynamic router execution: hybrid_search, table_lookup, metadata_filter, abstain | hybrid_search_tool, table_lookup_tool, metadata_filter_tool, abstention_tool |
| **tracing** | Structured JSON execution traces for full observability of the agentic RAG workflow: captures plan, retrieval, reflection, synthesis, and metrics | execution_trace |

## Package Overview

The `src` package implements a complete Agentic RAG system with the following architecture:

1. **Agent Orchestration**: LangGraph state machine with 4 specialized nodes (planner → router → grader → synthesizer) with conditional branching and max 3 reflection iterations
2. **Hybrid Retrieval**: Dense (FAISS) + Sparse (BM25) → RRF (k=60) → Cross-encoder rerank → Metadata filtering
3. **Knowledge Management**: PDF ingestion with rich metadata + temporal conflict resolution
4. **Safety Guardrails**: >= 90% claim verification threshold; safe abstention when evidence insufficient
5. **Evaluation**: 50-question golden dataset (15+15+10+10 stratification) + three-way ablation study
6. **Local Open-Weights Only**: All operations via Ollama/vLLM; zero paid API dependencies

## Dependencies

- `faiss-cpu` for vector search
- `rank-bm25` for keyword retrieval
- `sentence-transformers` / Ollama for embeddings
- `cross-encoder` for reranking (optional, fallback available)
- `langgraph` for state machine orchestration
- `ollama` for local LLM inference

## File Layout

```
src/
├── __init__.py           # Package init, imports all sub-packages
├── agents/              # 4-agent orchestration
├── retrieval/           # 5 retrieval modules
├── ingestion/           # 3 ingestion modules
├── temporal/            # 1 temporal module
├── safety/              # 1 safety module
├── evaluation/          # 4 evaluation modules
├── tools/               # 4 tool implementations
└── tracing/             # 1 tracing module
```