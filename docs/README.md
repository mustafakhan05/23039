# Documentation

This directory contains five IEEE-style technical documentation files for the CEP Agentic Hybrid RAG project.

## Documentation Files

| File | Contents |
|------|----------|
| **architecture.md** | System architecture diagram with caption; 6-layer architecture overview |
| **implementation.md** | Detailed implementation notes; module-by-module descriptions; code snippets |
| **evaluation.md** | Evaluation methodology; 50-question dataset stratification; ablation study design; metrics |
| **references.md** | Complete references section with academic and technical citations |
| **cep_requirements.md** | Mapping of all 27 mandatory CEP requirements to implemented features |

## Architecture (architecture.md)

Detailed 6-layer architecture diagram with caption showing:
- CLI/UI Layer
- Agent Orchestration (LangGraph state machine)
- Retrieval & Evidence Layer
- Knowledge Corpus
- Configuration & Evaluation
- Local Open-Weights Only
- Tracing Layer

## Implementation (implementation.md)

Module-by-module documentation:
- src/agents/ (4 agent nodes)
- src/retrieval/ (7 retrieval modules)
- src/ingestion/ (3 ingestion modules)
- src/temporal/ (1 temporal module)
- src/safety/ (1 safety module)
- src/evaluation/ (4 evaluation modules)
- src/tools/ (tool implementations)
- src/tracing/ (1 tracing module)
- app/ (Streamlit UI + FastAPI)
- datasets/ (golden dataset)
- corpus/ (knowledge corpus)

## Evaluation (evaluation.md)

Full evaluation methodology:
- 50-question golden dataset stratification (15+15+10+10)
- Three-way ablation study design
- Metrics: Recall@5, MRR, nDCG@5, faithfulness, etc.
- Error taxonomy (5 error types)
- Statistical analysis (paired t-tests, mean ± std)
- Latency-accuracy trade-off analysis
- Token usage distribution

## References (references.md)

Complete references section including:
- Academic papers on RAG and agentic systems
- Library documentation (LangGraph, FAISS, cross-encoder, Ollama)
- CEP university reference document
- Open-source software citations

## CEP Requirements Mapping (cep_requirements.md)

Maps all 27 mandatory university requirements to implemented features, showing 100% compliance.

## Usage

All documentation files are referenced from the main README.md and are available for rendering on GitHub.