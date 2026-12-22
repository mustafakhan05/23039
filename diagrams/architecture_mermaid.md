# Architecture Diagram

```mermaid
flowchart TB
    %% CLI/UI Layer
    subgraph CLI[CLI / Streamlit UI Layer]
        direction LR
        UI[User Input]
        CLI[CLI Entry Point]
    end

    %% Agent Orchestration Layer
    subgraph LangGraph[LangGraph State Machine]
        direction TB
        PL[Planner: Query Classifier & Decomposer]
        RO[Router: Dynamic Tool Selection]
        GR[Grader: Evidence Grading & Temporal Validity]
        SY[Synthesizer: Grounded Answer + Citations]
    end

    %% Retrieval & Evidence Layer
    subgraph Retrieval[Retrieval & Evidence Layer]
        direction TB
        DI[(Dense Index: FAISS)]
        BI[(BM25 Sparse Index)]
        RRF[RRF Fusion: k=60]
        CR[Cross-encoder Reranker: ms-MiniLM-L-6-v2]
        MF[Metadata Filter: date/authority/category]
    end

    %% Knowledge Corpus
    subgraph Corpus[Knowledge Corpus]
        direction TB
        RAW[Raw PDF Documents (40-60)]
        PROC[Processed Chunks (with metadata)]
    end

    %% Configuration & Evaluation
    subgraph Config[Configuration & Evaluation]
        direction TB
        ENV[.env: OLLAMA_MODEL, RRF_ALPHA, MAX_ITERATIONS]
        DATA[golden_dataset.json: 50 Q&A stratified]
        EVAL[Ablation Results & Figures]
    end

    %% Local Open-Weights Only
    subgraph Ollama[Local Open-Weights Only]
        direction TB
        EMB[Ollama Embeddings: llama3.2 / bge-m3]
        LLM[Ollama LLM: llama3.2]
    end

    %% Tracing Layer
    subgraph Tracing[JSON Execution Traces]
        direction TB
        TR[Execution Trace Generator]
    end

    %% Connections
    UI -->|Query| PL
    PL -->|Classified + Decomposed| RO
    RO -->|Tool Selection| Retrieval
    Retrieval -->|RRF + Rerank| MF
    MF -->|Filtered Chunks| GR
    GR -->|Grading Decision| LangGraph{Conditional Branch}
    LangGraph -->|Retry if insufficient| RO
    LangGraph -->|Synthesize| SY
    SY -->|Answer + Citations| UI
    GR -->|Abstain Decision| UI
    CORPUS -->|Embed & Index| EMB
    EMB -->|Vectors| DI
    EMB -->|BM25| BI
    DI & BI -->|RRF| RRF
    RRF -->|Rerank| CR
    CR -->|Reranked| GR
    ENV -->|Config| RRF
    ENV -->|Config| GR
    ENV -->|Config| SY
    TR -->|Trace| All Nodes
    DATA -->|Eval| EVAL
```

## System Architecture

The system implements a **6-layer architecture** with genuine agentic control flow:

1. **CLI / UI Layer**: User interaction via Streamlit interface or CLI
2. **Agent Orchestration (LangGraph)**: Four specialized nodes with conditional branching:
   - **Planner**: Classifies queries (4 categories) and decomposes into sub-queries
   - **Router**: Dynamically selects tools (hybrid search, date filter, abstain)
   - **Grader**: Evaluates retrieved chunks for sufficiency and temporal validity
   - **Synthesizer**: Generates grounded answer with citations or triggers abstention
3. **Retrieval & Evidence Layer**: Dense (FAISS) + Sparse (BM25) → RRF → Cross-encoder → Metadata filtering
4. **Knowledge Corpus**: 40-60 clinical/regulatory PDFs with temporal metadata
5. **Configuration & Evaluation**: .env + 50-question golden dataset + ablation study results
6. **Local Open-Weights Only**: Ollama + sentence-transformers + FAISS (no paid APIs)
7. **Tracing Layer**: Structured JSON execution traces for full observability

## Control Flow

The LangGraph state machine has genuine conditional branching:

```
Query → Planner → Router → [Retrieval → Grader → Synthesizer]
       │                      ↓
       └──→ Retry if insufficient evidence (max 3 iterations) ──┘
              ↓
           Abstain if < 90% claims verifiable
```

## Retrieval Pipeline

```
Dense Vectors (FAISS) + Sparse (BM25)
         ↓
       RRF (k=60)
         ↓
   Cross-encoder Reranker (query-document)
         ↓
   Metadata Filtering (date/authority/category)
         ↓
   Grounded Synthesizer with Citations
```