# Application (Streamlit UI + FastAPI)

This directory contains the Streamlit-based interactive UI and FastAPI backend for the CEP Agentic Hybrid RAG system.

## Directory Structure

```
app/
├── main.py                       # Streamlit CLI entry point with trace viewer
├── agent.py                      # LangGraph agent graph composition
├── api.py                        # FastAPI endpoints (/ingest, /query, /health)
└── ui.py                         # Interactive chat interface with trace visualization
```

## Streamlit UI (main.py)

The main entry point for the interactive user interface:

### Features

- **Query Input**: Text input for user queries in the sidebar
- **Agentic Processing**: Watch the 4-agent system process queries in real-time
- **Trace Viewer**: Full JSON execution traces with collapsible sections
- **Results Display**: Grounded answers with inline citations [DocID, Sec, Date, Page]
- **Abstention Display**: "Insufficient verified evidence" when threshold not met
- **Configuration**: Select LLM model, max iterations, RRF alpha parameter

### Usage

```powershell
streamlit run app/main.py
```

UI will be available at `http://localhost:8501`

## LangGraph Agent (agent.py)

Composes the 4-agent state machine graph:

### Graph Flow

```text
Query → Planner → Router → [Retrieval → Grader → Synthesizer]
       │                      ↑
       └──→ Retry if insufficient (max 3 iterations) ──┘
              ↓
           Abstain if < 90% claims verifiable
```

### Composition

The agent graph wires together the four agent nodes with conditional edges:
- `planner` → `router` (classification → tool selection)
- `router` → `retrieval` (hybrid search, table lookup, metadata filter, abstain)
- `retrieval` → `grader` (evidence grading)
- `grader` → conditional: sufficient → `synthesizer`, insufficient → `router` (retry)
- `synthesizer` → output (answer + citations or abstention)

### Key Parameters (from .env)

- `MAX_ITERATIONS=3`: Maximum retry bound
- `OLLAMA_MODEL=llama3.2`: Local LLM model
- `RRF_ALPHA=60`: Reciprocal Rank Fusion parameter
- `ABSTENTION_THRESHOLD=0.9`: Minimum sufficiency percentage

## FastAPI Endpoints (api.py)

### POST /ingest

Document ingestion endpoint.

**Request**: `{ "corpus_path": "corpus/raw" }`
**Response**: `{ "status": "completed", "chunks_indexed": N }`

### POST /query

Process a user query through the agentic RAG system.

**Request**: `{ "query": "What is the dosage of Drug X?", "max_iterations": 3 }`
**Response**: 
```json
{
  "answer": "5mg daily",
  "citations": ["[FDA_guideline_2024, Sec 4.2, Date 2024-03-01, Page 12]"],
  "abstention": false,
  "trace_id": "trace_xyz123",
  "latency_ms": 842
}
```

### GET /health

Health check endpoint.

**Response**: `{ "status": "healthy", "ollama_running": true, "index_exists": true }`

## Dependencies

- `streamlit` for interactive UI
- `fastapi` for REST API
- `uvicorn` ASIM server
- `langgraph` for state machine
- `ollama` for local LLM inference