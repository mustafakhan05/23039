# Agents Module

This module implements the four-agent LangGraph state machine that orchestrates the CEP Agentic Hybrid RAG workflow.

## Agent Roles

| Agent | Role | Key Functions |
|-------|------|--------------|
| **Planner** | Query Classifier & Decomposer | Classifies queries into 4 categories (simple_factual, multi_hop, temporal_conflict, unanswerable); extracts entities; decomposes complex queries into atomic sub-queries |
| **Router** | Dynamic Tool Selector | Routes queries to appropriate tools (hybrid_search, table_lookup, metadata_filter, abstain); enforces max 3 iteration bound |
| **Grader** | Evidence Grader (Self-Reflection) | Evaluates retrieved chunks for sufficiency and temporal validity; triggers query reformulation when evidence is insufficient; detects contradictions |
| **Synthesizer** | Grounded Answer Generator | Generates answers strictly from retrieved chunk evidence; formats inline citations [DocID, Sec, Date, Page]; performs post-generation entailment check; safe abstention when < 90% claims verifiable |

## Control Flow

The LangGraph state machine has genuine conditional branching based on evidence quality:

```
Query → Planner → Router → Retrieval → Grader → [Sufficient → Synthesizer | Insuf → Router (retry)]
       │                      ↑
       └──→ Max 3 iterations ↓
              ↓
           Abstain if < 90% claims verifiable
```

## Key Classes

- **Planner**: `classify_query(query)` → classification + entities; `decompose_query(query)` → atomic sub-queries
- **Router**: `route_and_execute(classification)` → conditional tool execution
- **Grader**: `grade_chunks(chunks, query)` → sufficiency_percentage, temporal_validity, abstain_decision
- **Synthesizer**: `synthesize(grounded_chunks, query)` → answer + citations + abstention flag

## Dependencies

- LangGraph 0.4 for state machine
- Ollama for local LLM inference
- rank-bm25 for keyword retrieval
- FAISS for vector search