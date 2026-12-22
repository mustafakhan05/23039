# Tracing Module

This module implements structured JSON execution traces for full observability of the CEP Agentic Hybrid RAG workflow.

## Execution Trace Structure

The trace captures the complete lifecycle of a query through the 4-agent system:

```json
{
  "plan": {
    "query_id": "abc123",
    "original_query": "What is the dosage of Drug X?",
    "timestamp": "2024-01-15T10:30:00Z",
    "classification": {
      "category": "simple_factual",
      "confidence": 0.85
    },
    "entities": {"drug_names": ["Drug X"], "dosages": [], "effective_dates": [], "authorities": []},
    "tool_selection": "hybrid_search"
  },
  "retrieval": {
    "chunks_retrieved": 5,
    "chunk_details": [
      {"chunk_index": 0, "chunk_id": "chunk_0", "score": 0.95,
       "metadata": {"document_id": "FDA_guideline_2023", "authority_level": "FDA",
                    "effective_date": "2023-01-15", "section_header": "4.2 Dosage"}}
    ],
    "classification_hints": {"temporal_entities": false, "multi_hop": false}
  },
  "reflection": {
    "grading_result": "sufficient",
    "confidence": "high",
    "sufficiency_percentage": 0.9,
    "temporal_validity": true,
    "contradictions_detected": false,
    "reformulated_query": null,
    "abstain_decision": false,
    "iteration": 0
  },
  "synthesis": {
    "answer": "5mg daily",
    "citations": ["[FDA_guideline_2024, Sec 4.2, Date 2024-03-01, Page 12]"],
    "synthesis_result": "success",
    "abstention": false,
    "abstention_reason": null
  },
  "metrics": {
    "latency_ms": 842,
    "tokens_consumed": 342,
    "retrieval_latency_ms": 215,
    "rerank_latency_ms": 310,
    "generation_latency_ms": 317,
    "reflection_iterations": 0
  }
}
```

## Trace Components

| Section | Contents |
|---------|----------|
| **plan** | Query classification (4 categories: simple_factual, multi_hop, temporal_conflict, unanswerable); entity extraction; tool selection |
| **retrieval** | Number of chunks retrieved; detailed chunk info (chunk_index, chunk_id, score, metadata); classification hints (temporal_entities, multi_hop) |
| **reflection** | Grading result (sufficient/insufficient); confidence level; sufficiency_percentage; temporal_validity; contradictions_detected; reformulated_query if applicable; abstain_decision; iteration count |
| **synthesis** | Generated answer; inline citations [DocID, Sec, Date, Page]; synthesis success/failure; abstention flag; abstention reason |
| **metrics** | Total latency (ms); total tokens consumed; retrieval latency (ms); rerank latency (ms); generation latency (ms); reflection iteration count |

## Key File

- `execution_trace.py`: `ExecutionTrace` class; `execution_trace()` convenience function; full JSON trace generation with all 5 sections

## Output Uses

- **Debugging**: Identify where in the pipeline errors or inefficiencies occur
- **Analysis**: Per-question metrics correlation with trace features
- **Audit**: Full observability for compliance and debugging
- **Visualization**: Trace viewer in Streamlit UI