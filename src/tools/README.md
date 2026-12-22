# Tools Module

This module implements the tool implementations used by the LangGraph agent router for dynamic tool selection and execution.

## Available Tools

| Tool | Description | When Used |
|------|-------------|-----------|
| **hybrid_search** | Combines dense FAISS + sparse BM25 with RRF fusion | Default for most queries; comprehensive retrieval |
| **table_lookup** | Structured lookup against known drug-code / dosage tables | When query contains drug names, dosage values, codes |
| **metadata_filter** | Filters chunks by effective_date, authority_level, document_category | When query references specific time periods or authorities |
| **abstain** | Returns "Insufficient verified evidence" without LLM call | When grader determines evidence is insufficient (< 90% threshold) |

## Tool Execution Flow

```text
Router Classification
        ↓
Tool Selection (conditional)
        ↓
Tool Execution
        ↓
Result Formatting + Return to Grader
```

### Key Functions

- **`hybrid_search(query, top_k=5)`**: Runs dense FAISS search + BM25 search → RRF fusion → cross-encoder rerank → metadata filter → returns top-k reranked chunks
- **`table_lookup(query, table_name)`**: Keyword-based lookup against pre-built drug interaction / dosage tables
- **`metadata_filter(chunks, effective_date=None, authority_level=None, document_category=None)`**: Structured filtering; removes superseded policies
- **`abstain(reason="Insufficient verified evidence")`**: Safe output; bypasses LLM generation

### Dependencies

- `src.retrieval.dense_index` for FAISS search
- `src.retrieval.bm25_index` for BM25 search
- `src.retrieval.rrf_fusion` for RRF fusion
- `src.retrieval.cross_encoder_reranker` for reranking
- `src.retrieval.metadata_filter` for filtering
- `src.safety.abstention_guardrail` for abstention decision