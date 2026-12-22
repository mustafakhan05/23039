# Retrieval Module

This module implements the hybrid retrieval pipeline combining dense semantic search, sparse lexical search, reciprocal rank fusion, and cross-encoder reranking.

## Retrieval Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Dense Index** | FAISS + `all-MiniLM-L6-v2` / `bge-m3` | Vector semantic search (384-dim or 1024-dim) |
| **BM25 Index** | `rank-bm25` library | Keyword-based lexical retrieval |
| **RRF Fusion** | Reciprocal Rank Fusion (k=60) | Merges dense + sparse rankings, deduplicates chunks |
| **Cross-encoder Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Fine-grained relevance scoring (query-document pair) |
| **Metadata Filter** | Custom Python filters | Filter by effective_date, authority_level, document_category; temporal superseded removal |

## Retrieval Pipeline

```text
User Query
        ↓
Dense Vectors (FAISS) + Sparse (BM25)
        ↓
       RRF (k=60)
        ↓
  Cross-encoder Reranker (top-20 → top-5)
        ↓
Metadata Filtering (date/authority/category)
        ↓
Reranked Chunks for Grader
```

## Key Files

- `dense_index.py`: FAISS-based vector search with cosine similarity
- `bm25_index.py`: BM25 indexing and retrieval with BM25F scoring
- `rrf_fusion.py`: Reciprocal Rank Fusion with deduplication
- `cross_encoder_reranker.py`: Cross-encoder reranking with fallback scores
- `metadata_filter.py`: Structured metadata filtering and temporal supersession

## Dependencies

- `faiss-cpu` for vector search
- `rank-bm25` for keyword retrieval
- `sentence-transformers` for embeddings (or Ollama)
- `cross-encoder` for reranking (optional, fallback available)