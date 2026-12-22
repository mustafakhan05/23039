"""Hybrid retrieval subsystem for Agentic RAG.

This package provides the complete retrieval pipeline including:
- Dense semantic retrieval via FAISS vector embeddings
- Sparse lexical retrieval via BM25 algorithm
- Reciprocal Rank Fusion (RRF) for combining rankings
- Cross-encoder reranking for fine-grained relevance scoring
- Structured metadata filtering for temporal and categorical filtering

Typical usage:
    from src.retrieval import hybrid_search, rerank_documents, filter_metadata
"""

from .dense_index import DenseIndex, dense_search
from .bm25_index import BM25Index, bm25_search
from .rrf_fusion import reciprocal_rank_fusion
from .cross_encoder_reranker import CrossEncoderReranker, rerank_documents
from .metadata_filter import MetadataFilter, filter_chunks_by_date, filter_chunks_by_category

__all__ = [
    "DenseIndex",
    "dense_search",
    "BM25Index",
    "bm25_search",
    "reciprocal_rank_fusion",
    "CrossEncoderReranker",
    "rerank_documents",
    "MetadataFilter",
    "filter_chunks_by_date",
    "filter_chunks_by_category",
]
