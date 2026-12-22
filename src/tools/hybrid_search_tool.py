#!/usr/bin/env python
"""Hybrid search tool that combines dense FAISS + sparse BM25 with RRF fusion."""

from src.retrieval.dense_index import dense_search
from src.retrieval.bm25_index import bm25_search
from src.retrieval.rrf_fusion import reciprocal_rank_fusion as rrf_fuse
from src.retrieval.metadata_filter import filter_chunks_by_date, filter_chunks_by_category


def hybrid_search(query, top_k=5, rrf_alpha=60, effective_date=None, authority_level=None, document_category=None):
    """Run hybrid search: dense + BM25 → RRF → metadata filters.
    
    Args:
        query: User query string
        top_k: Number of final results to return
        rrf_alpha: RRF fusion constant (k=60 standard)
        effective_date: Keep only chunks effective on/after this date
        authority_level: Keep only chunks from this authority
        document_category: Keep only chunks of this category
        
    Returns:
        List of reranked chunk dicts with scores and metadata
    """
    # Dense retrieval
    dense_results = dense_search(query, top_k=top_k * 2)
    
    # Sparse retrieval
    bm25_results = bm25_search(query, top_k=top_k * 2)
    
    # RRF fusion
    fused = rrf_fuse(dense_results, bm25_results, alpha=rrf_alpha)
    
    # Metadata filtering
    if effective_date:
        fused = filter_chunks_by_date(fused, effective_date=effective_date)
    if authority_level:
        fused = filter_chunks_by_category(fused, authority_level=authority_level)
    if document_category:
        fused = filter_chunks_by_category(fused, document_category=document_category)
    
    # Return top-k
    return fused[:top_k]