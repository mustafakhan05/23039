#!/usr/bin/env python
"""Metadata filter tool for structured document filtering by date/authority/category."""

from src.retrieval.metadata_filter import filter_chunks_by_date, filter_chunks_by_category


def metadata_filter_tool(chunks, effective_date=None, authority_level=None, document_category=None):
    """Filter retrieved chunks using structured metadata criteria.
    
    Args:
        chunks: List of chunk dicts from retrieval
        effective_date: Keep only chunks effective on/after this date
        authority_level: Keep only chunks from this authority (FDA, NIH, Hospital, etc.)
        document_category: Keep only chunks of this category (guideline, trial, sops, etc.)
        
    Returns:
        Filtered list of chunks
    """
    filtered = chunks
    if effective_date:
        filtered = filter_chunks_by_date(filtered, effective_date=effective_date)
    if authority_level:
        filtered = filter_chunks_by_category(filtered, authority_level=authority_level)
    if document_category:
        filtered = filter_chunks_by_category(filtered, document_category=document_category)
    return filtered