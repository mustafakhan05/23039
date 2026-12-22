"""Structure-aware document ingestion pipeline for clinical/regulatory corpora.

This module handles:
- Layout-aware PDF parsing preserving Markdown/HTML table structures
- Rich metadata extraction per chunk (document_id, section_header, effective_date, 
  authority_level, chunk_index, table_id)
- Recursive chunking with configurable size (800 tokens) and overlap (100 tokens)
- Intentional temporal conflict injection for testing policy supersession
- Incremental indexing support
"""

from .parser import PDFParser
from .chunker import RecursiveChunker
from .ingest import ingest_document

__all__ = ["PDFParser", "RecursiveChunker", "ingest_document"]
