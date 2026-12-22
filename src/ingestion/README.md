# Ingestion Module

This module implements the document ingestion pipeline that processes raw PDF documents into structured, searchable chunks with rich metadata.

## Ingestion Pipeline

```text
Raw PDF Documents
        ↓
Layout-aware PDF Parser (preserves tables + metadata)
        ↓
Recursive Chunking (1000 tokens / 100 token overlap)
        ↓
Section-aware chunking with table protection
        ↓
Structured Metadata Assignment (date, authority, category, section_header)
        ↓
FAISS Vector Indexing + BM25 Indexing
        ↓
Searchable Knowledge Corpus
```

## Key Files

- `parser.py`: Layout-aware PDF parser using pdfplumber; preserves table structures; extracts rich metadata (effective_date, authority_level, document_category, section_header, page_numbers)
- `chunker.py`: Recursive document chunker with section awareness and table protection; 1000 token chunks with 100 token overlap
- `ingest.py`: Full pipeline: parse → chunk → embed → index; structure-aware PDF processing with metadata

## Metadata Schema

Each chunk includes:
- `chunk_index`: Sequential index within document
- `chunk_id`: Unique identifier (chunk_{doc_id}_{index})
- `document_id`: Source document filename
- `authority_level`: FDA, NIH, Hospital SOP, etc.
- `effective_date`: YYYY-MM-DD format
- `document_category`: guideline, trial, sops, bulletin, etc.
- `section_header`: Full section path hierarchy
- `page_numbers`: List of original page numbers
- `table_flag`: Boolean indicating if chunk contains table content

## Dependencies

- `pdfplumber` for PDF parsing
- `sentence-transformers` for embeddings (or Ollama)
- `faiss-cpu` for vector indexing
- `rank-bm25` for keyword indexing