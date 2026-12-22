# Knowledge Corpus

This directory contains the clinical/regulatory document corpus used by the CEP Agentic Hybrid RAG system.

## Corpus Structure

```
corpus/
├── raw/                          # Raw PDF documents (40-60 sources)
│   ├── FDA_guideline_2023.pdf
│   ├── NIH_trial_2024.pdf
│   ├── Hospital_SOP_2023.pdf
│   ├── FDA_bulletin_2022.pdf
│   └── ... (total 40-60 documents)
└── processed/                    # Processed/chunked documents with metadata
    ├── FDA_guideline_2023_chunks.json
    ├── NIH_trial_2024_chunks.json
    └── ... (chunked output from ingestion pipeline)
```

## Raw Documents (40-60 sources)

The raw corpus includes 40-60 clinical and regulatory authority documents:

### Document Types

| Authority | Document Category | Description |
|-----------|-------------------|-------------|
| **FDA** | guidelines, bulletins | Food and Drug Administration guidelines, safety bulletins, approval letters |
| **NIH** | clinical trials, research | National Institutes of Health trial protocols, research recommendations |
| **Hospital** | SOPs, protocols | Individual hospital standard operating procedures, clinical pathways |
| **CDC** | advisories, updates | Centers for Disease Control and Prevention advisories, updates |
| **Pharma** | drug labels, monographs | Pharmaceutical company drug labels, package inserts, monographs |

### Document Requirements

Each raw PDF should contain:
- Drug names and dosage information
- Effective dates and publication dates
- Authority level (FDA, NIH, Hospital, CDC, Pharma)
- Section headers (dosage, contraindications, warnings, administration)
- Table structures (contraindications, side effects, dosing schedules)

### Processed Output

After running the ingestion pipeline (`python -m src.ingestion.ingest "corpus/raw"`), the processed directory contains:
- JSON files with structured chunks
- Rich metadata per chunk (effective_date, authority_level, document_category, section_header, page_numbers)
- FAISS vector index
- BM25 sparse index

## Processed Documents

The processed directory contains output from the ingestion pipeline:
- Structure-aware chunks (1000 tokens, 100 token overlap)
- Table-protected chunks (tables kept intact)
- Rich metadata assignment
- Vector embeddings (FAISS index)
- Keyword indexes (BM25)

## Dependencies

- Raw PDFs from FDA, NIH, Hospital SOP, CDC, Pharma sources
- Ingestion pipeline: `python -m src.ingestion.ingest "corpus/raw"`
- Output: `corpus/processed/` + `datasets/golden_dataset.json`