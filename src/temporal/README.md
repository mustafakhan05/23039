# Temporal Module

This module implements temporal conflict resolution for clinical/regulatory document corpora, detecting superseded policies and ensuring only currently valid policies are used in answer generation.

## Temporal Conflict Resolution

The system detects and resolves temporal conflicts where newer documents supersede older ones, preventing outdated policy usage.

### Conflict Detection

- **Effective Date Tracking**: Each document chunk carries `effective_date` metadata
- **Supersession Detection**: Newer documents with same authority_level supersede older ones
- **Policy Obsolescence**: Chunks with outdated effective_date are filtered out during retrieval

### Conflict Resolution Strategy

```text
Retrieved Chunks → Temporal Filter → Keep Only Max-effective-date per authority
                ↓
           Conflicting Pairs Identified (8-10 doc pairs in corpus)
                ↓
           Superseded Policies Removed from Answer Context
```

### Key File

- `temporal_conflict_resolver.py`: Superseded policy detection; effective_date-based filtering; conflict pair identification (8-10 document conflict pairs for policy supersession testing)

### Temporal Validity Grading

The grader evaluates chunks for `temporal_validity: true/false` based on:
- Whether the chunk's effective_date is the most recent for its authority_level
- Whether the document has been superseded by a newer publication
- Whether the query requires current (not historical) policy information

## Dependencies

- Python `datetime` for date comparisons
- Metadata from ingestion pipeline (effective_date, authority_level)