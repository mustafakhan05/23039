# CEP Agentic Hybrid RAG - Implementation Guide

## Overview

This document provides a detailed implementation guide for the CEP Agentic Hybrid RAG system, covering all modular components, setup instructions, and integration patterns.

## Prerequisites

### Hardware Requirements
- CPU: 8+ cores recommended (FAISS IVF indexing, BM25 construction)
- RAM: 16+ GB (for 40-60 document corpus with embeddings)
- Storage: 5+ GB (FAISS index + BM25 + corpus PDFs)
- No GPU required (all models run on CPU via Ollama)

### Software Requirements
- Python 3.11+
- Ollama installed and running locally (`ollama serve`)
- Model pulled: `ollama pull llama3.2` (or phi-3)
- Optional: `ollama pull bge-m3` for higher-quality embeddings

### Python Dependencies
See `requirements.txt` for the complete pinned dependency list.

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/CEP-Agentic-Hybrid-RAG.git
cd CEP-Agentic-Hybrid-RAG
```

### 2. Create Conda/venv Environment
```bash
# Using Conda
conda create -n cep-rag python=3.11 -y
conda activate cep-rag

# Using venv
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables
```bash
cp .env.example .env
# Edit .env with your configuration
# Required: OLLAMA_MODEL, OLLAMA_BASE_URL
```

### 5. Start Ollama and Pull Models
```bash
ollama serve
ollama pull llama3.2
# For higher-quality embeddings (optional):
ollama pull bge-m3
# For reranker (auto-downloaded on first use):
# No pull needed - cross-encoder/ms-marco-MiniLM-L-6-v2 auto-downloads
```

### 6. Initialize the Golden Dataset
```bash
python -m src.evaluation.golden_dataset
# Or manually:
python -c "
from src.evaluation.golden_dataset import GoldenDataset
dataset = GoldenDataset()
dataset.save('datasets/golden_dataset.json')
print(f'Dataset saved: {len(dataset.questions)} questions')
"
```

### 7. Verify the System
```bash
streamlit run app/main.py
```

## Module-by-Module Implementation

### ingestion Module

#### `src/ingestion/parser.py` - Layout-Aware PDF Parser
**Key Classes:**
- `PDFParser`: Main parser class with `parse_document(filepath)` method
- `ChunkMetadata`: Data class for chunk metadata (document_id, section_header, effective_date, authority_level, chunk_index, table_id)
- `TableRegion`: Represents table regions within extracted PDF text

**Usage:**
```python
from src.ingestion.parser import PDFParser

parser = PDFParser(extract_tables=True, preserve_white_space=False)
result = parser.parse_document("corpus/raw/clinical_guideline.pdf")
# result contains: chunks, metadatas, total_chunks, source_file
```

#### `src/ingestion/chunker.py` - Recursive Chunker
**Key Classes:**
- `RecursiveChunker`: Chunks documents with configurable size/overlap
- `Tokenizer`: Simple token counter (1 token ≈ 0.75 words)
- `ChunkMetadata`: Attaches metadata to each chunk

**Usage:**
```python
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.parser import ChunkMetadata

chunker = RecursiveChunker(chunk_size=800, chunk_overlap=100)
metadata = ChunkMetadata(
    document_id="FDA_guideline_2023",
    section_header="4.2 Dosage",
    effective_date="2023-01-15",
    authority_level="FDA",
    chunk_index=0
)
chunks = chunker.chunk_text("This is the chunk text...", metadata)
# chunks: list of ChunkMetadata objects
```

#### `src/ingestion/ingest.py` - Ingestion Pipeline
**Key Functions:**
- `ingest_document(filepath, chunk_size=800, chunk_overlap=100)`: Process single document
- `ingest_corpus(corpus_dir, output_dir=None, chunk_size=800, chunk_overlap=100)`: Process all PDFs in directory

**Usage:**
```python
from src.ingestion.ingest import ingest_corpus

result = ingest_corpus("corpus/raw")
# Returns dict with: documents_processed, total_chunks, documents, conflict_pairs_detected
```

### retrieval Module

#### `src/retrieval/dense_index.py` - FAISS Dense Index
**Key Classes:**
- `DenseIndex`: FAISS-based vector index with train/add/search/save/load
- `dense_search(query_embedding, index)`: Convenience function

**Usage:**
```python
from src.retrieval.dense_index import DenseIndex, dense_search
import numpy as np

# Initialize index (dimension=384 for all-MiniLM-L6-v2)
index = DenseIndex(dimension=384, use_ivf=True, nlist=100)

# Add documents (embeddings must be float32)
embeddings = np.random.rand(100, 384).astype(np.float32)
metadata = [{"document_id": f"doc_{i}", "authority_level": "FDA"} for i in range(100)]
index.add_documents(embeddings, metadata)

# Query search
query_embedding = np.random.rand(384).astype(np.float32)
results = dense_search(query_embedding, index, k=20)
# results: list of dicts with 'score' and 'metadata'
```

#### `src/retrieval/bm25_index.py` - BM25 Sparse Index
**Key Classes:**
- `BM25Index`: BM25 sparse index with `build_index(documents)` and `search(query, k=20)`
- `bm25_search(query, documents, k=20, k1=1.5, b=0.75)`: Convenience function

**Usage:**
```python
from src.retrieval.bm25_index import BM25Index, bm25_search

# Build index
documents = [
    "Drug X dosage: 10mg daily, contraindicated in liver disease",
    "Drug Y dosage: 5mg twice daily, no known contraindications"
]
index = BM25Index(k1=1.5, b=0.75)
index.build_index(documents)

# Search
results = bm25_search("What is the dosage of Drug X?", documents, k=5)
# results: list of dicts with 'doc_id', 'score', 'document'
```

#### `src/retrieval/rrf_fusion.py` - Reciprocal Rank Fusion
**Key Functions:**
- `reciprocal_rank_fusion(ranking1, ranking2, k=60, top_n=None)`: Fuse two rankings
- `fuse_hybrid_retrieval(dense_results, bm25_results, k=60, top_n=20)`: Convenience function for hybrid retrieval

**Usage:**
```python
from src.retrieval.rrf_fusion import reciprocal_rank_fusion, fuse_hybrid_retrieval

# Two rankings from dense and BM25 search
dense_results = [{"chunk_id": "doc_a", "score": 0.9, "metadata": {}}]
bm25_results = [{"chunk_id": "doc_b", "score": 0.8, "metadata": {}}]

# Fuse via RRF
fused = reciprocal_rank_fusion(dense_results, bm25_results, k=60, top_n=10)

# Or use convenience function
fused = fuse_hybrid_retrieval(dense_results, bm25_results, k=60, top_n=10)
```

#### `src/retrieval/cross_encoder_reranker.py` - Cross-encoder Reranker
**Key Classes:**
- `CrossEncoderReranker`: Cross-encoder based reranker
- `rerank_documents(query, documents, top_k=5, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")`: Convenience function

**Usage:**
```python
from src.retrieval.cross_encoder_reranker import rerank_documents

# Rerank fused results
query = "What is the dosage of Drug X?"
reranked = rerank_documents(query, fused_results, top_k=5)
# reranked: list of dicts with 'cross_encoder_score', 'chunk_text', 'metadata'
```

#### `src/retrieval/metadata_filter.py` - Structured Metadata Filtering
**Key Classes:**
- `MetadataFilter`: Main filter class with methods for various filter operations
- `filter_by_effective_date(chunks, date_range)`: Filter chunks by date range
- `filter_by_authority(chunks, allowed_authorities, exclude_authorities)`: Filter by authority
- `filter_by_category(chunks, allowed_categories, exclude_categories)`: Filter by category
- `filter_temporally_superseded(chunks)`: Remove superseded chunks

**Usage:**
```python
from src.retrieval.metadata_filter import MetadataFilter, filter_chunks_by_date

# Index chunks
metadata_list = [
    {"document_id": "FDA_2023", "effective_date": "2023-01-15", "authority_level": "FDA"},
    {"document_id": "FDA_2024", "effective_date": "2024-03-01", "authority_level": "FDA"},
    {"document_id": "SOP_v1", "effective_date": "2022-06-01", "authority_level": "hospital_SOP"},
]
filter_obj = MetadataFilter()
filter_obj.index_chunks(metadata_list)

# Filter by date range
chunks_with_metadata = [("chunk_text", meta) for meta in metadata_list]
filtered = filter_obj.filter_by_effective_date(chunks_with_metadata, date_range=("2023-01-01", "2024-12-31"))

# Filter temporally superseded
filtered = filter_obj.filter_temporally_superseded(chunks_with_metadata)
```

### agents Module

#### `src/agents/planner.py` - Planner & Query Decomposer
**Key Classes:**
- `PlannerDecomposerAgent`: Main planner class
- `QueryClassification`: Enum (simple_factual, multi_hop_comparative, temporal_policy_check, out_of_scope)
- `classify_query(query)`: Classify query category
- `decompose_query(query, classification)`: Decompose into sub-queries

**Usage:**
```python
from src.agents.planner import PlannerDecomposerAgent, QueryClassification

planner = PlannerDecomposerAgent()

# Classify query
classification = planner.classify_query("What is the dosage of Drug X?")
# classification: {"category": QueryClassification.SIMPLE_FACTUAL, "confidence": 0.8, "entities": ...}

# Decompose query
decomposition = planner.decompose_query("What is the dosage of Drug X?", classification)
# decomposition: {"sub_queries": ["What is the dosage of Drug X?"], "routing_plan": {"drug": "Drug X"}, ...}
```

#### `src/agents/router.py` - Tool-Use & Retrieval Router
**Key Classes:**
- `ToolUseRetrievalRouter`: Main router class
- `ToolSelection`: Enum (hybrid_search, bm25_only, date_filter, table_lookup, abstain, web_search)
- `route_and_execute(query, corpus_chunks, iteration)`: Core routing method

**Usage:**
```python
from src.agents.router import ToolUseRetrievalRouter
from src.agents.planner import PlannerDecomposerAgent

planner = PlannerDecomposerAgent()
router = ToolUseRetrievalRouter(planner=planner, max_iterations=3)

# Route and execute
result = router.route_and_execute(
    query="What is the dosage of Drug X?",
    corpus_chunks=corpus_chunks,
    iteration=0
)
# result: {"tool_selection": ToolSelection.HYBRID_SEARCH, "retrieved_chunks": [...], "iteration": 0, ...}
```

#### `src/agents/grader.py` - Relevance & Conflict Grader
**Key Classes:**
- `RelevanceConflictGrader`: Main grader class
- `GradingResult`: Enum (sufficient, insufficient, contradictory, temporally_invalid)
- `ConfidenceLevel`: Enum (high, medium, low)
- `grade_chunks(query, retrieved_chunks, iteration)`: Core grading method

**Usage:**
```python
from src.agents.grader import RelevanceConflictGrader

grader = RelevanceConflictGrader()

# Grade retrieved chunks
grading = grader.grade_chunks(
    query="What is the dosage of Drug X?",
    retrieved_chunks=[{"chunk_text": "...", "metadata": {"document_id": "FDA_2023", "effective_date": "2023-01-15"}}],
    iteration=1
)
# grading: {"grading_result": "sufficient", "confidence": "high", "sufficiency_percentage": 0.9, ...}
```

#### `src/agents/synthesizer.py` - Grounded Synthesizer & Citation Verifier
**Key Classes:**
- `GroundedSynthesizerCitationVerifier`: Main synthesizer class
- `synthesize(query, retrieved_chunks, generation_prompt)`: Core synthesis method

**Usage:**
```python
from src.agents.synthesizer import GroundedSynthesizerCitationVerifier

synthesizer = GroundedSynthesizerCitationVerifier()

# Synthesize answer
synth_result = synthesizer.synthesize(
    query="What is the dosage of Drug X?",
    retrieved_chunks=[{"chunk_text": "10mg daily", "metadata": {"document_id": "FDA_2023", "effective_date": "2023-01-15", "section_header": "4.2"}}]
)
# synth_result: {"answer": "10mg daily", "citations": ["[FDA_2023, Sec 4.2, Date 2023-01-15, Page 12]"], "abstention": False, ...}
```

### temporal Module

#### `src/temporal/temporal_conflict_resolver.py` - Temporal Conflict Resolver
**Key Classes:**
- `TemporalConflictResolver`: Main temporal resolver
- `resolve_temporal_conflict(query, retrieved_chunks, chunks_metadata)`: Core resolution method
- `verify_temporal_validity(chunks_with_metadata)`: Verify temporal validity

**Usage:**
```python
from src.temporal.temporal_conflict_resolver import TemporalConflictResolver, resolve_temporal_conflict

# Initialize resolver with corpus metadata
metadata = [
    {"document_id": "FDA_2023", "effective_date": "2023-01-15", "authority_level": "FDA"},
    {"document_id": "FDA_2024", "effective_date": "2024-03-01", "authority_level": "FDA"},
    {"document_id": "SOP_v1", "effective_date": "2022-06-01", "authority_level": "hospital_SOP"},
]
resolver = TemporalConflictResolver(metadata)

# Resolve temporal conflict
query = "What is the current dosage of Drug X?"
retrieved = [
    {"chunk_text": "10mg daily per 2023 guideline", "metadata": {"document_id": "FDA_2023"}},
    {"chunk_text": "5mg daily per 2024 update", "metadata": {"document_id": "FDA_2024"}},
]

resolution = resolver.resolve_temporal_conflict(query, retrieved)
# resolution: {"resolution": "keep_newest", "kept_chunks": [...], "removed_chunks": [...], "resolution_query": "What is the current dosage of Drug X? [Policy version as of 2024-03-01]", "abstain": False}
```

### safety Module

#### `src/safety/abstention_guardrail.py` - Abstention Guardrail
**Key Classes:**
- `AbstentionGuardrail`: Main guardrail class
- `check_abstention(verification_percentage, total_claims, verified_claims, ...)`: Core abstention check
- `evaluate_answer_safety(answer, verified_claims, total_claims, retrieved_chunks_count)`: Answer safety evaluation

**Usage:**
```python
from src.safety.abstention_guardrail import check_abstention, evaluate_answer_safety

# Check abstention
result = check_abstention(
    verification_percentage=0.85,
    total_claims=10,
    verified_claims=8,
    has_temporal_conflicts=False,
    has_contradictions=False
)
# result: {"decision": "abstain", "abstain": True, "threshold_met": False, "verification_percentage": 0.85, "reason": "only 8/10 claims verified (85.00%, < 90.00% threshold); abstaining to prevent hallucination per CEP requirement"}

# Evaluate answer safety
safety = evaluate_answer_safety(
    answer="10mg daily",
    verified_claims=8,
    total_claims=10,
    retrieved_chunks_count=5
)
```

### evaluation Module

#### `src/evaluation/golden_dataset.py` - 50-Question Dataset
**Key Classes:**
- `GoldenDataset`: Stratified 50-question dataset
- `STRATIFICATION`: {"single_hop_factual": 15, "multi_hop_cross_document": 15, "temporal_conflict": 10, "unanswerable": 10}
- `create_default_golden_dataset(path)`: Create and save default dataset

**Usage:**
```python
from src.evaluation.golden_dataset import GoldenDataset, create_default_golden_dataset

# Load dataset
dataset = GoldenDataset("datasets/golden_dataset.json")
questions = dataset.questions

# Get questions by category
single_hop = dataset.get_questions_by_category("single_hop_factual")
multi_hop = dataset.get_questions_by_category("multi_hop_cross_document")

# Create default dataset
dataset = create_default_golden_dataset("datasets/golden_dataset.json")
```

#### `src/evaluation/ablation.py` - Three-Way Ablation Study
**Key Classes:**
- `AblationStudy`: Ablation study with Naive/D hybrid/full configurations
- `add_results(config, metrics, error_counts, latency_ms, tokens)`: Add results
- `compare_metrics(metric)`: Compare a metric across configurations
- `summary()`: Generate summary

**Usage:**
```python
from src.evaluation.ablation import AblationStudy, AblationConfig, MetricName

study = AblationStudy("cep_project")

# Add results for each configuration
study.add_results(
    AblationConfig.NAIVE_DENSE,
    {MetricName.RECALL_AT_5: 0.72, MetricName.FAITHFULNESS: 0.81},
    {"retrieval_failure": 5, "claim_hallucination": 2},
    latency_ms=5200,
    tokens=3200
)

study.add_results(
    AblationConfig.HYBRID_RAG,
    {MetricName.RECALL_AT_5: 0.81, MetricName.FAITHFULNESS: 0.88},
    {"retrieval_failure": 3, "claim_hallucination": 1},
    latency_ms=6800,
    tokens=3800
)

study.add_results(
    AblationConfig.FULL_AGENTIC,
    {MetricName.RECALL_AT_5: 0.85, MetricName.FAITHFULNESS: 0.92},
    {"retrieval_failure": 1, "claim_hallucination": 0},
    latency_ms=9400,
    tokens=4200
)

# Compare metrics
comparison = study.compare_metrics(MetricName.RECALL_AT_5)
print(comparison)

# Get summary
summary = study.summary()
```

#### `src/evaluation/metrics.py` - Evaluation Metrics
**Key Functions:**
- `recall_at_k(retrieved_relevant, total_relevant, k=5)`
- `mean_reciprocal_rank(relevant_positions)`
- `ndcg_at_k(retrieved_relevant, total_relevant, k=5, ideal_rankings)`
- `faithfulness_score(generated_answer, context_chunks)`
- `exact_match(answer, ground_truth)`
- `latency_stats(latencies)`
- `tokens_per_query(token_counts)`

## Running the System

### Streamlit UI
```bash
streamlit run app/main.py
```

### API Endpoints (FastAPI)
See `app/api.py` for the full API specification:

- `GET /health`: Liveness probe → `{"status": "ok"}`
- `POST /ingest`: Upload and index PDF documents
  - `curl -X POST http://localhost:8000/ingest -F "file=@document.pdf"`
  - Response: `{"status": "indexed", "filename": "document.pdf", "chunks": 142}`
- `POST /query`: Process query through agentic pipeline
  - `curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d '{"question": "What is the dosage?"}'`
  - Response: `{"answer": "10mg daily [FDA_2023, Sec 4.2, Date 2023-01-15, Page 12]", "sources": [...], "rewrite_count": 0, "used_web": false, "latency_ms": 1243}`
- `GET /metrics`: Return latest evaluation scores

### Programmatic Usage
```python
from src.ingestion.ingest import ingest_corpus
from src.retrieval import fuse_hybrid_retrieval, rerank_documents
from src.agents import PlannerDecomposerAgent, ToolUseRetrievalRouter, RelevanceConflictGrader, GroundedSynthesizerCitationVerifier

# 1. Ingest corpus
result = ingest_corpus("corpus/raw")
print(f"Indexed {result['total_chunks']} chunks from {result['documents_processed']} documents")

# 2. Initialize agents
planner = PlannerDecomposerAgent()
router = ToolUseRetrievalRouter(planner=planner)
grader = RelevanceConflictGrader()
synthesizer = GroundedSynthesizerCitationVerifier()

# 3. Process query
query = "What is the dosage of Drug X?"
classification = planner.classify_query(query)
decomposition = planner.decompose_query(query, classification)
router_result = router.route_and_execute(query, corpus_chunks, iteration=0)

grading = grader.grade_chunks(query, router_result["retrieved_chunks"], iteration=1)
synth_result = synthesizer.synthesize(query, router_result["retrieved_chunks"])

print(f"Answer: {synth_result['answer']}")
print(f"Citations: {synth_result['citations']}")
print(f"Abstained: {synth_result['abstention']}")
```

## Testing

### Run Unit Tests
```bash
pytest tests/ -v
```

### Test Coverage
Tests are organized by module:
- `tests/test_ingestion.py`: PDF parsing and chunking
- `tests/test_retrieval.py`: Dense, BM25, RRF, reranking
- `tests/test_agents.py`: Planner, router, grader, synthesizer
- `tests/test_temporal.py`: Temporal conflict resolution
- `tests/test_safety.py`: Abstention guardrail
- `tests/test_evaluation.py`: Golden dataset and ablation

### Manual Validation
1. **Document Ingestion**: Upload 5-10 PDFs, verify chunks are created with metadata
2. **Query Processing**: Test all 4 query classifications
3. **Temporal Reasoning**: Test with conflict pairs in corpus
4. **Abstention**: Test off-corpus queries, verify "Insufficient verified evidence"
5. **Latency**: Measure P95 across query types, verify < 12s multi-hop / < 4s single-hop

## Performance Optimization

### Latency Optimization
1. **Embedding Caching**: Cache document embeddings after first ingestion
2. **Parallel Retrieval**: Run dense + BM25 searches concurrently
3. **RRF Before Rerank**: Only rerank top-20 instead of full corpus
4. **Chunk Size Tuning**: 800 tokens with 100 overlap balances context vs. searchability
5. **Iteration Control**: Max 3 reflections prevents runaway loops

### Accuracy Optimization
1. **Model Selection**: bge-m3 for embeddings (quality), all-MiniLM-L6-v2 for speed
2. **RRF Alpha Tuning**: alpha=0.7 (70% semantic, 30% BM25) as default; tune per domain
3. **Cross-encoder on Top-k**: Rerank only top-5 after fusion, not full retrieval set
4. **Metadata Filtering**: Filter before reranking to reduce candidate set
5. **Entity Extraction**: Guide decomposition with extracted drug names, dosages, dates

### Token Budget Management
1. **Fixed Max Tokens**: < 4,500 tokens/query average
2. **Chunk Size Control**: 800 tokens + 100 overlap per chunk
3. **Iteration Cap**: 3 max reflections per query
4. **Token Counting**: Track per-step consumption via trace
5. **Abstention Triggers**: Early exit when verification < 90%

## Debugging & Troubleshooting

### Common Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| "No chunks retrieved" | Corpus not indexed or empty | Run ingestion pipeline; verify PDFs in corpus/raw/ |
| "Classification stuck on out_of_scope" | Query uses out-of-scope terminology | Ensure query entities are in corpus; test with on-corpus questions |
| "Max iterations exceeded" | Evidence insufficient after 3 reflections | Check grader thresholds; adjust reformulation strategies |
| "Abstention always triggers" | Verification percentage consistently < 90% | Review claim extraction; improve entity matching; check chunk relevance |
| "High latency (> 12s)" | Too many chunks retrieved; heavy reranking | Reduce top-k values; optimize embedding cache; parallelize retrieval |
| "Contradictions detected" | Multiple documents with conflicting policies | Temporal conflict resolution should filter superseded; use newest authority |

### Logging
All components emit structured logs. Key loggers:
- `src.ingestion`: PDF parsing progress, chunk counts
- `src.retrieval`: Search latency, index sizes
- `src.agents`: Query classification, tool selection, grading decisions
- `src.safety`: Abstention decisions, verification percentages
- `src.evaluation`: Ablation results, metric comparisons

## Future Enhancements

### Planned Features (Post-CEP)
1. **Multi-modal Ingestion**: DOCX, PPTX, and HTML support
2. **Table Structure QA**: Structured extraction from dosage tables
3. **Multi-language**: Non-English clinical guidelines
4. **Active Learning**: Human-in-the-loop error annotation
5. **Quantized Models**: 4-bit model quantilation via Ollama for faster inference
6. **Cloud Deployment**: GCP Cloud Run / AWS Fargate deployment
7. **API Versioning**: Versioned API endpoints
8. **Auth & Rate Limiting**: JWT auth, request throttling

### Research Directions
1. **Query Reformulation Strategies**: LLM-generated reformulations vs. heuristic
2. **Confidence Calibration**: Calibrated confidence scores for abstention decisions
3. **Cross-domain Adaptation**: Transfer learning from general to clinical domain
4. **Attention Visualization**: LLM attention maps for trace explainability
5. **Benchmark Suites**: Standardized CEP evaluation benchmarks