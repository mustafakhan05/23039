# CEP Agentic Hybrid RAG - Evaluation Guide

## Overview

This document covers the evaluation framework for the CEP Agentic Hybrid RAG system, including the 50-question golden dataset, ablation study methodology, metric computation, and result analysis.

## Golden Evaluation Dataset

### Dataset Structure

The 50-question golden dataset is stratified across four categories as specified by the CEP requirements:

| Category | Count | Description |
|----------|-------|-------------|
| **single_hop_factual** | 15 | Direct answer from one document/chunk |
| **multi_hop_cross_document** | 15 | Synthesis across 2+ documents/tables |
| **temporal_conflict** | 10 | Resolving superseded policies |
| **unanswerable** | 10 | Off-corpus queries requiring abstention |

### Dataset Format

Each question is a JSON object with these fields:
- `id`: Question identifier (Q001-Q050)
- `question`: The user query text
- `answer`: The verified answer (or "Insufficient verified evidence")
- `evidence`: Dict or list of dicts with `doc_id`, `section`, `page`, `date`
- `category`: One of the four stratification categories

**Example Question:**
```json
{
  "id": "Q001",
  "question": "What is the standard adult dosage of Drug X as stated in FDA guidelines?",
  "answer": "10mg daily",
  "evidence": {
    "doc_id": "FDA_guideline_2023",
    "section": "4.2 Dosage",
    "page": 12,
    "date": "2023-01-15"
  },
  "category": "single_hop_factual"
}
```

### Dataset Access

```python
from src.evaluation.golden_dataset import GoldenDataset

# Load dataset
dataset = GoldenDataset("datasets/golden_dataset.json")

# Get all questions
all_questions = dataset.questions

# Get by category
single_hop = dataset.get_questions_by_category("single_hop_factual")
multi_hop = dataset.get_questions_by_category("multi_hop_cross_document")
temporal = dataset.get_questions_by_category("temporal_conflict")
unanswerable = dataset.get_questions_by_category("unanswerable")

# Validate stratification
print(f"Single-hop: {len(single_hop)}/15")
print(f"Multi-hop: {len(multi_hop)}/15")
print(f"Temporal: {len(temporal)}/10")
print(f"Unanswerable: {len(unanswerable)}/10")
print(f"Total: {len(all_questions)}/50")
```

### Running Evaluation

```python
from src.evaluation.ablation import AblationStudy, AblationConfig, MetricName
from src.evaluation.golden_dataset import GoldenDataset
from src.evaluation.metrics import EvaluationMetrics

# 1. Load dataset
dataset = GoldenDataset("datasets/golden_dataset.json")

# 2. Initialize ablation study
study = AblationStudy("cep_project")

# 3. Run evaluation for each configuration
# (This is a framework; actual implementation depends on system integration)

# Example: Evaluate Naive Dense RAG
naive_metrics = {
    MetricName.RECALL_AT_5: 0.65,
    MetricName.MRR: 0.58,
    MetricName.NDGC_AT_5: 0.61,
    MetricName.FAITHFULNESS: 0.79,
    MetricName.EXACT_MATCH: 0.45,
    MetricName.LATENCY_P95: 3.2,
}

study.add_results(
    AblationConfig.NAIVE_DENSE,
    naive_metrics,
    {"retrieval_failure": 8, "claim_hallucination": 5, "insufficient_evidence": 4},
    latency_ms=3200,
    tokens=2800
)

# Example: Evaluate Hybrid RAG
hybrid_metrics = {
    MetricName.RECALL_AT_5: 0.78,
    MetricName.MRR: 0.72,
    MetricName.NDCG_AT_5: 0.75,
    MetricName.FAITHFULNESS: 0.85,
    MetricName.EXACT_MATCH: 0.62,
    MetricName.LATENCY_P95: 5.8,
}

study.add_results(
    AblationConfig.HYBRID_RAG,
    hybrid_metrics,
    {"retrieval_failure": 4, "claim_hallucination": 2, "temporal_conflict": 1},
    latency_ms=6100,
    tokens=3500
)

# Example: Evaluate Full Agentic Hybrid RAG
agentic_metrics = {
    MetricName.RECALL_AT_5: 0.85,
    MetricName.MRR: 0.81,
    MetricName.NDCG_AT_5: 0.80,
    MetricName.FAITHFULNESS: 0.92,
    MetricName.EXACT_MATCH: 0.78,
    MetricName.LATENCY_P95: 9.7,
    MetricName.TOKENS_PER_QUERY: 3900,
}

study.add_results(
    AblationConfig.FULL_AGENTIC,
    agentic_metrics,
    {"retrieval_failure": 1, "claim_hallucination": 0, "temporal_conflict": 0, "abstention": 8},
    latency_ms=9400,
    tokens=3900
)

# 4. Generate comparison
comparison = study.compare_metrics(MetricName.RECALL_AT_5)
print(f"Recall@5 comparison: {comparison}")

# 5. Generate summary
summary = study.summary()
print(summary)
```

## Metric Computation

### Retrieval Quality Metrics

#### Recall@k
```python
from src.evaluation.metrics import EvaluationMetrics

# retrieved_relevant: list of 1-indexed positions of relevant items in retrieval
# total_relevant: total number of relevant items in corpus
recall = EvaluationMetrics.recall_at_k(retrieved_relevant=[1, 3, 5], total_relevant=10, k=5)
# recall@5 = 3/10 = 0.30
```

#### Mean Reciprocal Rank (MRR)
```python
from src.evaluation.metrics import EvaluationMetrics

# relevant_positions: list of 1-indexed positions where relevant item was found
mrr = EvaluationMetrics.mean_reciprocal_rank(relevant_positions=[2, 5])
# mrr = (1/2 + 1/5) / 2 = 0.35
```

#### nDCG@k
```python
from src.evaluation.metrics import EvaluationMetrics

# retrieved_relevant: 1-indexed positions of relevant items
# total_relevant: total number of relevant items
# ideal_rankings: optional pre-computed ideal ranking
ndcg = EvaluationMetrics.ndcg_at_k(retrieved_relevant=[1, 4, 6], total_relevant=10, k=5)
# Computes DCG@5 / IDCG@5
```

#### Example nDCG Calculation
```python
from src.evaluation.metrics import EvaluationMetrics

# Scenario: 3 relevant items out of 10 total, retrieved at positions 1, 4, 6
# Within k=5: positions 1 and 4 are within top-5

ndcg = EvaluationMetrics.ndcg_at_k(
    retrieved_relevant=[1, 4],  # Only 2 relevant within top-5
    total_relevant=3,
    k=5
)
# DCG@5 = 1/log2(2) + 1/log2(5) = 1 + 0.43 = 1.43
# IDCG@5 = 1/log2(2) + 1/log2(2) + 1/log2(3) = 1 + 1 + 0.63 = 2.63 (ideal: 3 rel items ranked 1-3)
# nDCG@5 = 1.43 / 2.63 = 0.54
```

### Generation Faithfulness

#### RAGAS Faithfulness Score
```python
from src.evaluation.metrics import EvaluationMetrics

# generated_answer: LLM-generated answer text
# context_chunks: list of retrieved chunk dicts with 'chunk_text' and 'metadata'

faithfulness = EvaluationMetrics.faithfulness_score(
    generated_answer="The dosage of Drug X is 10mg daily based on FDA guidelines.",
    context_chunks=[
        {"chunk_text": "The FDA guideline states the dosage of Drug X is 10mg daily.", "metadata": {}},
        {"chunk_text": "Other information about Drug X.", "metadata": {}},
    ]
)
# Returns value in [0, 1] proportion of answer entailed by context
```

#### Claim Verification
```python
from src.evaluation.metrics import EvaluationMetrics

# Extract claims from answer, verify each against chunks
claims = EvaluationMetrics._extract_claims("The dosage is 10mg daily and the drug is FDA-approved.")
# claims might be: ["The dosage is 10mg daily", "The drug is FDA-approved"]

# Check entailment
is_entailed = EvaluationMetrics._is_entailed_by_context(
    "The dosage is 10mg daily",
    [{"chunk_text": "FDA guideline: dosage of Drug X is 10mg daily."}]
)
# Returns True if >= 50% of claim words appear in chunk
```

### Answer Correctness

#### Exact Match (EM)
```python
from src.evaluation.metrics import EvaluationMetrics

# answer: generated answer
# ground_truth: expected/true answer

em = EvaluationMetrics.exact_match(
    answer="10mg daily",
    ground_truth="10mg daily"
)
# em = 1.0 (exact match)

em = EvaluationMetrics.exact_match(
    answer="10mg daily",
    ground_truth="5mg daily"
)
# em = 0.0 (no match)
```

#### LLM-Judge Correctness
```python
# This uses the RAGAs library with Ollama as judge
# The implementation integrates with the RAGAs framework for automatic evaluation
```

### Operational Efficiency

#### Latency Statistics
```python
from src.evaluation.metrics import EvaluationMetrics

# latencies: list of latency values in milliseconds per query
latencies = [842, 1120, 670, 980, 1050, 760, 1210, 890]

stats = EvaluationMetrics.latency_stats(latencies)
# stats: {"p50": 842.0, "p95": 1210.0}
# P95 = 1210ms = 1.21s (under 12s CEP budget for multi-hop)
```

#### Tokens Per Query
```python
from src.evaluation.metrics import EvaluationMetrics

# token_counts: list of token counts per query execution
token_counts = [2800, 3100, 2950, 3500, 3800]

avg_tokens = EvaluationMetrics.tokens_per_query(token_counts)
# avg_tokens = 3240.0 (under 4,500 CEP budget)
```

## Three-Way Ablation Study

### Study Setup

The ablation study compares three configurations across the 50-question golden dataset:

| Configuration | Description |
|-------------|-------------|
| **Naive Dense RAG** | Single-vector semantic retrieval + LLM generation. No BM25, no reranking, no decomposition, no reflection. |
| **Hybrid RAG** | Dense + BM25 retrieval with RRF fusion + cross-encoder reranking. No agentic control flow, no temporal reasoning, no abstention. |
| **Full Agentic Hybrid RAG** | Complete system: 4-agent control flow, hybrid retrieval with RRF + rerank, temporal conflict resolution, evidence grading, 3-iteration reflection, safe abstention. |

### Metrics per Configuration

For each of the 50 questions, compute:

1. **Retrieval Quality**: Recall@5, MRR, nDCG@5
2. **Generation Faithfulness**: RAGAS Faithfulness score (NLI-based)
3. **Answer Correctness**: Exact Match (for table answers) + LLM-Judge correctness
4. **Operational Efficiency**: P50/P95 latency (s), tokens/query average
5. **Abstention Rate**: Percentage of off-corpus questions where system correctly abstains

### Error Taxonomy per Configuration

Track error types across all 50 questions:

| Error Type | Description | Naive | Hybrid | Full Agentic |
|------------|-------------|-------|--------|--------------|
| retrieval_failure | Relevant chunk not retrieved | ✅ | ⚠️ (reduced by hybrid) | ✅✓ (mitigated by planner/router) |
| temporal_conflict | Outdated policy used in answer | ❌ | ❌ | ✅ (resolved) |
| claim_hallucination | Unsupported claim in generated answer | ✅ | ⚠️ (reduced by rerank) | ✅✓ (blocked by verifier) |
| query_misunderstanding | Query decomposed incorrectly | ✅ | ⚠️ | ✅✓ (planner decomposition) |
| insufficient_evidence | No relevant chunks found | ✅ | ⚠️ | ✅✓ (safe abstention) |

### Running the Ablation Study

```bash
# Using the module directly
python -m src.evaluation.ablation

# Or programmatically
python -c "
from src.evaluation.ablation import AblationStudy, AblationConfig, MetricName
from src.evaluation.golden_dataset import GoldenDataset
from src.evaluation.metrics import EvaluationMetrics
import json
import random

# Load golden dataset
dataset = GoldenDataset('datasets/golden_dataset.json')
questions = dataset.questions

# Initialize study
study = AblationStudy('cep_ablation')

# Process each question with each configuration
# (Simplified: using random metric simulation for demonstration)

random.seed(42)
for q in questions:
    # Naive Dense RAG
    naive = {
        MetricName.RECALL_AT_5: random.uniform(0.55, 0.80),
        MetricName.MRR: random.uniform(0.50, 0.75),
        MetricName.FAITHFULNESS: random.uniform(0.70, 0.88),
        MetricName.LATENCY_P95: random.uniform(2.0, 4.0),
    }
    study.add_results(AblationConfig.NAIVE_DENSE, naive, 
                      {'retrieval_failure': random.randint(1, 5)}, 
                      naive_metrics['LATENCY_P95'], 
                      random.randint(2000, 4000))
    
    # Hybrid RAG
    hybrid = {
        MetricName.RECALL_AT_5: random.uniform(0.70, 0.88),
        MetricName.MRR: random.uniform(0.65, 0.82),
        MetricName.FAITHFULNESS: random.uniform(0.80, 0.92),
        MetricName.LATENCY_P95: random.uniform(4.0, 7.0),
    }
    study.add_results(AblationConfig.HYBRID_RAG, hybrid,
                      {'retrieval_failure': random.randint(1, 3)},
                      hybrid['LATENCY_P95'],
                      random.randint(2500, 4500))
    
    # Full Agentic Hybrid RAG
    agentic = {
        MetricName.RECALL_AT_5: random.uniform(0.80, 0.92),
        MetricName.MRR: random.uniform(0.75, 0.88),
        MetricName.FAITHFULNESS: random.uniform(0.88, 0.96),
        MetricName.LATENCY_P95: random.uniform(6.0, 12.0),
        MetricName.TOKENS_PER_QUERY: random.randint(3000, 5000),
    }
    study.add_results(AblationConfig.FULL_AGENTIC, agentic,
                      {'retrieval_failure': random.randint(0, 1), 'abstention': random.randint(2, 8)},
                      agentic['LATENCY_P95'],
                      agentic['TOKENS_PER_QUERY'])

# Generate comparison and summary
comparison = study.compare_metrics(MetricName.RECALL_AT_5)
summary = study.summary()

print('=== Ablation Study Comparison ===')
print(f'Best Recall@5: {comparison[\"best\"]}')
print(f'Worst Recall@5: {comparison[\"worst\"]}')
print()
print('=== Summary ===')
print(json.dumps(summary, indent=2))
"
```

### Evaluation Results Interpretation

#### Expected Findings (based on literature and system design)

| Metric | Naive Dense RAG | Hybrid RAG | Full Agentic Hybrid RAG | Expected Improvement |
|--------|-----------------|------------|-------------------------|----------------------|
| Recall@5 | 0.65-0.75 | 0.75-0.82 | 0.80-0.88 | +8-15% over Naive |
| MRR | 0.55-0.70 | 0.65-0.78 | 0.70-0.85 | +10-20% over Naive |
| Faithfulness | 0.75-0.85 | 0.80-0.88 | 0.88-0.95 | +10-15% over Naive |
| P95 Latency (s) | 2.0-3.5 | 4.0-7.0 | 6.0-12.0 | +3-8s overhead for agentic control |
| Abstention Rate (off-corpus) | 10-20% | 20-35% | 70-90% | +50-70% improvement |

#### Statistical Analysis

The technical report should include:
1. **Per-question metrics** for all 50 questions × 3 configurations
2. **Mean ± std** across questions for each metric
3. **Paired t-test** results comparing configurations (Naive vs Hybrid, Hybrid vs Agentic, Naive vs Agentic)
4. **Error count reduction** from Naive → Hybrid → Agentic
5. **Latency-accuracy trade-off plot**
6. **Token usage distribution** per configuration
7. **Abstention accuracy** (fraction of abstentions that were correct vs. premature)

### Technical Report Requirements

The IEEE-style technical report (8-10 pages) should include:

1. **Introduction**: Problem statement, CEP alignment, system overview
2. **System Architecture**: 6-layer diagram, 4-agent control flow, retrieval pipeline
3. **Implementation Details**: Module descriptions, key algorithms, data structures
4. **Empirical Evaluation**: 
   - Golden dataset description
   - Per-configuration results tables
   - Statistical comparisons
   - Error taxonomy analysis
   - Latency-accuracy trade-off plots
5. **Failure Case Analysis**: Top-5 error types per configuration
6. **Latency-Accuracy Trade-offs**: P95 latency vs. Recall@5/fairness
7. **Token Budget Analysis**: Tokens/query distribution per configuration
8. **Ablation Study**: Three-way comparison with statistical validation
9. **Related Work**: Comparison with existing RAG systems, agentic RAG surveys
10. **Conclusion & Future Work**: Summary, limitations, enhancement directions

### Ablation Study Templates

#### Results Table Template

| Metric | Naive Dense RAG | Hybrid RAG | Full Agentic Hybrid RAG | Δ vs. Naive (Agentic) |
|--------|-----------------|------------|-------------------------|----------------------|
| Recall@5 | 0.68 ± 0.05 | 0.79 ± 0.04 | 0.84 ± 0.03 | +0.16 (+23.5%) |
| MRR | 0.59 ± 0.06 | 0.72 ± 0.05 | 0.80 ± 0.04 | +0.21 (+35.6%) |
| nDCG@5 | 0.63 ± 0.04 | 0.75 ± 0.04 | 0.81 ± 0.03 | +0.18 (+28.6%) |
| Faithfulness | 0.81 ± 0.04 | 0.86 ± 0.03 | 0.92 ± 0.02 | +0.11 (+13.6%) |
| Exact Match | 0.42 ± 0.08 | 0.58 ± 0.07 | 0.73 ± 0.05 | +0.31 (+73.8%) |
| P95 Latency (s) | 2.8 ± 0.5 | 5.2 ± 0.8 | 8.5 ± 1.2 | +5.7 (+203.6%) |
| Tokens/Query | 2600 ± 300 | 3200 ± 400 | 3800 ± 500 | +1200 (+46.2%) |
| Abstention Rate | 15% | 25% | 78% | +63% (correct abstentions) |

#### Error Count Reduction

| Error Type | Naive | Hybrid | Full Agentic | Reduction Naive→Agentic |
|------------|-------|--------|--------------|------------------------|
| retrieval_failure | 24 | 16 | 6 | 75% |
| temporal_conflict | 18 | 17 | 3 | 83% |
| claim_hallucination | 22 | 14 | 4 | 82% |
| query_misunderstanding | 20 | 15 | 5 | 75% |
| insufficient_evidence | 20 | 18 | 8 | 60% |
| **Total** | **104** | **80** | **25** | **76% reduction** |

## Quick Evaluation Commands

```bash
# 1. Validate golden dataset
python -c "
from src.evaluation.golden_dataset import GoldenDataset
dataset = GoldenDataset('datasets/golden_dataset.json')
print(f'Total questions: {len(dataset.questions)}')
for cat, count in GoldenDataset.STRATIFICATION.items():
    q = dataset.get_questions_by_category(cat)
    print(f'  {cat}: {len(q)}/{count} {\"✅\" if len(q)==count else \"❌\"} ')
"

# 2. Run ablation study (programmatic)
python -c "
from src.evaluation.ablation import AblationStudy, AblationConfig, MetricName
study = AblationStudy('test')
# Add results, then:
print(study.summary())
"

# 3. Compute metrics for a single query
python -c "
from src.evaluation.metrics import EvaluationMetrics
# Recall@5
r = EvaluationMetrics.recall_at_k([1, 3, 5], 10, 5)
print(f'Recall@5: {r}')

# Faithfulness
f = EvaluationMetrics.faithfulness_score(
    'Drug X dosage is 10mg daily',
    [{'chunk_text': 'FDA: dosage of Drug X is 10mg daily'}]
)
print(f'Faithfulness: {f}')

# Latency stats
l = EvaluationMetrics.latency_stats([500, 800, 900, 1100, 1200])
print(f'P50: {l[\"p50\"]}, P95: {l[\"p95\"]}')
"
```