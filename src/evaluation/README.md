# Evaluation Module

This module implements the three-way ablation study evaluation and the 50-question golden evaluation dataset with stratified categories.

## Ablation Study

Compares three RAG configurations across the 50-question golden dataset:

| Metric | Naive Dense RAG | Hybrid RAG | Full Agentic Hybrid RAG |
|--------|-----------------|------------|-------------------------|
| Recall@5 | Measured | Measured | Measured |
| MRR | Measured | Measured | Measured |
| nDCG@5 | Measured | Measured | Measured |
| Faithfulness | Measured | Measured | Measured |
| Exact Match (Tables) | Baseline | Baseline | >= +20% over Naive |
| LLM-Judge Correctness | Baseline | Baseline | >= +20% over Naive |
| P95 Latency (s) | Measured | Measured | < 12.0 (multi-hop) / < 4.0 (single-hop) |
| Tokens/Query | Measured | Measured | Bounded & optimized |
| Abstention Rate | Low (hallucinations) | Medium | >= 90% on off-corpus queries |

### Three Configurations

1. **Naive Dense RAG**: Dense FAISS retrieval only, no reranking, no metadata filtering, direct LLM synthesis
2. **Hybrid RAG**: Dense + BM25 → RRF → Cross-encoder rerank → LLM synthesis (no agentic reflection)
3. **Full Agentic Hybrid RAG**: Complete 4-agent LangGraph workflow with grading, reflection, query reformulation, and safe abstention

### 50-Question Golden Dataset Stratification

The dataset is stratified across four categories as specified by CEP requirements:

| Category | Count | Description |
|----------|-------|-------------|
| **single_hop_factual** | 15 questions | Direct answer from one document |
| **multi_hop_cross_document** | 15 questions | Synthesis across 2+ documents/tables |
| **temporal_conflict** | 10 questions | Resolving superseded policies |
| **unanswerable** | 10 questions | Off-corpus queries requiring abstention |

### Key Files

- `golden_dataset.py`: `GoldenDataset` class with 50 questions; `golden_dataset()` convenience function; stratification across 4 categories
- `metrics.py`: `RecallAtK`, `MRR`, `nDCGAtK`, `faithfulness_score`, `exact_match_tables`, `llm_judge_correctness`
- `ablation_study.py`: `AblationStudy` class; `ablation_study()` function; three-way comparison; statistical analysis

### Evaluation Metrics

- **Recall@K**: Fraction of questions where at least one relevant chunk appears in top-K retrieval
- **MRR (Mean Reciprocal Rank)**: Average of reciprocal ranks of first relevant chunk across questions
- **nDCG@K**: Normalized discounted cumulative gain at K, grading relevance positions
- **Faithfulness**: Fraction of generated claims supported by retrieved evidence
- **Exact Match (Tables)**: Exact match on drug codes, dosages, and numerical values from tables
- **LLM-Judge Correctness**: LLM-as-judge evaluation of answer correctness
- **Abstention Accuracy**: Fraction of abstentions that were correct (i.e., answer was truly unanswerable from corpus)

### Statistical Analysis

IEEE-style technical report includes:
- Mean ± std across 50 questions for each metric
- Paired t-test results comparing configurations
- Error count reduction from Naive → Hybrid → Agentic
- Latency-accuracy trade-off plot
- Token usage distribution per configuration
- Abstention accuracy analysis