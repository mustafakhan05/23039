# Datasets

This directory contains the evaluation datasets used for the CEP Agentic Hybrid RAG system.

## Golden Dataset (50-question stratified dataset)

The `golden_dataset.json` file contains 50 questions stratified across four categories as required by the CEP specification:

### Stratification Breakdown

| Category | Question Count | Description |
|----------|---------------|-------------|
| **single_hop_factual** | 15 questions | Direct answer can be found in a single document chunk |
| **multi_hop_cross_document** | 15 questions | Requires synthesis of information across 2+ documents or tables |
| **temporal_conflict** | 10 questions | Requires resolving superseded policies or date-dependent guidance |
| **unanswerable** | 10 questions | Queries whose answers are not in the corpus; should trigger abstention |

### Question Format

Each question in the golden dataset JSON has the following structure:

```json
{
  "id": "Q001",
  "question": "What is the FDA-recommended dosage of Drug X for adult patients?",
  "category": "single_hop_factual",
  "expected_answer": "5mg daily",
  "supporting_documents": ["FDA_guideline_2024"],
  "is_unanswerable": false,
  "domain": "clinical_pharmacology"
}
```

### Evaluation Uses

The 50-question dataset is used for:

1. **Ablation Study**: Comparing Naive RAG → Hybrid RAG → Full Agentic Hybrid RAG
2. **Metric Calculation**: Recall@5, MRR, nDCG@5, faithfulness, exact match, LLM-judge correctness
3. **Error Taxonomy**: Tracking retrieval_failure, temporal_conflict, claim_hallucination, query_misunderstanding, insufficient_evidence
4. **Statistical Analysis**: Mean ± std across questions; paired t-tests between configurations
5. **Abstention Analysis**: Accuracy of abstention decisions (were abstentions correct?)

### Key File

- `golden_dataset.py`: `GoldenDataset` class for loading/accessing the 50 questions; `golden_dataset()` convenience function

### Additional Datasets

- **ablation_results/**: Per-question metrics for all 50 questions × 3 configurations
- **error_analysis/**: Categorized error types per question per configuration