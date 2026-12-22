"""Evaluation module for ablation experiments and metrics.

Implements the CEP-required 50-question golden evaluation dataset stratified across
four categories: single-hop factual (15), multi-hop cross-document synthesis (15),
temporal conflict resolution (10), and unanswerable/out-of-scope traps (10).

Also implements three-way ablation comparison between:
- Naive Dense RAG
- Hybrid RAG
- Full Agentic Hybrid RAG

Measures: Recall@5, MRR, nDCG@5, RAGAS Faithfulness, Exact Match (tables),
LLM-Judge correctness, P50/P95 latency, and token usage.
"""

from .ablation_study import AblationStudy, ablation_study
from .golden_dataset import GoldenDataset, golden_dataset
from .metrics import EvaluationMetrics, evaluation_metrics

__all__ = [
    "AblationStudy",
    "ablation_study",
    "GoldenDataset",
    "golden_dataset",
    "EvaluationMetrics",
    "evaluation_metrics",
]
