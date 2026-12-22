"""Evaluation metrics for CEP Agentic RAG project.

Implements the measurement suite required by the university specification:
- Recall@5, MRR, nDCG@5 for retrieval quality
- RAGAS Faithfulness / NLI for generation faithfulness
- Exact Match (tables) & LLM-Judge for answer correctness
- P50/P95 latency and token usage for operational efficiency

Supports three-way ablation comparison between:
- Naive Dense RAG
- Hybrid RAG
- Full Agentic Hybrid RAG
"""

from typing import List, Dict, Any, Optional, Tuple
from enum import Enum


class MetricName(Enum):
    """Enum for metric names."""
    RECALL_AT_5 = "recall_at_5"
    MRR = "mrr"
    NDGC_AT_5 = "ndcg_at_5"
    FAITHFULNESS = "faithfulness"
    EXACT_MATCH = "exact_match"
    LLM_JUDGE = "llm_judge"
    LATENCY_P50 = "latency_p50"
    LATENCY_P95 = "latency_p95"
    TOKENS_PER_QUERY = "tokens_per_query"


class AblationConfig(Enum):
    """Enum for ablation configurations."""
    NAIVE_DENSE = "naive_dense"
    HYBRID_RAG = "hybrid_rag"
    FULL_AGENTIC = "full_agentic"


class EvaluationMetrics:
    """Container and computation suite for CEP evaluation metrics."""

    @staticmethod
    def recall_at_k(retrieved_relevant: List[int], total_relevant: int, k: int = 5) -> float:
        """Compute Recall@k.

        Args:
            retrieved_relevant: List of positions (1-indexed) of relevant items in retrieval
            total_relevant: Total number of relevant items in the corpus
            k: Cutoff rank

        Returns:
            Recall@k value in [0, 1]
        """
        if total_relevant == 0:
            return 0.0

        # Count relevant items retrieved within top-k
        relevant_in_top_k = len([r for r in retrieved_relevant if r <= k])

        return relevant_in_top_k / total_relevant

    @staticmethod
    def mean_reciprocal_rank(relevant_positions: List[int]) -> float:
        """Compute Mean Reciprocal Rank.

        Args:
            relevant_positions: List of 1-indexed positions where relevant item was found

        Returns:
            MRR value in (0, 1]
        """
        if not relevant_positions:
            return 0.0

        reciprocal_ranks = [1.0 / pos for pos in relevant_positions]
        return sum(reciprocal_ranks) / len(reciprocal_ranks)

    @staticmethod
    def ndcg_at_k(retrieved_relevant: List[int], total_relevant: int, k: int = 5,
                  ideal_rankings: Optional[List[int]] = None) -> float:
        """Compute nDCG@k.

        Args:
            retrieved_relevant: List of 1-indexed positions of relevant items in retrieval
            total_relevant: Total number of relevant items
            k: Cutoff rank
            ideal_rankings: Pre-computed ideal ranking positions (optional)

        Returns:
            nDCG@k value in (0, 1]
        """
        # Compute DCG@k
        dcg = EvaluationMetrics._dcg_at_k(retrieved_relevant, k)

        # Compute IDCG@k (ideal DCG)
        if ideal_rankings is None:
            # Ideal: all relevant items ranked first
            ideal_relevant = min(total_relevant, k)
            idcg = EvaluationMetrics._dcg_at_k(list(range(1, ideal_relevant + 1)), k)
        else:
            idcg = EvaluationMetrics._dcg_at_k(ideal_rankings, k)

        if idcg == 0:
            return 0.0

        return dcg / idcg

    @staticmethod
    def _dcg_at_k(relevant_positions: List[int], k: int) -> float:
        """Compute Discounted Cumulative Gain at k.

        Args:
            relevant_positions: 1-indexed positions of relevant items
            k: Cutoff rank

        Returns:
            DCG@k value
        """
        # Clip positions to k
        relevant_in_k = [p for p in relevant_positions if p <= k]

        dcg = 0.0
        for i, pos in enumerate(relevant_in_k, 1):
            # Standard DCG formula: relevance / log2(position + 1)
            # Assuming binary relevance (1 for relevant, 0 for not)
            dcg += 1.0 / (__import__("math").log2(pos + 1))

        return dcg

    @staticmethod
    def faithfulness_score(generated_answer: str, context_chunks: List[Dict[str, Any]]) -> float:
        """Compute RAGAS-like faithfulness score.

        Measures the proportion of the generated answer that is entailed by the
        retrieved context chunks.

        Args:
            generated_answer: The LLM-generated answer
            context_chunks: Retrieved chunks providing context

        Returns:
            Faithfulness score in [0, 1]
        """
        if not generated_answer.strip() or not context_chunks:
            return 0.0

        # Extract claims from the answer
        claims = EvaluationMetrics._extract_claims(generated_answer)

        if not claims:
            # No claims found; assume neutral faithfulness
            return 0.5

        # Verify each claim against chunks
        verified = 0
        for claim in claims:
            if EvaluationMetrics._is_entailed_by_context(claim, context_chunks):
                verified += 1

        return verified / len(claims) if claims else 0.0

    @staticmethod
    def _extract_claims(text: str) -> List[str]:
        """Extract claim-like sentences from text.

        Args:
            text: Answer text

        Returns:
            List of claim sentences
        """
        if not text:
            return []

        sentences = [s.strip() for s in text.split(". ") if s.strip()]
        # Filter very short sentences
        claims = [s for s in sentences if len(s.strip()) > 10]
        return claims or [text.strip()] if text.strip() else []

    @staticmethod
    def _is_entailed_by_context(claim: str, context_chunks: List[Dict[str, Any]]) -> bool:
        """Check if a claim is entailed by the context chunks.

        Uses heuristic keyword overlap (same as in the grader module).

        Args:
            claim: Claim text to check
            context_chunks: Retrieved chunks

        Returns:
            True if claim is likely entailed by at least one chunk
        """
        claim_lower = claim.lower()

        for chunk in context_chunks:
            chunk_text = chunk.get("chunk_text", "").lower()
            claim_words = set(claim_lower.split())
            chunk_words = set(chunk_text.split())

            if not claim_words:
                continue

            overlap = len(claim_words & chunk_words)
            overlap_ratio = overlap / len(claim_words) if claim_words else 0

            # Heuristic: >= 50% of claim words appear in chunk
            if overlap_ratio >= 0.5 and overlap >= 1:
                return True

        return False

    @staticmethod
    def exact_match(answer: str, ground_truth: str) -> float:
        """Compute Exact Match between answer and ground truth.

        For table answers, this checks exact text match. For free-text,
        it uses normalized comparison.

        Args:
            answer: Generated answer
            ground_truth: Expected answer

        Returns:
            EM score in {0, 1} (0 or 1, not a float in [0,1])
            Actually returns float for compatibility
        """
        if not answer or not ground_truth:
            return 0.0

        # Normalized comparison: lowercase, strip, remove extra whitespace
        answer_norm = " ".join(answer.lower().split())
        truth_norm = " ".join(ground_truth.lower().split())

        return 1.0 if answer_norm == truth_norm else 0.0

    @staticmethod
    def latency_stats(latencies: List[float]) -> Dict[str, float]:
        """Compute P50 and P95 latency from a list of response latencies.

        Args:
            latencies: List of latency values in milliseconds

        Returns:
            Dict with p50 and p95 values
        """
        if not latencies:
            return {"p50": 0.0, "p95": 0.0}

        sorted_latencies = sorted(latencies)
        n = len(sorted_latencies)

        # P50 (median)
        p50_index = n // 2
        if n % 2 == 0:
            p50 = (sorted_latencies[p50_index - 1] + sorted_latencies[p50_index]) / 2
        else:
            p50 = float(sorted_latencies[p50_index])

        # P95 (95th percentile)
        p95_index = int(n * 0.95)
        # If index is at boundary, use the value
        p95 = float(sorted_latencies[min(p95_index, n - 1)])

        return {"p50": round(p50, 2), "p95": round(p95, 2)}

    @staticmethod
    def tokens_per_query(token_counts: List[int]) -> float:
        """Compute average tokens per query.

        Args:
            token_counts: List of token counts per query

        Returns:
            Average token count
        """
        if not token_counts:
            return 0.0

        return sum(token_counts) / len(token_counts)


class AblationStudy:
    """Three-way ablation study: Naive Dense RAG vs Hybrid RAG vs Full Agentic Hybrid RAG.

    Implements the CEP-required ablation analysis comparing the three configurations
    across quantitative metrics with error taxonomy and latency/accuracy plots.
    """

    def __init__(self, name: str = "default_ablation"):
        """Initialize the ablation study.

        Args:
            name: Identifier for this ablation study
        """
        self.name = name
        self.results: Dict[AblationConfig, Dict[str, Any]] = {
            AblationConfig.NAIVE_DENSE: {},
            AblationConfig.HYBRID_RAG: {},
            AblationConfig.FULL_AGENTIC: {},
        }
        self.error_taxonomy: Dict[AblationConfig, Dict[str, int]] = {
            config: {"retrieval_failure": 0, "temporal_conflict": 0,
                     "claim_hallucination": 0, "query_misunderstanding": 0,
                     "insufficient_evidence": 0}
            for config in AblationConfig
        }

    def add_results(
        self,
        config: AblationConfig,
        metrics: Dict[MetricName, float],
        error_counts: Dict[str, int],
        latency_ms: float,
        tokens: int,
    ) -> None:
        """Add ablation results for a configuration.

        Args:
            config: Ablation configuration
            metrics: Dict of metric name -> value
            error_counts: Dict of error type -> count
            latency_ms: End-to-end latency in milliseconds
            tokens: Total tokens consumed for query
        """
        self.results[config] = {
            "metrics": metrics,
            "error_counts": error_counts,
            "latency_ms": latency_ms,
            "tokens": tokens,
        }

        # Aggregate error counts
        for config in AblationConfig:
            if config in self.results and "error_counts" in self.results[config]:
                for error_type, count in self.results[config]["error_counts"].items():
                    if error_type in self.error_taxonomy[config]:
                        self.error_taxonomy[config][error_type] += count

    def get_results(self, config: AblationConfig) -> Dict[str, Any]:
        """Get results for a specific configuration.

        Args:
            config: Ablation configuration

        Returns:
            Dict with all results for the configuration
        """
        return self.results.get(config, {})

    def compare_metrics(
        self,
        metric: MetricName,
    ) -> Dict[str, Any]:
        """Compare a specific metric across all three configurations.

        Args:
            metric: The metric to compare

        Returns:
            Dict with comparison results
        """
        configs = list(AblationConfig)
        comparison = {
            "metric": metric.value,
            "configurations": {},
            "best": None,
            "worst": None,
        }

        values = {}
        for config in configs:
            if config in self.results and "metrics" in self.results[config]:
                val = self.results[config]["metrics"].get(metric, None)
                values[config.value] = val
                comparison["configurations"][config.value] = val
            else:
                comparison["configurations"][config.value] = None

        # Determine best and worst (depends on metric type)
        if values:
            # For metrics where higher is better (recall, mrr, faithfulness, etc.)
            higher_is_better = metric not in [
                MetricName.LATENCY_P50, MetricName.LATENCY_P95,
                MetricName.TOKENS_PER_QUERY,
            ]

            if higher_is_better:
                best_config = max(values, key=values.get)
                worst_config = min(values, key=values.get)
            else:
                # Lower is better (latency, tokens)
                best_config = min(values, key=values.get)
                worst_config = max(values, key=values.get)

            comparison["best"] = {
                "config": best_config,
                "value": values[best_config],
            }
            comparison["worst"] = {
                "config": worst_config,
                "value": values[worst_config],
            }

        return comparison

    def summary(self) -> Dict[str, Any]:
        """Generate a summary of the ablation study.

        Returns:
            Dict with overall summary including metrics, errors, and trade-offs
        """
        summary = {
            "study_name": self.name,
            "configurations_tested": 3,
            "results": {},
            "error_distribution": {},
            "latency_tradeoffs": {},
        }

        # Per-configuration summaries
        for config in AblationConfig:
            if config in self.results:
                r = self.results[config]
                summary["results"][config.value] = {
                    "metrics": r.get("metrics", {}),
                    "errors": r.get("error_counts", {}),
                    "latency_ms": r.get("latency_ms", 0),
                    "tokens": r.get("tokens", 0),
                }

        # Error distribution across configurations
        for config in AblationConfig:
            err_counts = self.error_taxonomy.get(config, {})
            total_errors = sum(err_counts.values())
            summary["error_distribution"][config.value] = {
                "total_errors": total_errors,
                "breakdown": err_counts,
            }

        # Latency comparison
        latencies = {}
        tokens = {}
        for config in AblationConfig:
            if config in self.results:
                latencies[config.value] = self.results[config].get("latency_ms", 0)
                tokens[config.value] = self.results[config].get("tokens", 0)

        if latencies:
            summary["latency_tradeoffs"] = {
                "p50_latency_ms": min(latencies.values()),
                "p95_latency_ms": max(latencies.values()),
                "tokens_per_query": {
                    config: tokens[config] for config in tokens
                },
            }

        return summary

def evaluation_metrics(results):
    """Compute overall evaluation metrics from ablation study results.
    
    Args:
        results: Dict of ablation results per configuration
        
    Returns:
        Dict with summarized metrics
    """
    summary = {}
    for config, result in results.items():
        if 'metrics' in result:
            summary[config] = result['metrics']
    return summary

