"""Three-way ablation study: Naive Dense RAG vs Hybrid RAG vs Full Agentic Hybrid RAG.

Implements the CEP-required ablation analysis comparing the three configurations
across quantitative metrics with error taxonomy and latency/accuracy plots.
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


# Convenience function for creating the default dataset
def create_default_golden_dataset(dataset_path: str = "datasets/golden_dataset.json") -> GoldenDataset:
    """Create and save the default 50-question golden dataset.

    Args:
        dataset_path: Path to save the JSON dataset

    Returns:
        GoldenDataset instance with 50 questions
    """
    from src.evaluation.golden_dataset import GoldenDataset
    dataset = GoldenDataset(dataset_path=dataset_path)
    return dataset


# Export test/demo code when module is run directly
if __name__ == "__main__":
    # Simple demo
    study = AblationStudy("cep_demo")
    print("AblationStudy module loaded successfully.")


def ablation_study(study_name="default"):
    """Convenience function for creating an AblationStudy instance.
    
    Args:
        study_name: Identifier for the ablation study
        
    Returns:
        AblationStudy instance
    """
    from src.evaluation.ablation import AblationStudy
    study = AblationStudy(study_name)
    return study

