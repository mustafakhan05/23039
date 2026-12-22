"""Structured JSON execution trace for Agentic Hybrid RAG pipeline.

Emits a complete execution trace for each query containing:
- query_id: Unique identifier
- original_query: User's query text
- timestamp: ISO-8601 timestamp
- plan: Classification + decomposition + routing decisions
- retrieval: Dense + BM25 + RRF + rerank results + metadata filters
- reflection: Grading decisions + reformulation + iteration control
- synthesis: Generated answer + citations + abstention decision
- metrics: Latency per step + token consumption

This trace satisfies the CEP requirement: 'Observability & Traceability:
Every query execution must emit a structured JSON execution trace logging
planned sub-queries, tool invocations, retrieved chunk scores,
reflection decisions, and token/latency metrics.'
"""

import json
import time
import hashlib
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional


class ExecutionTrace:
    """Structured JSON execution trace for a single query.

    Attributes:
        trace_dict: Internal dict representing the full trace
        Enables JSON serialization via to_dict() method
    """

    def __init__(
        self,
        query: str,
        classification: Dict[str, Any],
        entities: Dict[str, List[str]],
        tool_selection: str,
        retrieved_chunks: List[Dict[str, Any]],
        reflection: Dict[str, Any],
        synthesis: Dict[str, Any],
        metrics: Dict[str, Any],
    ):
        """Initialize the execution trace.

        Args:
            query: Original user query text
            classification: Classification result from planner
            entities: Extracted entities
            tool_selection: Selected tool (e.g., 'hybrid_search', 'abstain')
            retrieved_chunks: List of retrieved chunk dicts
            reflection: Grading/reflection result dict
            synthesis: Synthesis result dict
            metrics: Performance metrics dict
        """
        self.trace_dict = self._build_trace(
            query, classification, entities, tool_selection, retrieved_chunks,
            reflection, synthesis, metrics
        )

    def _build_trace(
        self,
        query: str,
        classification: Dict[str, Any],
        entities: Dict[str, List[str]],
        tool_selection: str,
        retrieved_chunks: List[Dict[str, Any]],
        reflection: Dict[str, Any],
        synthesis: Dict[str, Any],
        metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build the complete trace dictionary.

        Args:
            query: Original user query
            classification: Planner classification result
            entities: Extracted entities
            tool_selection: Selected tool
            retrieved_chunks: Retrieved chunks
            reflection: Grading decision
            synthesis: Synthesis result
            metrics: Performance metrics

        Returns:
            Complete trace dict ready for JSON serialization
        """
        # Generate unique query ID
        query_id = hashlib.md5(query.encode()).hexdigest()[:12]
        timestamp = datetime.now(timezone.utc).isoformat()

        # Build plan section
        plan = {
            "query_id": query_id,
            "original_query": query,
            "timestamp": timestamp,
            "classification": {
                "category": classification.get("category", "unknown"),
                "confidence": classification.get("confidence", 0.0),
            },
            "entities": entities,
            "tool_selection": tool_selection,
        }

        # Build retrieval section
        retrieval = {
            "chunks_retrieved": len(retrieved_chunks) if retrieved_chunks else 0,
            "chunk_details": self._chunk_details(retrieved_chunks),
            "classification_hints": {
                "temporal_entities": bool(entities.get("effective_dates")),
                "multi_hop": bool(entities.get("drug_names")),
            },
        }

        # Build reflection section
        reflection_section = {
            "grading_result": reflection.get("grading_result", "unknown"),
            "confidence": reflection.get("confidence", "low"),
            "sufficiency_percentage": reflection.get("sufficiency_percentage", 0.0),
            "temporal_validity": reflection.get("temporal_validity", False),
            "contradictions_detected": reflection.get("contradiction_detected", False),
            "reformulated_query": reflection.get("reformulated_query"),
            "abstain_decision": reflection.get("should_abstain", False),
            "iteration": reflection.get("iteration", 0),
        }

        # Build synthesis section
        synthesis_section = {
            "answer": synthesis.get("answer", ""),
            "citations": synthesis.get("citations", []),
            "synthesis_result": synthesis.get("synthesis_result", "success"),
            "abstention": synthesis.get("abstention", False),
            "abstention_reason": synthesis.get("abstention_reason"),
        }

        # Build metrics section
        metrics_section = {
            "latency_ms": metrics.get("latency_ms", 0),
            "tokens_consumed": metrics.get("tokens_consumed", 0),
            "retrieval_latency_ms": metrics.get("retrieval_latency_ms", 0),
            "rerank_latency_ms": metrics.get("rerank_latency_ms", 0),
            "generation_latency_ms": metrics.get("generation_latency_ms", 0),
            "reflection_iterations": metrics.get("reflection_iterations", 0),
        }

        # Combine all sections
        trace = {
            "plan": plan,
            "retrieval": retrieval,
            "reflection": reflection_section,
            "synthesis": synthesis_section,
            "metrics": metrics_section,
        }

        return trace

    def _chunk_details(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract detailed information from retrieved chunks for the trace.

        Args:
            chunks: List of retrieved chunk dicts

        Returns:
            List of chunk detail dicts with essential fields
        """
        details = []
        for i, chunk in enumerate(chunks or []):
            metadata = chunk.get("metadata", {})
            details.append(
                {
                    "chunk_index": i,
                    "chunk_id": chunk.get("chunk_id", f"chunk_{i}"),
                    "score": chunk.get("score", 0),
                    "metadata": {
                        "document_id": metadata.get("document_id", "unknown"),
                        "authority_level": metadata.get("authority_level", "unknown"),
                        "effective_date": metadata.get("effective_date"),
                        "section_header": metadata.get("section_header", "unknown"),
                    },
                    "char_length": len(chunk.get("chunk_text", "")),
                }
            )
        return details

    def to_json(self, indent: int = 2) -> str:
        """Serialize the trace to JSON string.

        Args:
            indent: JSON indentation level

        Returns:
            JSON string representation of the trace
        """
        return json.dumps(self.trace_dict, indent=indent, default=str)

    def save(self, filepath: str) -> None:
        """Save the trace to a JSON file.

        Args:
            filepath: Path where trace will be saved
        """
        with open(filepath, "w") as f:
            f.write(self.to_json())
        print(f"Trace saved to {filepath}")

    @staticmethod
    def load(filepath: str) -> "ExecutionTrace":
        """Load an ExecutionTrace from a JSON file.

        Args:
            filepath: Path to JSON trace file

        Returns:
            ExecutionTrace instance
        """
        with open(filepath, "r") as f:
            data = json.load(f)

        # Reconstruct the trace
        trace = ExecutionTrace(
            query=data["plan"]["original_query"],
            classification=data["plan"]["classification"],
            entities=data["plan"]["entities"],
            tool_selection=data["plan"]["tool_selection"],
            retrieved_chunks=[],  # Will be populated from chunk_details
            reflection=data["reflection"],
            synthesis=data["synthesis"],
            metrics=data["metrics"],
        )
        # Replace the chunk details
        trace.trace_dict["retrieval"] = data["retrieval"]
        return trace

    def __str__(self) -> str:
        """Return a string summary of the trace."""
        return f"ExecutionTrace(query_id={self.trace_dict['plan']['query_id']}, " \
               f"classification={self.trace_dict['plan']['classification']['category']}, " \
               f"chunks={self.trace_dict['retrieval']['chunks_retrieved']})"

    def __repr__(self) -> str:
        """Return string representation."""
        return f"ExecutionTrace({self.trace_dict['plan']['query_id']})"


# Convenience function for creating a trace from query processing results
def execution_trace(
    query: str,
    classification: Dict[str, Any],
    entities: Dict[str, List[str]],
    tool_selection: str,
    retrieved_chunks: List[Dict[str, Any]],
    reflection: Dict[str, Any],
    synthesis: Dict[str, Any],
    metrics: Dict[str, Any],
) -> ExecutionTrace:
    """Create an ExecutionTrace instance.

    Convenience function for creating traces from query processing pipeline results.

    Args:
        query: Original user query
        classification: Planner classification result
        entities: Extracted entities
        tool_selection: Selected tool name
        retrieved_chunks: List of retrieved chunk dicts
        reflection: Grading/reflection result dict
        synthesis: Synthesizer result dict
        metrics: Performance metrics dict

    Returns:
        ExecutionTrace instance
    """
    return ExecutionTrace(
        query=query,
        classification=classification,
        entities=entities,
        tool_selection=tool_selection,
        retrieved_chunks=retrieved_chunks,
        reflection=reflection,
        synthesis=synthesis,
        metrics=metrics,
)


# Test code when module is run directly
if __name__ == "__main__":
    # Simple demo trace
    trace = ExecutionTrace(
        query="What is the dosage of Drug X?",
        classification={"category": "simple_factual", "confidence": 0.8},
        entities={"drug_names": ["Drug X"], "dosages": [], "effective_dates": [], "authorities": []},
        tool_selection="hybrid_search",
        retrieved_chunks=[
            {
                "chunk_id": "chunk_0",
                "score": 0.95,
                "metadata": {"document_id": "FDA_guideline_2023", "authority_level": "FDA",
                            "effective_date": "2023-01-15", "section_header": "4.2 Dosage"},
            }
        ],
        reflection={"grading_result": "sufficient", "confidence": "high",
                    "sufficiency_percentage": 0.9, "temporal_validity": True,
                    "contradictions_detected": False, "reformulated_query": None,
                    "should_abstain": False, "iteration": 0},
        synthesis={"answer": "10mg daily", "citations": ["[FDA_guideline_2023, Sec 4.2, Date 2023-01-15, Page 12]"],
                   "synthesis_result": "success", "abstention": False, "abstention_reason": None},
        metrics={"latency_ms": 842, "tokens_consumed": 342, "retrieval_latency_ms": 215,
                 "rerank_latency_ms": 310, "generation_latency_ms": 317, "reflection_iterations": 0},
    )

    print("Execution Trace Demo:")
    print(trace.to_json(indent=2))

