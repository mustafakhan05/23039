"""JSON execution tracing for Agentic Hybrid RAG system.

Provides structured JSON execution trace logging for the full pipeline:
- Planned sub-queries
- Tool invocations
- Retrieved chunk scores
- Reflection decisions
- Token/latency metrics

Every query execution emits a trace with the structure defined in the CEP
requirements for observability and traceability.
"""

from .execution_trace import ExecutionTrace, execution_trace

__all__ = ["ExecutionTrace", "execution_trace"]
