"""Four specialized agent roles for the Agentic Hybrid RAG system.

This package implements the four specialized agent nodes in the LangGraph state machine:
1. Planner & Query Decomposer Agent - Classifies queries and decomposes complex questions
2. Tool-Use & Retrieval Router - Dynamically selects between hybrid search, table lookup,
   metadata date filters, and fallback tools
3. Relevance & Conflict Grader (Self-Reflection Node) - Evaluates retrieved chunks for
   sufficiency and temporal validity; triggers query reformulation
4. Grounded Synthesizer & Citation Verifier - Generates final answer with inline citations
   and enforces safe abstention when verified evidence is unavailable

The agents operate as a state-machine/graph with conditional branching, evidence grading,
reflection with bounded iterations (max 3), and graceful error handling.
"""

from .planner import PlannerDecomposerAgent
from .router import ToolUseRetrievalRouter
from .grader import RelevanceConflictGrader
from .synthesizer import GroundedSynthesizerCitationVerifier

__all__ = [
    "PlannerDecomposerAgent",
    "ToolUseRetrievalRouter",
    "RelevanceConflictGrader",
    "GroundedSynthesizerCitationVerifier",
]
