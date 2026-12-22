"""Temporal conflict resolution module for Agentic Hybrid RAG.

Handles resolution of superseded policies, cross-document temporal reasoning,
and effective date management as required by the CEP specification (8-10 
document pairs where newer regulatory updates modify/revoke older SOPs).

Provides:
- Temporal conflict detection and resolution
- Effective date filtering and comparison
- Superseded policy identification
- Temporal query decomposition support
"""

from .temporal_conflict_resolver import TemporalConflictResolver

__all__ = ["TemporalConflictResolver"]
