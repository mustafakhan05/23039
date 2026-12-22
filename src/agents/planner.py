"""Planner & Query Decomposer Agent.

Classifies incoming user queries into four categories and decomposes complex
questions into atomic sub-queries for routing to appropriate tools.

Classifications:
- simple_factual: Single-hop, direct answer from one document/chunk
- multi_hop_comparative: Requires synthesizing across 2+ documents/tables
- temporal_policy_check: Requires comparing effective dates across documents
- out_of_scope: Off-corpus queries, unverifiable claims

Decomposition Logic:
- Identify intent entities (drug names, dosages, protocol names, dates)
- Break multi-hop queries into atomic sub-queries
- Route each sub-query to appropriate tool (semantic search, BM25, table lookup, date filter)
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum


class QueryClassification(Enum):
    """Enumeration of possible query classifications."""
    SIMPLE_FACTUAL = "simple_factual"
    MULTI_HOP_COMPARATIVE = "multi_hop_comparative"
    TEMPORAL_POLICY_CHECK = "temporal_policy_check"
    OUT_OF_SCOPE = "out_of_scope"


class PlannerDecomposerAgent:
    """Planner & Query Decomposer Agent.

    Responsibilities:
    1. Classify incoming user queries into 4 categories
    2. Decompose complex questions into atomic sub-queries
    3. Extract intent entities for tool routing
    4. Provide routing instructions for the Tool-Use & Retrieval Router

    The agent uses a combination of rule-based heuristics and LLM-assisted
    classification to ensure accurate query understanding without over-reliance
    on the LLM for simple queries.
    """

    # Authority hierarchy for temporal reasoning
    AUTHORITY_HIERARCHY = {
        "FDA": 4,
        "clinical_guideline": 3,
        "hospital_sop": 2,
        "internal_memo": 1,
        "unknown": 0,
    }

    # Date pattern regexes
    DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
    DOSAGE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*mg", re.IGNORECASE)
    DRUG_PATTERN = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", re.IGNORECASE)

    def __init__(self):
        """Initialize the planner decomposer agent."""
        self.classification_rules = self._build_classification_rules()
        self.entity_extractors = self._build_entity_extractors()

    def _build_classification_rules(self) -> Dict[str, any]:
        """Build rule-based query classification heuristics.

        Returns:
            Dict mapping classification patterns to categories
        """
        return {
            # Temporal policy check patterns
            "temporal": {
                "patterns": [
                    r"\b(since|after|before)\s+\d{4}",
                    r"\b(effective|updated|revised)\s+\d{4}",
                    r"\b(comparison|vs\.?|versus)\s+.*\b(20|21|22|23|24)\d{2}\b",
                ],
                "category": QueryClassification.TEMPORAL_POLICY_CHECK,
            },
            # Multi-hop comparative patterns
            "multi_hop": {
                "patterns": [
                    r"\b(compare|comparison|vs\.?|versus)\b",
                    r"\b(and|or)\s+(similar|different|also)\b",
                    r"\b(according to.*and|both.*and)\b",
                ],
                "category": QueryClassification.MULTI_HOP_COMPARATIVE,
            },
            # Out-of-scope patterns (negative heuristics)
            "out_of_scope": {
                "patterns": [
                    r"\b(quantum|relativity|string theory)\b",
                    r"\b(what is the meaning of life)\b",
                    r"\b(2025|2026|future prediction)\b",
                ],
                "category": QueryClassification.OUT_OF_SCOPE,
            },
        }

    def _build_entity_extractors(self) -> List[dict]:
        """Build entity extraction patterns for routing instructions.

        Returns:
            List of entity extractor configs with patterns and extraction logic
        """
        return [
            {
                "name": "drug_names",
                "pattern": self.DRUG_PATTERN,
                "extract": self._extract_drug_names,
            },
            {
                "name": "dosages",
                "pattern": self.DOSAGE_PATTERN,
                "extract": self._extract_dosages,
            },
            {
                "name": "effective_dates",
                "pattern": self.DATE_PATTERN,
                "extract": self._extract_effective_dates,
            },
            {
                "name": "authority_keywords",
                "pattern": re.compile(
                    r"\b(FDA|EMA|NIH|WHO|hospital|SOP|guideline|protocol)\b",
                    re.IGNORECASE,
                ),
                "extract": self._extract_authority_keywords,
            },
        ]

    def classify_query(self, query: str) -> Dict[str, Any]:
        """Classify a user query into one of four categories.

        Uses a combination of rule-based heuristics and LLM-assisted classification.
        Rule-based classification takes priority for performance and determinism.

        Args:
            query: User's query text

        Returns:
            Dict with classification results:
                - "classification": QueryClassification enum
                - "confidence": float in [0, 1] (rule-based confidence)
                - "entities": Dict of extracted entities
                - "sub_queries": List of atomic sub-queries (may be empty for simple queries)
                - "routing_hints": Dict of tool routing suggestions
        """
        if not query or not query.strip():
            return self._empty_classification("empty query")

        query_lower = query.strip().lower()

        # Step 1: Rule-based classification (priority)
        rule_based = self._classify_by_rules(query_lower)
        if rule_based["category"] != QueryClassification.OUT_OF_SCOPE or self._is_high_confidence(rule_based):
            return self._add_entities_and_hints(rule_based, query)

        # Step 2: Fallback to LLM-assisted classification for ambiguous cases
        # (In production, this would call an LLM; for now, use extended rules)
        llm_based = self._classify_by_extended_rules(query_lower)
        return self._add_entities_and_hints(llm_based, query)

    def _classify_by_rules(self, query: str) -> Dict[str, Any]:
        """Classify query using rule-based heuristics.

        Args:
            query: Lowercased query text

        Returns:
            Dict with 'category' and 'confidence' keys
        """
        score_counts = {cat: 0 for cat in QueryClassification}
        pattern_matches = {}

        for category_key, rule_data in self.classification_rules.items():
            patterns = rule_data["patterns"]
            category = rule_data["category"]
            for pattern in patterns:
                matches = len(re.findall(pattern, query))
                if matches > 0:
                    score_counts[category] += matches
                    pattern_matches[pattern] = matches

        # Also check for out-of-scope negative patterns
        oos_matches = 0
        for pattern in self.classification_rules["out_of_scope"]["patterns"]:
            oos_matches += len(re.findall(pattern, query))

        # If strong out-of-scope signals, classify as such
        if oos_matches >= 2:
            return {"category": QueryClassification.OUT_OF_SCOPE, "confidence": 0.9}

        # Find highest-scoring category
        best_category = max(score_counts, key=score_counts.get)
        best_score = score_counts[best_category]
        total_score = sum(score_counts.values())

        if best_score == 0:
            # No patterns matched - default to simple factual
            return {"category": QueryClassification.SIMPLE_FACTUAL, "confidence": 0.3}

        # Normalize confidence by total matches
        confidence = min(best_score / (total_score + 1e-10), 1.0)

        return {"category": best_category, "confidence": confidence}

    def _classify_by_extended_rules(self, query: str) -> Dict[str, Any]:
        """Extended rule-based classification for fallback cases.

        Args:
            query: Lowercased query text

        Returns:
            Dict with classification results
        """
        # Check for key entities that suggest specific query types
        has_drug = bool(self.DRUG_PATTERN.search(query))
        has_dosage = bool(self.DOSAGE_PATTERN.search(query))
        has_date = bool(self.DATE_PATTERN.search(query))
        has_compare = bool(re.search(r"\bcompare\b", query))

        # Decision tree
        if has_date and not has_compare:
            # Date-related without comparison -> temporal policy check
            return {"category": QueryClassification.TEMPORAL_POLICY_CHECK, "confidence": 0.7}

        if has_compare or (has_drug and has_dosage):
            # Comparison or dosage+drug -> multi-hop comparative
            return {"category": QueryClassification.MULTI_HOP_COMPARATIVE, "confidence": 0.6}

        if has_drug and not has_dosage:
            # Drug mention without dosage -> simple factual lookup
            return {"category": QueryClassification.SIMPLE_FACTUAL, "confidence": 0.5}

        # Default
        return {"category": QueryClassification.SIMPLE_FACTUAL, "confidence": 0.4}

    def _extract_entities(self, query: str) -> Dict[str, List[str]]:
        """Extract intent entities from the query.

        Args:
            query: User's query text

        Returns:
            Dict mapping entity type to list of extracted values
        """
        entities = {"drug_names": [], "dosages": [], "effective_dates": [], "authorities": []}

        # Extract drug names
        drug_matches = self.DRUG_PATTERN.findall(query)
        entities["drug_names"] = list(set([m.strip() for m in drug_matches]))

        # Extract dosages
        dosage_matches = self.DOSAGE_PATTERN.findall(query)
        entities["dosages"] = list(set([m.strip() for m in dosage_matches]))

        # Extract effective dates
        date_matches = self.DATE_PATTERN.findall(query)
        entities["effective_dates"] = list(set([m.strip() for m in date_matches]))

        # Extract authority keywords
        auth_matches = re.findall(
            r"\b(FDA|EMA|NIH|WHO|hospital|SOP|guideline|protocol)\b",
            query, re.IGNORECASE,
        )
        entities["authorities"] = [a.lower() for a in auth_matches]

        return entities

    def _extract_drug_names(self, matches) -> List[str]:
        """Extract drug names from regex matches."""
        return list(set([m.strip() for m in matches]))

    def _extract_dosages(self, matches) -> List[str]:
        """Extract dosage values from regex matches."""
        return list(set([m.strip() for m in matches]))

    def _extract_effective_dates(self, matches) -> List[str]:
        """Extract effective dates from regex matches."""
        return list(set([m.strip() for m in matches]))

    def _extract_authority_keywords(self, matches) -> List[str]:
        """Extract authority keywords from regex matches."""
        return [m.lower() for m in matches]

    def decompose_query(
        self,
        query: str,
        classification: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Decompose a complex query into atomic sub-queries.

        Breaks down complex questions into simpler, atomic sub-queries that can
        be individually routed to appropriate tools.

        Args:
            query: Original user query
            classification: Classification result from classify_query()

        Returns:
            Dict with decomposition results:
                - "sub_queries": List of atomic sub-query strings
                - "routing_plan": Dict mapping sub-query -> suggested tool
                - "decomposition_strategy": Description of decomposition approach
        """
        if not query or not query.strip():
            return {
                "sub_queries": [],
                "routing_plan": {},
                "decomposition_strategy": "empty query - no decomposition",
            }

        classification_type = classification.get("classification", QueryClassification.SIMPLE_FACTUAL)

        # Strategy based on query type
        if classification_type == QueryClassification.SIMPLE_FACTUAL:
            return self._decompose_simple_factual(query)

        elif classification_type == QueryClassification.MULTI_HOP_COMPARATIVE:
            return self._decompose_multi_hop(query)

        elif classification_type == QueryClassification.TEMPORAL_POLICY_CHECK:
            return self._decompose_temporal(query)

        elif classification_type == QueryClassification.OUT_OF_SCOPE:
            return {
                "sub_queries": [query],
                "routing_plan": {"fallback": "abstain"},
                "decomposition_strategy": "out of scope - no tool routing",
            }

        else:
            # Unknown type - treat as simple factual
            return self._decompose_simple_factual(query)

    def _decompose_simple_factual(self, query: str) -> Dict[str, Any]:
        """Decompose a simple factual query.

        Typically returns the query itself as a single sub-query since it's
        already atomic.

        Args:
            query: Simple factual query

        Returns:
            Dict with single sub-query
        """
        # Simple factual queries are already atomic - no decomposition needed
        # but we may want to extract entities for routing
        entities = self._extract_entities(query)

        sub_queries = [query]  # The query itself is the sub-query

        # Build routing plan based on extracted entities
        routing_plan = {}
        if entities["drug_names"]:
            routing_plan["drug"] = entities["drug_names"][0]
        if entities["dosages"]:
            routing_plan["dosage"] = entities["dosages"][0]

        strategy = "single-atomic query - no structural decomposition needed"

        return {
            "sub_queries": sub_queries,
            "routing_plan": routing_plan,
            "decomposition_strategy": strategy,
        }

    def _decompose_multi_hop(self, query: str) -> Dict[str, Any]:
        """Decompose a multi-hop comparative query.

        Breaks down comparative questions into atomic sub-queries, one per
        document/source being compared.

        Args:
            query: Multi-hop comparative query

        Returns:
            Dict with multiple sub-queries
        """
        entities = self._extract_entities(query)
        sub_queries = []

        # Strategy: One sub-query per drug/entity mentioned, plus a comparison sub-query
        if entities["drug_names"]:
            for drug in entities["drug_names"]:
                # Create sub-query focused on this drug
                sub_query = f"What is the dosage of {drug}?"
                sub_queries.append(sub_query)

        # Add a comparison sub-query if multiple drugs mentioned
        if len(entities["drug_names"]) >= 2:
            drug_list = " and ".join(entities["drug_names"][:3])  # Limit to 3
            comparison_sub = f"How does the dosage of {drug_list} compare?"
            sub_queries.append(comparison_sub)

        # If no drug names found but query is comparative, create generic sub-queries
        if not sub_queries:
            # Try to extract other entities
            if entities["authorities"]:
                for auth in entities["authorities"][:2]:
                    sub_queries.append(f"What are the current guidelines regarding {auth}?")
            else:
                sub_queries.append(query)  # Fallback: use original query

        # Build routing plan
        routing_plan = {}
        for i, sq in enumerate(sub_queries):
            routing_plan[f"sub_query_{i}"] = {
                "type": "hybrid_search",
                "entities": entities,
            }

        strategy = f"decomposed into {len(sub_queries)} atomic sub-queries for comparative analysis"

        return {
            "sub_queries": sub_queries,
            "routing_plan": routing_plan,
            "decomposition_strategy": strategy,
        }

    def _decompose_temporal(self, query: str) -> Dict[str, Any]:
        """Decompose a temporal policy check query.

        Breaks down temporal queries into: (1) current policy query, (2) historical policy query,
        (3) comparison sub-query.

        Args:
            query: Temporal policy check query

        Returns:
            Dict with temporal sub-queries
        """
        entities = self._extract_entities(query)
        sub_queries = []

        # Extract dates from query
        dates = entities["effective_dates"]
        drugs = entities["drug_names"]

        if dates and drugs:
            # Have both dates and drugs - create specific temporal queries
            for drug in drugs[:2]:  # Limit to 2 drugs
                if len(dates) >= 2:
                    # Compare two dates
                    sub_query = f"What was the {drug} dosage policy effective on {dates[0]} vs {dates[1]}?"
                else:
                    # Single date - check current policy
                    sub_query = f"What is the current {drug} dosage policy effective as of {dates[0]}?"
                sub_queries.append(sub_query)
        elif dates:
            # Dates without specific drugs - general temporal queries
            for date in dates[:2]:
                sub_query = f"What are the policy requirements effective on {date}?"
                sub_queries.append(sub_query)
        elif drugs:
            # Drugs without dates - check current policy
            for drug in drugs[:2]:
                sub_query = f"What is the current {drug} dosage policy?"
                sub_queries.append(sub_query)
        else:
            # No entities extracted - use original query
            sub_queries.append(query)

        # Build routing plan
        routing_plan = {}
        for i, sq in enumerate(sub_queries):
            routing_plan[f"sub_query_{i}"] = {
                "type": "hybrid_search_with_date_filter",
                "temporal_focus": sq,
                "entities": entities,
            }

        strategy = f"decomposed into {len(sub_queries)} temporal sub-queries for policy comparison"

        return {
            "sub_queries": sub_queries,
            "routing_plan": routing_plan,
            "decomposition_strategy": strategy,
        }

    def _empty_classification(self, reason: str) -> Dict[str, Any]:
        """Return empty classification for edge cases.

        Args:
            reason: Description of why classification is empty

        Returns:
            Dict with default classification
        """
        return {
            "classification": QueryClassification.SIMPLE_FACTUAL,
            "confidence": 0.1,
            "entities": {"drug_names": [], "dosages": [], "effective_dates": [], "authorities": []},
            "sub_queries": [],
            "routing_hints": {"fallback": "query_too_simple"},
        }

    def _add_entities_and_hints(
        self, classification: Dict[str, Any], original_query: str
    ) -> Dict[str, Any]:
        """Add extracted entities and routing hints to classification.

        Args:
            classification: Base classification dict
            original_query: Original user query text

        Returns:
            Enhanced classification with entities and routing hints
        """
        entities = self._extract_entities(original_query)

        routing_hints = {
            "primary_tool": self._suggest_primary_tool(classification["category"], entities),
            "date_filter_needed": bool(entities["effective_dates"]),
            "entity_based_routing": bool(entities["drug_names"] or entities["dosages"]),
        }

        # Merge with existing classification
        result = dict(classification)
        result["entities"] = entities
        result["routing_hints"] = routing_hints

        return result

    def _suggest_primary_tool(
        self,
        classification: QueryClassification,
        entities: Dict[str, List[str]],
    ) -> str:
        """Suggest the primary tool for query routing.

        Args:
            classification: Query classification
            entities: Extracted entities from query

        Returns:
            String suggesting the primary tool name
        """
        if classification == QueryClassification.OUT_OF_SCOPE:
            return "abstain"

        if classification == QueryClassification.TEMPORAL_POLICY_CHECK:
            return "hybrid_search_with_date_filter"

        if classification == QueryClassification.MULTI_HOP_COMPARATIVE:
            if entities["drug_names"]:
                return "multi_hop_hybrid_search"
            return "hybrid_search"

        # Simple factual
        if entities["drug_names"]:
            return "bm25_drug_lookup"
        if entities["dosages"]:
            return "dosage_table_lookup"

        return "hybrid_search"

    def _is_high_confidence(self, rule_based: Dict[str, Any]) -> bool:
        """Check if rule-based classification has high confidence.

        Args:
            rule_based: Rule-based classification result

        Returns:
            True if confidence is >= 0.75
        """
        return rule_based.get("confidence", 0) >= 0.75
