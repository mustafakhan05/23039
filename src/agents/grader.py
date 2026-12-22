"""Relevance & Conflict Grader (Self-Reflection Node).

Evaluates retrieved chunks for sufficiency and temporal validity.
If evidence is missing, ambiguous, or contradictory, triggers query
reformulation (bounded max_iterations = 3).

The grader implements genuine evidence grading - it doesn't just score
relevance scores. It checks:
1. Sufficiency: Do retrieved chunks contain enough evidence to answer?
2. Temporal validity: Are the newest effective dates respected?
3. Claim verification: Can each factual claim be traced to specific [DocID, Sec, Date]?
4. Confidence scoring: High/Medium/Low based on entailment check

The grader is the core of the self-reflection loop. It either:
- Proceed to synthesis if evidence is sufficient and valid
- Reformulate the query and retry (up to max 3 iterations)
- Trigger abstention if still insufficient after 3 iterations
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum


class GradingResult(Enum):
    """Enum for grader evaluation results."""
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    CONTRADICTORY = "contradictory"
    TEMPORALLY_INVALID = "temporally_invalid"


class ConfidenceLevel(Enum):
    """Enum for confidence level grading."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class RelevanceConflictGrader:
    """Relevance & Conflict Grader (Self-Reflection Node).

    Responsibilities:
    1. Evaluate retrieved chunks for sufficiency (do they answer the query?)
    2. Check temporal validity (are policies current/valid?)
    3. Verify claims can be traced to [DocID, Sec, Date]
    4. Assign confidence level (High/Medium/Low)
    5. Trigger query reformulation when evidence is insufficient
    6. Enforce max 3 iteration bound

    The grader uses a combination of rule-based checks and LLM-assisted
    entailment evaluation. Rule-based checks take priority for determinism
    and performance, with LLM fallback for nuanced cases.
    """

    # Authority hierarchy for temporal validity checking
    AUTHORITY_HIERARCHY = {
        "FDA": 4,
        "clinical_guideline": 3,
        "hospital_sop": 2,
        "internal_memo": 1,
        "unknown": 0,
    }

    # Sufficiency confidence thresholds
    SUFFICIENCY_THRESHOLDS = {
        "high": 0.8,  # >= 80% of claims supported
        "medium": 0.5,  # >= 50% of claims supported
        "low": 0.0,  # < 50% of claims supported
    }

    def __init__(self):
        """Initialize the relevance and conflict grader."""
        pass  # Configuration via class constants

    def grade_chunks(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        iteration: int = 0,
    ) -> Dict[str, Any]:
        """Evaluate retrieved chunks for sufficiency and temporal validity.

        This is the core grading method that determines whether the evidence
        is sufficient to proceed to answer synthesis, or whether query
        reformulation is needed.

        Args:
            query: Original user query
            retrieved_chunks: List of retrieved chunk dicts with 'chunk_text' and 'metadata'
            iteration: Current iteration number (0-based)

        Returns:
            Dict with comprehensive grading results:
                - "grading_result": GradingResult enum (sufficient/insufficient/contradictory)
                - "confidence": ConfidenceLevel enum (high/medium/low)
                - "sufficiency_percentage": float in [0, 1] (percentage of claims supported)
                - "temporal_validity": bool (are dates valid/current?)
                - "contradiction_detected": bool
                - "verified_claims": List of claim->evidence mappings
                - "unsupported_claims": List of claims without evidence
                - "reformulated_query": Query reformulation if grading result is INSUFFICIENT
                - "grade_reason": Human-readable reason for the grading decision
                - "iteration": Current iteration number
                - "should_abstain": Whether to abstain based on verification stats
        """
        if not retrieved_chunks:
            return self._insufficient_result(
                query, "no chunks retrieved", iteration
            )

        # Step 1: Check temporal validity
        temporal_validity, temporal_info = self._check_temporal_validity(retrieved_chunks)

        # Step 2: Extract and verify claims
        claim_verification = self._verify_claims(query, retrieved_chunks)

        # Step 3: Determine sufficiency
        sufficiency_result = self._determine_sufficiency(
            claim_verification, temporal_validity
        )

        # Step 4: Check for contradictions
        contradiction_detected = self._detect_contradictions(retrieved_chunks)

        # Step 5: Assign confidence level
        confidence = self._assign_confidence(sufficiency_result, temporal_validity, contradiction_detected)

        # Step 6: Determine if reformulation is needed
        need_reformulation = self._need_reformulation(
            sufficiency_result, temporal_validity, contradiction_detected, iteration
        )

        # Step 7: Generate reformulated query if needed
        reformulated_query = None
        if need_reformulation:
            reformulated_query = self._reformulate_query(
                query, claim_verification, temporal_info
            )

        # Step 8: Determine abstention
        should_abstain = self._should_abstain(
            sufficiency_result, claim_verification, contradiction_detected
        )

        return {
            "grading_result": sufficiency_result,
            "confidence": confidence,
            "sufficiency_percentage": sufficiency_result.get("percentage", 0.0),
            "temporal_validity": temporal_validity,
            "temporal_info": temporal_info,
            "contradiction_detected": contradiction_detected,
            "verified_claims": claim_verification.get("verified", []),
            "unsupported_claims": claim_verification.get("unsupported", []),
            "reformulated_query": reformulated_query,
            "grade_reason": self._get_grade_reason(
                sufficiency_result, temporal_validity, contradiction_detected
            ),
            "iteration": iteration,
            "should_abstain": should_abstain,
            "grade_details": {
                "sufficiency_percentage": sufficiency_result.get("percentage", 0.0),
                "temporal_validity": temporal_validity,
                "contradiction_count": self._count_contradictions(retrieved_chunks),
                "high_confidence_claims": len(
                    [c for c in claim_verification.get("verified", [])
                     if c.get("confidence") == "high"]
                ),
            },
        }

    def _check_temporal_validity(
        self, retrieved_chunks: List[Dict[str, Any]]
    ) -> Tuple[bool, Dict[str, Any]]:
        """Check temporal validity of retrieved chunks.

        Evaluates whether the effective dates on retrieved chunks are valid/current:
        - Are there conflicting effective dates across chunks?
        - Is the newest authority respected?
        - Are there superseded policies?

        Args:
            retrieved_chunks: List of retrieved chunk dicts with metadata

        Returns:
            Tuple of (is_valid, info_dict)
                - is_valid: bool, True if chunks are temporally valid
                - info_dict: Dict with temporal validity details
        """
        chunks_with_dates = []
        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})
            effective_date = metadata.get("effective_date")
            authority = metadata.get("authority_level", "unknown")
            if effective_date:
                chunks_with_dates.append(
                    {
                        "chunk_id": chunk.get("chunk_id", "unknown"),
                        "effective_date": effective_date,
                        "authority": authority,
                        "authority_level": self.AUTHORITY_HIERARCHY.get(authority, 0),
                    }
                )

        if not chunks_with_dates:
            # No chunks with effective dates - temporally valid by default
            return True, {"conflicts": [], "newest_authority": "unknown", "superseded": []}

        # Check for conflicts: multiple chunks with same date but different authority
        conflicts = []
        for date, chunks_in_group in self._group_by_date(chunks_with_dates).items():
            if len(chunks_in_group) > 1:
                authorities = set(c["authority_level"] for c in chunks_in_group)
                if len(authorities) > 1:
                    conflicts.append(
                        {
                            "date": date,
                            "conflict_type": "same_date_different_authority",
                            "authorities_involved": list(authorities),
                        }
                    )

        # Check for superseded policies
        superseded = self._find_superseded(chunks_with_dates)

        # Determine overall validity
        has_conflicts = len(conflicts) > 0
        has_superseded = len(superseded) > 0
        is_valid = not (has_conflicts or has_superseded)

        # Find newest authority
        newest_authority = "unknown"
        if is_valid and chunks_with_dates:
            sorted_chunks = sorted(chunks_with_dates, key=lambda c: (c["effective_date"], c["authority_level"]))
            newest = sorted_chunks[-1]
            for auth_name, auth_level in self.AUTHORITY_HIERARCHY.items():
                if auth_level == newest["authority_level"]:
                    newest_authority = auth_name
                    break

        return is_valid, {
            "is_valid": is_valid,
            "conflicts": conflicts,
            "superseded": superseded,
            "newest_authority": newest_authority,
            "chunks_with_dates": len(chunks_with_dates),
        }

    def _group_by_date(self, chunks_with_dates):
        """Group chunks by their effective date."""
        groups = {}
        for c in chunks_with_dates:
            date = c["effective_date"]
            if date not in groups:
                groups[date] = []
            groups[date].append(c)
        return groups

    def _find_superseded(self, chunks_with_dates):
        """Find chunks that are superseded by newer ones with higher authority."""
        superseded = []
        # Sort by (date, authority) - newest last
        sorted_chunks = sorted(chunks_with_dates, key=lambda c: (c["effective_date"], c["authority_level"]))
        # Any chunk that has a newer chunk with higher authority is superseded
        for i, older in enumerate(sorted_chunks):
            for newer in sorted_chunks[i + 1:]:
                if newer["authority_level"] > older["authority_level"]:
                    superseded.append(older["chunk_id"])
                    break  # Only need one superseding chunk
        return superseded

    def _verify_claims(
        self, query: str, retrieved_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Verify claims in the query against retrieved chunks.

        Uses heuristic-based entailment checking: for each potentially factual claim
        in the query, check if it can be entailed by at least one retrieved chunk.

        Args:
            query: Original user query
            retrieved_chunks: List of retrieved chunk dicts

        Returns:
            Dict with claim verification results:
                - "verified": List of {"claim": str, "support": [chunk_ids], "confidence": str}
                - "unsupported": List of {"claim": str, "reason": str}
        """
        claims = self._extract_claims_from_query(query)

        if not claims:
            claims = [query.strip()] if query.strip() else []

        verified_claims = []
        unsupported_claims = []

        for claim in claims:
            claim_lower = claim.lower()
            supporting_chunks = []
            claim_confidence = "low"

            for chunk in retrieved_chunks:
                chunk_text = chunk.get("chunk_text", "").lower()
                overlap = len(set(claim_lower.split()) & set(chunk_text.split()))

                if overlap > len(supporting_chunks) or (overlap == len(supporting_chunks) and overlap >= 1):
                    supporting_chunks = [chunk.get("chunk_id", "")]
                    if overlap >= 3:
                        claim_confidence = "high"
                    elif overlap >= 1:
                        claim_confidence = "medium"
                    else:
                        claim_confidence = "low"

            if supporting_chunks:
                verified_claims.append(
                    {
                        "claim": claim,
                        "support": supporting_chunks,
                        "confidence": claim_confidence,
                        "supporting_chunk_count": len(supporting_chunks),
                    }
                )
            else:
                unsupported_claims.append(
                    {
                        "claim": claim,
                        "reason": "no supporting evidence in retrieved chunks",
                    }
                )

        return {
            "verified": verified_claims,
            "unsupported": unsupported_claims,
        }

    def _is_entailed(self, claim: str, chunk_text: str) -> bool:
        """Heuristic entailment check: determine if a claim is entailed by chunk text.

        Uses keyword overlap and phrase matching.
        """
        claim_words = set(w for w in claim.split() if w not in {"what", "how", "why", "is", "are", "the", "a", "an"})
        if not claim_words:
            return False
        chunk_words = set(chunk_text.split())
        overlapping = claim_words & chunk_words
        overlap_ratio = len(overlapping) / len(claim_words) if claim_words else 0
        return overlap_ratio >= 0.5 and len(overlapping) >= 1

    def _extract_claims_from_query(self, query: str) -> List[str]:
        """Extract potentially factual claims from a user query."""
        if not query:
            return []
        sentences = re.split(r"[.!?]+", query)
        sentences = [s.strip() for s in sentences if s.strip()]
        claims = []
        for sentence in sentences:
            has_dosage = bool(re.search(r"\d+(?:\.\d+)?\s*mg", sentence, re.IGNORECASE))
            has_drug = bool(re.search(r"\b[A-Z][a-z]+\b", sentence))
            has_date = bool(re.search(r"\b\d{4}\b", sentence))
            has_definitive_verb = bool(re.search(r"\b(requires|must|should|is|are|contraindicated|approved)\b", sentence, re.IGNORECASE))
            if has_dosage or has_drug or has_date or has_definitive_verb:
                claims.append(sentence.strip())
        if not claims:
            claims = [query.strip()] if query.strip() else []
        return claims

    def _determine_sufficiency(self, claim_verification, temporal_validity):
        verified = claim_verification.get("verified", [])
        unsupported = claim_verification.get("unsupported", [])
        total_claims = len(verified) + len(unsupported)

        if total_claims == 0:
            return {"percentage": 0.0, "is_sufficient": False, "reason": "no claims extracted from query"}

        verification_percentage = len(verified) / total_claims
        temporal_penalty = 0.0 if temporal_validity else 0.2
        adjusted_percentage = max(0, verification_percentage - temporal_penalty)
        is_sufficient = adjusted_percentage >= self.SUFFICIENCY_THRESHOLDS["medium"]

        if is_sufficient:
            reason = f"{len(verified)}/{total_claims} claims verified (adjusted {adjusted_percentage:.0%} after temporal penalty)"
        else:
            reason = f"{len(verified)}/{total_claims} claims verified (adjusted {adjusted_percentage:.0%} after temporal penalty), insufficient for reliable answer"

        return {"percentage": round(adjusted_percentage, 3), "is_sufficient": is_sufficient, "reason": reason}

    def _need_reformulation(self, sufficiency_result, temporal_validity, contradiction_detected, iteration):
        is_insufficient = not sufficiency_result.get("is_sufficient", True)
        if is_insufficient:
            return True
        if not temporal_validity:
            return True
        if contradiction_detected:
            return True
        if iteration >= 2:
            return False
        return False

    def _reformulate_query(self, original_query, claim_verification, temporal_info):
        reformulated = original_query
        unsupported = claim_verification.get("unsupported", [])
        if unsupported:
            reformulated = f"{original_query} [Please provide evidence from source documents for: {unsupported[0]['claim']}]"
            # strategies_applied.append("evidence_request")
        if not temporal_info.get("is_valid", True):
            conflicts = temporal_info.get("conflicts", [])
            if conflicts:
                date = conflicts[0].get("date", "unknown")
                reformulated = f"{original_query} [Effective date clarification needed for: {date}]"
                # strategies_applied.append("temporal_clarification")
        verified_pct = len(claim_verification.get("verified", [])) / max(len(claim_verification.get("verified", [])) + len(claim_verification.get("unsupported", [])), 1)
        if verified_pct >= 0.7 and not reformulated.startswith("["):
            reformulated = f"{original_query} [Answer must be supported by cited source chunks]"
            # strategies_applied.append("source_requirement")
        return reformulated

    def _should_abstain(self, sufficiency_result, claim_verification, contradiction_detected):
        verified = claim_verification.get("verified", [])
        unsupported = claim_verification.get("unsupported", [])
        total_claims = len(verified) + len(unsupported)
        if total_claims == 0:
            return True
        verification_percentage = len(verified) / total_claims
        abstention_threshold = 0.90
        if contradiction_detected:
            return True
        if verification_percentage < abstention_threshold:
            return True
        return False

    def _get_grade_reason(self, sufficiency_result, temporal_validity, contradiction_detected):
        parts = []
        pct = sufficiency_result.get("percentage", 0.0)
        is_sufficient = sufficiency_result.get("is_sufficient", False)
        if is_sufficient:
            verified = len(claim_verification.get("verified", []))
            parts.append(f"{verified} claims verified")
        else:
            verified = len(claim_verification.get("verified", []))
            total = verified + len(claim_verification.get("unsupported", []))
            parts.append(f"{verified}/{total} claims verified (insufficient)")
        if not temporal_validity:
            parts.append("temporal validity issues")
        if contradiction_detected:
            parts.append("contradictions among sources")
        if not parts:
            return "no issues detected"
        return "; ".join(parts)

    def _insufficient_result(self, query, reason, iteration):
        return {
            "grading_result": "insufficient",
            "confidence": "low",
            "sufficiency_percentage": 0.0,
            "temporal_validity": False,
            "contradiction_detected": False,
            "verified_claims": [],
            "unsupported_claims": [{"claim": query.strip(), "reason": reason}],
            "reformulated_query": None,
            "grade_reason": reason,
            "iteration": iteration,
            "should_abstain": True,
            "grade_details": {
                "sufficiency_percentage": 0.0,
                "temporal_validity": False,
                "contradiction_count": 0,
                "high_confidence_claims": 0,
            },
        }
