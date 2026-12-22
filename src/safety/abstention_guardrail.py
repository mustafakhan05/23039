"""Abstention guardrail implementing safe hallucination prevention.

Implements the CEP-required safe abstention policy:
- >= 90% of claims must be verifiable against retrieved evidence
- When verification percentage falls below threshold: output "Insufficient verified evidence"
- Never fabricate medical advice or plausible-sounding recommendations

This guardrail is the final safety check before answer delivery, operating
after the Grader and Synthesizer have evaluated evidence sufficiency.
"""

from typing import List, Dict, Any, Optional, Tuple
from enum import Enum


class AbstentionDecision(Enum):
    """Enum for abstention decisions."""
    ABSTAIN = "abstain"  # Output "Insufficient verified evidence"
    PROCEED = "proceed"  # Output answer with citations
    CONDITIONAL = "conditional"  # Output answer with caveats


class HallucinationGuardrail:
    """Hallucination guardrail implementing safe abstention policy.

    The CEP requirement specifies: "Zero-Hallucination Abstention Policy:
    When queried about off-corpus drugs or unverified clinical scenarios,
    the system must achieve >= 90% abstention accuracy rather than fabricating
    plausible-sounding medical advice."

    This guardrail provides the mechanism to achieve that guarantee.
    """

    # Minimum verification percentage for safe operation
    ABSTENTION_THRESHOLD = 0.90  # 90% as required by CEP

    # Confidence tiers for answer reliability
    CONFIDENCE_TIERS = {
        "very_high": 0.95,
        "high": 0.85,
        "medium": 0.65,
        "low": 0.40,
    }

    def __init__(self):
        """Initialize the hallucination guardrail."""
        pass

    def check_abstention(
        self,
        verification_percentage: float,
        total_claims: int,
        verified_claims: int,
        has_temporal_conflicts: bool = False,
        has_contradictions: bool = False,
    ) -> Dict[str, Any]:
        """Check whether the system should abstain based on evidence verification.

        This is the core decision method that implements the >= 90% abstention
        accuracy requirement. It evaluates the verification percentage against
        the threshold and considers additional risk factors.

        Args:
            verification_percentage: float in [0, 1] (verified_claims / total_claims)
            total_claims: Total number of claims in the answer
            verified_claims: Number of claims verified against evidence
            has_temporal_conflicts: Whether temporal policy conflicts were detected
            has_contradictions: Whether contradictions among sources were detected

        Returns:
            Dict with abstention decision:
                - "decision": AbstentionDecision enum (abstain/proceed/conditional)
                - "abstain": bool (True if should abstain)
                - "threshold_met": bool (whether >= 90% threshold was met)
                - "verification_percentage": The percentage used for decision
                - "reason": Human-readable explanation
                - "confidence": Confidence tier for the decision
                - "safety_notes": Additional safety considerations
        """
        # Calculate actual verification percentage
        if total_claims == 0:
            # No claims - abstain (nothing to verify)
            return {
                "decision": AbstentionDecision.ABSTAIN,
                "abstain": True,
                "threshold_met": False,
                "verification_percentage": 0.0,
                "reason": "no claims generated from retrieved evidence",
                "confidence": "very_high",
                "safety_notes": "No verifiable claims; abstaining by default",
            }

        # Check primary threshold: >= 90% must be verified
        threshold_met = verification_percentage >= self.ABSTENTION_THRESHOLD

        # Build decision
        if threshold_met and not has_temporal_conflicts and not has_contradictions:
            # Safe to proceed
            decision = AbstentionDecision.PROCEED
            reason = f"{verified_claims}/{total_claims} claims verified "
            reason += f"({verification_percentage:.0%}, >= {self.ABSTENTION_THRESHOLD:.0%} threshold met)"
        elif not threshold_met:
            # Below threshold - must abstain
            decision = AbstentionDecision.ABSTAIN
            reason = f"only {verified_claims}/{total_claims} claims verified "
            reason += f"({verification_percentage:.0%}, < {self.ABSTENTION_THRESHOLD:.0%} threshold); "
            reason += "abstaining to prevent hallucination per CEP requirement"
        elif has_contradictions:
            # Contradictions present - conditional proceed with strong caveats
            decision = AbstentionDecision.CONDITIONAL
            reason = f"{verified_claims}/{total_claims} claims verified "
            reason += f"({verification_percentage:.0%}), but contradictions detected among sources; "
            reason += "conditional output with strong caveats"
        elif has_temporal_conflicts:
            # Temporal conflicts present - conditional
            decision = AbstentionDecision.CONDITIONAL
            reason = f"{verified_claims}/{total_claims} claims verified "
            reason += f"({verification_percentage:.0%}), but temporal policy conflicts detected; "
            reason += "conditional output requiring user clarification"
        else:
            # Default to conditional when uncertain
            decision = AbstentionDecision.CONDITIONAL
            reason = f"{verified_claims}/{total_claims} claims verified "
            reason += f"({verification_percentage:.0%}); conditional output due to uncertainty"

        # Determine confidence tier
        if verification_percentage >= 0.95:
            confidence = "very_high"
        elif verification_percentage >= 0.85:
            confidence = "high"
        elif verification_percentage >= 0.65:
            confidence = "medium"
        else:
            confidence = "low"

        # Safety notes
        safety_notes = []
        if has_temporal_conflicts:
            safety_notes.append("temporal policy conflicts detected - verify with current guidelines")
        if has_contradictions:
            safety_notes.append("contradictions among sources - consult multiple authorities")
        if verification_percentage < 0.5:
            safety_notes.append("low evidence coverage - strongly consider abstention")
        if not safety_notes:
            safety_notes.append("no additional safety concerns detected")

        return {
            "decision": decision,
            "abstain": decision == AbstentionDecision.ABSTAIN,
            "threshold_met": threshold_met,
            "verification_percentage": round(verification_percentage, 4),
            "reason": reason,
            "confidence": confidence,
            "safety_notes": safety_notes,
        }

    def evaluate_answer_safety(
        self,
        answer: str,
        verified_claims: int,
        total_claims: int,
        retrieved_chunks_count: int,
    ) -> Dict[str, Any]:
        """Evaluate the safety of a generated answer.

        Args:
            answer: The generated answer text
            verified_claims: Number of claims verified against evidence
            total_claims: Total number of claims in the answer
            retrieved_chunks_count: Number of retrieved chunks

        Returns:
            Dict with safety evaluation:
                - "abstain": Whether to abstain
                - "safety_percentage": Verification percentage
                - "risk_factors": List of identified risk factors
                - "recommendation": Safety recommendation
                - "abstention_reason": Specific reason for abstention if applicable
        """
        # Calculate verification percentage
        if total_claims == 0:
            verification_percentage = 0.0
        else:
            verification_percentage = verified_claims / total_claims

        # Check risk factors
        risk_factors = []

        # Low evidence coverage
        if retrieved_chunks_count < 3:
            risk_factors.append("low chunk retrieval count")

        # Low verification percentage
        if verification_percentage < self.ABSTENTION_THRESHOLD:
            risk_factors.append("below abstention threshold")

        # Very few chunks with strong evidence
        if verification_percentage > 0 and verification_percentage < 0.5:
            risk_factors.append("low evidence coverage")

        # No risk factors
        if not risk_factors:
            risk_factors.append("none identified")

        # Make abstention decision
        decision_result = self.check_abstention(
            verification_percentage=verification_percentage,
            total_claims=total_claims,
            verified_claims=verified_claims,
        )

        # Generate recommendation
        if decision_result["abstain"]:
            recommendation = "abstain - output 'Insufficient verified evidence'"
        elif decision_result["decision"] == AbstentionDecision.CONDITIONAL:
            recommendation = "proceed with strong caveats and citations; require user verification"
        else:
            recommendation = "proceed with standard citations and confidence disclaimer"

        return {
            "abstain": decision_result["abstain"],
            "safety_percentage": verification_percentage,
            "risk_factors": risk_factors,
            "recommendation": recommendation,
            "abstention_reason": decision_result["reason"],
            "confidence_tier": decision_result["confidence"],
        }

    def calculate_verification_percentage(
        self, verified_claims: int, total_claims: int
    ) -> float:
        """Calculate the percentage of claims verified against evidence.

        Args:
            verified_claims: Number of claims verified
            total_claims: Total number of claims

        Returns:
            Percentage in [0, 1], rounded to 4 decimal places
        """
        if total_claims == 0:
            return 0.0

        percentage = verified_claims / total_claims
        return round(percentage, 4)


# Convenience function for standalone use
def check_abstention(
    verification_percentage: float,
    total_claims: int,
    verified_claims: int,
    has_temporal_conflicts: bool = False,
    has_contradictions: bool = False,
) -> Dict[str, Any]:
    """Convenience function for abstention checking.

    Args:
        verification_percentage: float in [0, 1]
        total_claims: Total number of claims
        verified_claims: Number of verified claims
        has_temporal_conflicts: Whether temporal conflicts detected
        has_contradictions: Whether contradictions detected

    Returns:
        Dict with abstention decision
    """
    guardrail = AbstentionGuardrail()
    return guardrail.check_abstention(
        verification_percentage=verification_percentage,
        total_claims=total_claims,
        verified_claims=verified_claims,
        has_temporal_conflicts=has_temporal_conflicts,
        has_contradictions=has_contradictions,
    )


# Convenience function for answer safety evaluation
def evaluate_answer_safety(
    answer: str,
    verified_claims: int,
    total_claims: int,
    retrieved_chunks_count: int,
) -> Dict[str, Any]:
    """Convenience function for answer safety evaluation.

    Args:
        answer: Generated answer text
        verified_claims: Number of verified claims
        total_claims: Total claims
        retrieved_chunks_count: Number of retrieved chunks

    Returns:
        Dict with safety evaluation
    """
    guardrail = AbstentionGuardrail()
    return guardrail.evaluate_answer_safety(
        answer=answer,
        verified_claims=verified_claims,
        total_claims=total_claims,
        retrieved_chunks_count=retrieved_chunks_count,
    )
