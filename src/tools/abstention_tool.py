#!/usr/bin/env python
"""Abstention tool that returns safe 'Insufficient verified evidence' output."""

from src.safety.abstention_guardrail import check_abstention


def abstain(claims, evidence_chunks, threshold=0.9):
    """Determine if safe abstention is required based on claim verification.
    
    Args:
        claims: List of generated claims (strings)
        evidence_chunks: Retrieved chunks supporting the claims
        threshold: Minimum sufficiency percentage (default 0.9 = 90%)
        
    Returns:
        Dict with 'abstain' boolean and 'reason' string
    """
    from collections import Counter
    
    # Count verifiable claims
    total = len(claims)
    if total == 0:
        return {"abstain": True, "reason": "No claims generated"}
    
    # Simple verification: check if each claim has supporting evidence
    verified = 0
    for claim in claims:
        if any(claim.lower() in chunk.get("content", "").lower() for chunk in evidence_chunks):
            verified += 1
    
    sufficiency = verified / total if total > 0 else 0
    
    if sufficiency < threshold:
        return {"abstain": True, "reason": f"Insufficient verified evidence: {sufficiency:.0%} < {threshold:.0%}"}
    else:
        return {"abstain": False, "reason": f"Sufficient evidence: {sufficiency:.0%} >= {threshold:.0%}"}