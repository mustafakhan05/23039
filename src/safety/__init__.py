"""Safety module for hallucination guardrails and safe abstention.

Implements the CEP-required zero-hallucination abstention policy:
- >= 90% of claims must be verifiable against retrieved evidence
- When threshold not met: output "Insufficient verified evidence"
- Never fabricate medical advice or plausible-sounding recommendations

Provides:
- Claim verification and verification percentage calculation
- Safe abstention decision logic
- Hallucination detection
- Confidence scoring for answer reliability
"""

from .abstention_guardrail import HallucinationGuardrail

__all__ = ["HallucinationGuardrail"]
