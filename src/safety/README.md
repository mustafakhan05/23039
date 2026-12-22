# Safety Module

This module implements the abstention guardrail and hallucination prevention mechanisms that enforce safe claim verification thresholds.

## Abstention Guardrail

The safe abstention policy requires >= 90% of generated claims to be verifiable against retrieved evidence. When the threshold is not met, the system outputs "Insufficient verified evidence" instead of a potentially hallucinated answer.

### Verification Threshold

| Condition | Output |
|-----------|--------|
| >= 90% of claims verifiable | Grounded answer with citations |
| < 90% of claims verifiable | "Insufficient verified evidence" |

### Claim Verification Process

1. **Post-generation entailment check**: Each generated claim is verified against retrieved chunks
2. **Evidence coverage percentage**: `sufficiency_percentage` = (verified_claims / total_claims) * 100
3. **Abstention decision**: If `sufficiency_percentage < 90%`, output "Insufficient verified evidence"

### Key File

- `abstention_guardrail.py`: Implements the >= 90% verification threshold; post-generation entailment checking; safe abstention output

### Hallucination Prevention

- **Citation Verifier**: Every answer claim must have at least one supporting citation [DocID, Sec, Date, Page]
- **Entailment Check**: LLM-generated claims are cross-checked against source material
- **Bounded Iteration**: Max 3 reflection iterations; if still insufficient, abstain

## Dependencies

- No external paid APIs - all verification done locally
- Cross-encoder reranker for relevance scoring (optional fallback)
- Sentence-transformers for entailment checking (or Ollama)