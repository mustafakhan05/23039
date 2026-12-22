"""Test that all modules can be imported without errors."""

import sys
import os

# Add project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_import(module_name, import_path):
    """Test that a module can be imported."""
    try:
        exec(f"from {import_path} import *")
        print(f"  ✅ {module_name}")
        return True
    except Exception as e:
        print(f"  ❌ {module_name}: {e}")
        return False

results = []

# Test src packages
results.append(test_import("src package", "src"))
results.append(test_import("src.agents package", "src.agents"))
results.append(test_import("src.retrieval package", "src.retrieval"))
results.append(test_import("src.ingestion package", "src.ingestion"))
results.append(test_import("src.temporal package", "src.temporal"))
results.append(test_import("src.safety package", "src.safety"))
results.append(test_import("src.evaluation package", "src.evaluation"))
results.append(test_import("src.tools package", "src.tools"))
results.append(test_import("src.tracing package", "src.tracing"))

# Test individual modules
print("\n--- Module Imports ---")

# Agents
results.append(test_import("planner", "src.agents.planner"))
results.append(test_import("router", "src.agents.router"))
results.append(test_import("grader", "src.agents.grader"))
results.append(test_import("synthesizer", "src.agents.synthesizer"))

# Retrieval
results.append(test_import("dense_index", "src.retrieval.dense_index"))
results.append(test_import("bm25_index", "src.retrieval.bm25_index"))
results.append(test_import("rrf_fusion", "src.retrieval.rrf_fusion"))
results.append(test_import("cross_encoder_reranker", "src.retrieval.cross_encoder_reranker"))
results.append(test_import("metadata_filter", "src.retrieval.metadata_filter"))

# Temporal
results.append(test_import("temporal_resolver", "src.temporal.temporal_conflict_resolver"))

# Safety
results.append(test_import("abstention_guardrail", "src.safety.abstention_guardrail"))

# Evaluation
results.append(test_import("golden_dataset", "src.evaluation.golden_dataset"))
results.append(test_import("ablation_study", "src.evaluation.ablation"))
results.append(test_import("metrics", "src.evaluation.metrics"))

# Tracing
results.append(test_import("execution_trace", "src.tracing.execution_trace"))

# Ingestion
results.append(test_import("ingest_document", "src.ingestion.ingest"))
results.append(test_import("PDFParser", "src.ingestion.parser"))

print(f"\n{'='*50}")
print(f"Results: {sum(results)}/{len(results)} tests passed")
if all(results):
    print("✅ All module imports successful")
    sys.exit(0)
else:
    print("❌ Some module imports failed")
    sys.exit(1)
