import sys
import os

# Add project directory to path
project_dir = "/Users/javai/Desktop/CEP/CEP_Project"
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

def test_import(module_name, import_path):
    """Test that a module can be imported."""
    try:
        exec(f"from {import_path} import *")
        print(f"  PASS: {module_name}")
        return True
    except Exception as e:
        print(f"  FAIL: {module_name}: {e}")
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
print("\n--- Agent Modules ---")
results.append(test_import("planner", "src.agents.planner"))
results.append(test_import("router", "src.agents.router"))
results.append(test_import("grader", "src.agents.grader"))
results.append(test_import("synthesizer", "src.agents.synthesizer"))

print("\n--- Retrieval Modules ---")
results.append(test_import("dense_index", "src.retrieval.dense_index"))
results.append(test_import("bm25_index", "src.retrieval.bm25_index"))
results.append(test_import("rrf_fusion", "src.retrieval.rrf_fusion"))
results.append(test_import("cross_encoder_reranker", "src.retrieval.cross_encoder_reranker"))
results.append(test_import("metadata_filter", "src.retrieval.metadata_filter"))

print("\n--- Temporal Module ---")
results.append(test_import("temporal_resolver", "src.temporal.temporal_conflict_resolver"))

print("\n--- Safety Module ---")
results.append(test_import("abstention_guardrail", "src.safety.abstention_guardrail"))

print("\n--- Evaluation Module ---")
results.append(test_import("golden_dataset", "src.evaluation.golden_dataset"))
results.append(test_import("ablation_study", "src.evaluation.ablation"))
results.append(test_import("metrics", "src.evaluation.metrics"))

print("\n--- Tracing Module ---")
results.append(test_import("execution_trace", "src.tracing.execution_trace"))

print("\n--- Ingestion Module ---")
results.append(test_import("ingest_document", "src.ingestion.ingest"))
results.append(test_import("PDFParser", "src.ingestion.parser"))

# Summary
print(f"\n{'='*50}")
total = len(results)
passed = sum(1 for r in results if r)
failed = total - passed
print(f"Results: {passed}/{total} tests passed, {failed} failed")
if failed > 0:
    sys.exit(1)
else:
    print("All imports successful")
    sys.exit(0)
