#!/usr/bin/env python
"""Fix import issues in the CEP project."""

import sys
import os

project_dir = "/Users/javai/Desktop/CEP/CEP_Project"
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

fixed = 0
failed = 0

# 1. Fix router.py syntax error (already fixed above)
print("1. Checking router.py syntax...")
try:
    compile(open(os.path.join(project_dir, "src/agents/router.py")).read(), "router.py", "exec")
    print("   PASS: router.py syntax OK")
    fixed += 1
except SyntaxError as e:
    print(f"   FAIL: router.py syntax error: {e}")
    failed += 1

# 2. Check safety module
print("2. Checking safety module import...")
try:
    from src.safety.abstention_guardrail import AbstentionGuardrail
    print("   PASS: AbstentionGuardrail import OK")
    fixed += 1
except Exception as e:
    print(f"   FAIL: {e}")
    failed += 1

# 3. Check ablation module
print("3. Checking ablation module...")
try:
    from src.evaluation.ablation import AblationStudy
    print("   PASS: AblationStudy import OK")
    fixed += 1
except Exception as e:
    print(f"   FAIL: {e}")
    failed += 1

# 4. Check tracing module
print("4. Checking tracing module syntax...")
try:
    compile(open(os.path.join(project_dir, "src/tracing/execution_trace.py")).read(), "execution_trace.py", "exec")
    print("   PASS: execution_trace.py syntax OK")
    fixed += 1
except SyntaxError as e:
    print(f"   FAIL: execution_trace.py syntax error: {e}")
    failed += 1

# 5. Check golden_dataset module
print("5. Checking golden_dataset module...")
try:
    from src.evaluation.golden_dataset import GoldenDataset
    print("   PASS: GoldenDataset import OK")
    fixed += 1
except Exception as e:
    print(f"   FAIL: {e}")
    failed += 1

# 6. Test all agent imports
print("6. Testing all agent modules...")
agents = [
    ("planner", "src.agents.planner"),
    ("router", "src.agents.router"),
    ("grader", "src.agents.grader"),
    ("synthesizer", "src.agents.synthesizer"),
]
for name, mod_path in agents:
    try:
        exec(f"from {mod_path} import *")
        print(f"   PASS: {name}")
        fixed += 1
    except Exception as e:
        print(f"   FAIL: {name}: {e}")
        failed += 1

# 7. Test retrieval imports
print("7. Testing retrieval modules...")
retrieval = [
    ("dense_index", "src.retrieval.dense_index"),
    ("bm25_index", "src.retrieval.bm25_index"),
    ("rrf_fusion", "src.retrieval.rrf_fusion"),
    ("cross_encoder_reranker", "src.retrieval.cross_encoder_reranker"),
    ("metadata_filter", "src.retrieval.metadata_filter"),
]
for name, mod_path in retrieval:
    try:
        exec(f"from {mod_path} import *")
        print(f"   PASS: {name}")
        fixed += 1
    except Exception as e:
        print(f"   FAIL: {name}: {e}")
        failed += 1

# 8. Test temporal module
print("8. Testing temporal module...")
try:
    from src.temporal.temporal_conflict_resolver import TemporalConflictResolver
    print("   PASS: TemporalConflictResolver import OK")
    fixed += 1
except Exception as e:
    print(f"   FAIL: {e}")
    failed += 1

# 9. Test evaluation imports
print("9. Testing evaluation modules...")
evaluation = [
    ("golden_dataset", "src.evaluation.golden_dataset"),
    ("metrics", "src.evaluation.metrics"),
]
for name, mod_path in evaluation:
    try:
        exec(f"from {mod_path} import *")
        print(f"   PASS: {name}")
        fixed += 1
    except Exception as e:
        print(f"   FAIL: {name}: {e}")
        failed += 1

# Summary
print(f"\n{'='*50}")
print(f"Fixed: {fixed}, Failed: {failed}")
if failed > 0:
    sys.exit(1)
else:
    print("All fixes applied successfully")
    sys.exit(0)
