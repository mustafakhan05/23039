#!/usr/bin/env python
"""Fix execution_trace.py indentation issue."""

project_dir = "/Users/javai/Desktop/CEP/CEP_Project"
filepath = os.path.join(project_dir, "src/tracing/execution_trace.py")

with open(filepath, 'r') as f:
    content = f.read()

# Fix the return indentation in __repr__
old = " return f\"ExecutionTrace({self.trace_dict['plan']['query_id']})\""
new = "        return f\"ExecutionTrace({self.trace_dict['plan']['query_id']})\""

if old in content:
    new_content = content.replace(old, new)
    with open(filepath, 'w') as f:
        f.write(new_content)
    print("Fixed execution_trace.py indentation")
else:
    print("Pattern not found, checking alternative...")
    # Try alternative
    old2 = "return f\"ExecutionTrace"
    idx = content.find(old2)
    if idx >= 0:
        # Find the line and fix indentation
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "ExecutionTrace" in line and i > 230:
                print(f"Line {i+1}: {repr(line)}")
    else:
        print("Alternative pattern not found either")

import os
