#!/usr/bin/env python
"""Fix grader.py indentation issues."""
import os

filepath = "/Users/javai/Desktop/CEP/CEP_Project/src/agents/grader.py"

with open(filepath, 'r') as f:
    content = f.read()

# The issue: the if block at line 553 needs proper structure
# Let's replace the if block ending with proper syntax

# Find the if statement and its surrounding code
# We'll replace the specific problematic lines

# Line 553 (0-indexed 552): '                if contra_i and contra_j:'
# Lines 554-558: body of if
# Line 559: blank/blanks
# Lines 560-561: return statement

# We need to ensure the if block has proper content and the return is at the right level
# Let's replace the entire if-return section

old_pattern = """                if contra_i and contra_j:
                    # If both mention contraindications but for different conditions,
                    # that's not necessarily a contradiction
                    # But if one says "contraindicated for X" and another says
                    # "contraindicated for NOT X", that would be
                    # For now, just note multiple contraindications exist

                # If we found significant contradictions
                return contradictions > 0"""

new_pattern = """                if contra_i and contra_j:
                    contradictions += 1
                    
                # If we found significant contradictions
                return contradictions > 0"""

if old_pattern in content:
    content = content.replace(old_pattern, new_pattern)
    with open(filepath, 'w') as f:
        f.write(content)
    print("Fixed grader.py - replaced if-block")
else:
    print("Pattern not found in grader.py")
    # Debug: show what's actually at those lines
    lines = content.split('\n')
    for i in range(549, 565):
        print(f"Line {i+1}: {repr(lines[i])[:80]}")
