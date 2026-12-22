#!/usr/bin/env python
"""Add evaluation_metrics function to the metrics module."""

filepath = "/Users/javai/Desktop/CEP/CEP_Project/src/evaluation/metrics.py"

with open(filepath, 'r') as f:
    content = f.read()

# Add the evaluation_metrics function at the end
new_function = '''

def evaluation_metrics(results):
    """Compute overall evaluation metrics from ablation study results.
    
    Args:
        results: Dict of ablation results per configuration
        
    Returns:
        Dict with summarized metrics
    """
    summary = {}
    for config, result in results.items():
        if 'metrics' in result:
            summary[config] = result['metrics']
    return summary

'''
if 'def evaluation_metrics' not in content:
    content += new_function
    with open(filepath, 'w') as f:
        f.write(content)
    print("Added evaluation_metrics function to metrics.py")
else:
    print("evaluation_metrics function already exists")