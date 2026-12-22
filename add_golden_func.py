#!/usr/bin/env python
"""Add golden_dataset function to the module."""

filepath = "/Users/javai/Desktop/CEP/CEP_Project/src/evaluation/golden_dataset.py"

with open(filepath, 'r') as f:
    content = f.read()

# Add the golden_dataset function at the end
new_function = '''

def golden_dataset(dataset_path="datasets/golden_dataset.json"):
    """Convenience function for creating and loading the default 50-question golden dataset.
    
    Args:
        dataset_path: Path to save/load the JSON dataset
        
    Returns:
        GoldenDataset instance with 50 questions
    """
    from src.evaluation.golden_dataset import GoldenDataset
    dataset = GoldenDataset(dataset_path=dataset_path)
    return dataset

'''
if 'def golden_dataset' not in content:
    content += new_function
    with open(filepath, 'w') as f:
        f.write(content)
    print("Added golden_dataset function to golden_dataset.py")
else:
    print("golden_dataset function already exists")