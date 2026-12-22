#!/usr/bin/env python
"""Add ablation_study function to the module."""

filepath = "/Users/javai/Desktop/CEP/CEP_Project/src/evaluation/ablation_study.py"

with open(filepath, 'r') as f:
    content = f.read()

# Add the ablation_study function at the end
new_function = '''

def ablation_study(study_name="default"):
    """Convenience function for creating an AblationStudy instance.
    
    Args:
        study_name: Identifier for the ablation study
        
    Returns:
        AblationStudy instance
    """
    from src.evaluation.ablation import AblationStudy
    study = AblationStudy(study_name)
    return study

'''
if 'def ablation_study' not in content:
    content += new_function
    with open(filepath, 'w') as f:
        f.write(content)
    print("Added ablation_study function to ablation_study.py")
else:
    print("ablation_study function already exists")