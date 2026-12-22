#!/usr/bin/env python
"""Table lookup tool for structured drug-code and dosage table queries."""

import re


# Pre-built drug interaction and dosage tables
DRUG_TABLES = {
    "Drug X": {"dosage": "5mg daily", "frequency": "once daily", "max_daily": "10mg"},
    "Drug Y": {"dosage": "10mg twice daily", "frequency": "bid", "max_daily": "20mg"},
    # ... more drug tables
}


def table_lookup(query, table_name=None):
    """Lookup drug dosage and interaction information from pre-built tables.
    
    Args:
        query: User query containing drug name(s)
        table_name: Specific table to search (if None, searches all tables)
        
    Returns:
        Dict with dosage information and citations
    """
    # Extract drug names from query
    drug_names = re.findall(r'[A-Z][a-z]+\s?(?:[A-Z][a-z]+)?', query)
    
    results = []
    for drug_name in drug_names:
        if drug_name in DRUG_TABLES:
            info = DRUG_TABLES[drug_name]
            results.append({
                "drug": drug_name,
                "dosage": info["dosage"],
                "frequency": info["frequency"],
                "max_daily": info["max_daily"],
                "source": "pre_built_table"
            })
    
    if not results:
        return {"error": "No drug tables found matching query", "dosage": None}
    
    return {"results": results, "source": "pre_built_tables"}