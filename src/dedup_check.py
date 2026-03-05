#!/usr/bin/env python3
import pandas as pd
import json
from stage0 import read_stage0_data

def check_deduplication():
    df = read_stage0_data()
    print(f"Total jobs in stage0 data: {len(df)}")
    
    # Check by Link
    link_dups = df.duplicated(subset=['Link'], keep=False)
    print(f"Duplicates by Link: {link_dups.sum()} rows")
    if link_dups.sum() > 0:
        print(df[link_dups][['Company', 'Role', 'Link']].sort_values('Link').head(10))

    # Check by Company + Role + Location
    # We lowercased title and company for matching
    df['Role_lower'] = df.get('Role', df.get('role', '')).astype(str).str.lower().str.strip()
    df['Company_lower'] = df.get('Company', df.get('company', '')).astype(str).str.lower().str.strip()
    
    comp_title_dups = df.duplicated(subset=['Company_lower', 'Role_lower'], keep=False)
    print(f"\nDuplicates by Company + Role: {comp_title_dups.sum()} rows")
    if comp_title_dups.sum() > 0:
        print(df[comp_title_dups][['Company', 'Role', 'Link', 'Company_lower', 'Role_lower']].sort_values(['Company_lower', 'Role_lower']).drop(columns=['Company_lower', 'Role_lower']).head(10))

if __name__ == '__main__':
    check_deduplication()
