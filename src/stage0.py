import pandas as pd
import re
import pickle
import os
from bs4 import BeautifulSoup
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse


def get_markdown_tables(file_path):
    """Splits markdown by ## headers and captures the following table."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    sections = re.split(r'\n(##\s+.*)\n', content)
    tables_dict = {}
    
    for i in range(1, len(sections), 2):
        title = sections[i].strip('#').strip()
        body = sections[i+1]
        soup = BeautifulSoup(body, 'lxml')
        table = soup.find('table')
        if table:
            tables_dict[title] = str(table)
            
    return tables_dict

def parse_age_to_days(age_str):
    """Converts age strings (0d, 2mo, 1y) into integer days."""
    age_str = str(age_str).lower().strip()
    match = re.match(r'(\d+)([a-z]+)', age_str)
    if not match:
        return 0
    
    val, unit = int(match.group(1)), match.group(2)
    
    if unit == 'd':
        return val
    elif unit == 'mo':
        return val * 30
    elif unit == 'y':
        return val * 365
    return val

def table_to_dataframe(table_html):
    """
    Converts HTML table to DF with requested logic:
    - Company forward-fill (↳)
    - Location cleaning
    - Date Posted (Datetime in UTC with time reset to 00:00:00)
    - Link extraction (alt='Apply')
    """
    soup = BeautifulSoup(table_html, 'lxml')
    rows = soup.find_all('tr')
    
    if not rows:
        return pd.DataFrame()

    data = []
    # Extract headers from the first row
    headers = [th.get_text(strip=True) for th in rows[0].find_all(['th', 'td'])]
    
    # Get current UTC date and set time to midnight (00:00:00)
    today_midnight_utc = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    for row in rows[1:]:
        cols = row.find_all('td')
        if not cols: continue
        
        row_dict = {headers[i]: cols[i].get_text(strip=True) for i in range(len(cols))}
        
        # 1. Extract Link (href from <a> containing <img> with alt="Apply")
        app_col_idx = headers.index('Application') if 'Application' in headers else None
        link = ""
        if app_col_idx is not None:
            img = cols[app_col_idx].find('img', alt=lambda x: x and 'Apply' in x)
            if img and img.find_parent('a'):
                link = img.find_parent('a')['href']
        
        row_dict['Link'] = link
        data.append(row_dict)

    df = pd.DataFrame(data)

    # 2. Fix Company column (Forward-fill logic)
    if 'Company' in df.columns:
        df['Company'] = df['Company'].astype(str).str.strip()
        for i in range(len(df)):
            if '↳' in df.loc[i, 'Company'] or not df.loc[i, 'Company'] or df.loc[i, 'Company'] == 'nan':
                if i > 0:
                    df.loc[i, 'Company'] = df.loc[i-1, 'Company']

    # 3. Clean Location column
    if 'Location' in df.columns:
        df['Location'] = df['Location'].str.replace(r'\d+\s+locations', '', regex=True)
        df['Location'] = df['Location'].str.replace(r'\s+', ' ', regex=True).str.strip()

    # 4. Convert Age to numeric and calculate Midnight Datetime
    if 'Age' in df.columns:
        df['age_days'] = df['Age'].apply(parse_age_to_days)
        # Calculate Date: (Today 00:00:00 - age_days)
        df['Posted Date'] = df['age_days'].apply(lambda x: today_midnight_utc - timedelta(days=x))

    return df

def format_data(tables):
    data = {}
    for k, t in tables.items(): 
        df = table_to_dataframe(t)
        if len(df)<1: continue
        data[k] = df
    return data

def merge_to_master(fte_dict, intern_dict):
    """
    Combines individual table dictionaries into a single master DataFrame.
    """
    all_dfs = []

    # Mapping of source to JobType and suffix to remove for Category
    configs = [
        (fte_dict, 'FTE', 'New Grad Roles'),
        (intern_dict, 'Intern', 'Internship Roles')
    ]

    for data_dict, job_type, suffix in configs:
        for key, df in data_dict.items():
            # Copy to avoid modifying the original dictionary data
            temp_df = df.copy()
            
            # 1. Clean Category: Remove emojis and the suffix
            # Example: "💻 Software Engineering New Grad Roles" -> "Software Engineering"
            clean_category = key
            # Remove specific suffix
            clean_category = clean_category.replace(suffix, "").strip()
            # Remove any leading emojis/whitespace
            clean_category = re.sub(r'^[^\w\s]+\s*', '', clean_category)
            
            temp_df['Category'] = clean_category
            temp_df['JobType'] = job_type
            
            all_dfs.append(temp_df)

    if not all_dfs:
        return pd.DataFrame()

    # Combine everything
    master_df = pd.concat(all_dfs, ignore_index=True)
    
    # Remove the redundant 'Application' column if Link exists
    if 'Application' in master_df.columns:
        master_df = master_df.drop(columns=['Application'])
        
    return master_df

def clean_link(url):
    if not url or not isinstance(url, str):
        return url
    
    parsed = urlparse(url)
    params = parse_qsl(parsed.query)
    cleaned_params = [p for p in params if p[1] != 'Simplify']
    
    new_query = urlencode(cleaned_params)
    return urlunparse(parsed._replace(query=new_query))

def load_past_s0_records(path='data/s0_out.json'):
    """Load past stage0 output as a dict keyed by Link for fast lookup."""
    if not os.path.exists(path):
        return {}
    try:
        past_df = pd.read_json(path, lines=True)
        return {row['Link']: row.to_dict() for _, row in past_df.iterrows()}
    except Exception as e:
        print(f"Could not load past s0 records: {e}")
        return {}

def update_dfs_stage0():
    intern_tables = get_markdown_tables('data/interns_list.md')
    fte_tables = get_markdown_tables('data/fte_list.md')
    
    fte_data, intern_data = format_data(fte_tables), format_data(intern_tables)
    
    for k, d in fte_data.items(): print(k, len(d))
    for k, d in intern_data.items(): print(k, len(d))

    current_df = merge_to_master(fte_data, intern_data)
    current_df['Link'] = current_df['Link'].apply(clean_link)

    now = datetime.now(timezone.utc).isoformat()
    past_records = load_past_s0_records()
    current_links = set(current_df['Link'].tolist())

    # Build merged results
    results = []
    for _, row in current_df.iterrows():
        record = row.to_dict()
        record['is_active'] = True
        # Carry forward first_seen from past, or set to now
        past = past_records.get(record['Link'])
        record['first_seen'] = past.get('first_seen', now) if past else now
        results.append(record)

    # Append inactive past records no longer in current fetch
    for link, past_record in past_records.items():
        if link not in current_links:
            past_record['is_active'] = False
            results.append(past_record)

    combined_df = pd.DataFrame(results)
    
    active_count = combined_df['is_active'].sum()
    inactive_count = len(combined_df) - active_count
    print(f"Stage 0: {len(combined_df)} total | {active_count} active | {inactive_count} inactive")
    
    os.makedirs('data', exist_ok=True)
    combined_df.to_json('data/s0_out.json', lines=True, orient='records', force_ascii=False)
    return combined_df

def read_stage0_data():
    return pd.read_json('data/s0_out.json', lines=True)