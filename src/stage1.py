import os
import re
import copy
import json
import threading
import requests
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from bs4 import BeautifulSoup
from model_client import ModelClient, load_config

JOB_DATA_FORMAT = {'title': 'N/A', 'description': 'N/A', 'date_posted': 'N/A'}

# --- OpenAI-based parser (uses ModelClient) ---

def parse_misc_soup(soup, client):
    """Parse unrecognized job pages using the OpenAI model via ModelClient."""
    if not soup:
        return copy.deepcopy(JOB_DATA_FORMAT)
    
    text_content = soup.get_text(separator='\n', strip=True)[:15000]
    
    prompt = (
        "Extract the following fields from the given job posting text verbatim: "
        "'title', 'description', and 'date_posted'. "
        "Respond ONLY with a JSON object containing these keys. "
        "If you cannot find a field, set its value to 'N/A'. "
        "Return None (as in, no JSON object, just a 'None' string or empty text) in case of a complete failure.\n\n"
        f"Text:\n{text_content}"
    )
    
    content = client.complete(
        prompt,
        system_msg="You are a helpful data extraction assistant that outputs request job data verbatim from the given HTML soup in a perfectly formatted JSON.",
        response_format={"type": "json_object"}
    )
    
    if not content or content.strip().lower() == 'none':
        return copy.deepcopy(JOB_DATA_FORMAT)
    
    try:
        job_data = json.loads(content)
        job_json = copy.deepcopy(JOB_DATA_FORMAT)
        job_json.update({
            'title': job_data.get('title', 'N/A'),
            'description': job_data.get('description', 'N/A'),
            'date_posted': job_data.get('date_posted', 'N/A')
        })
        return job_json
    except (json.JSONDecodeError, Exception) as e:
        print(f"Failed to parse OpenAI response: {e}")
        return copy.deepcopy(JOB_DATA_FORMAT)

# --- HTTP fetcher ---

def fetch_html(url):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            # Fix encoding: requests defaults to Latin-1 when no charset header,
            # which garbles UTF-8 characters (e.g. ® → Â®)
            if response.encoding and 'charset' not in response.headers.get('Content-Type', ''):
                response.encoding = response.apparent_encoding
            return BeautifulSoup(response.text, 'lxml')
        else:
            print(f"Failed to fetch (Status {response.status_code}): {url}")
            return None

    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return None

# --- URL classifiers ---

def is_workday_url(url):
    workday_keywords = ['myworkdayjobs', 'workday']
    return any(keyword in url.lower() for keyword in workday_keywords)

def is_greenhouse_url(url):
    return 'boards.greenhouse.io' in url or 'job-boards.greenhouse.io' in url

def is_lever_url(url):
    return 'jobs.lever.co' in url

def is_ashby_url(url):
    return 'jobs.ashbyhq.com' in url

def is_jobvite_url(url):
    return 'jobs.jobvite.com' in url

# --- Site-specific parsers ---

def parse_workday_soup(soup):
    """
    Extracts the structured JSON-LD data from the Workday head tag.
    This contains the title, description, and location metadata.
    """
    if not soup:
        return JOB_DATA_FORMAT
    
    # Workday stores structured data in type="application/ld+json"
    script_tag = soup.find('script', type='application/ld+json')
    
    if script_tag:
        try:
            # Parse the string content of the script tag into a dict
            job_data = json.loads(script_tag.string)
            job_json = copy.deepcopy(JOB_DATA_FORMAT)
            job_json.update({
                'title': job_data['title'],
                'description': job_data['description'], 
                'date_posted': job_data['datePosted']
            })
            return job_json
        except (json.JSONDecodeError, AttributeError) as e:
            print(f"Failed to parse Workday JSON: {e}")
            return JOB_DATA_FORMAT
            
    return JOB_DATA_FORMAT

def get_meta_fallback(soup, job_info):
    """
    Final helper to fill any remaining N/A fields from meta tags.
    """
    def get_meta(soup, attrs):
        tag = soup.find('meta', attrs=attrs)
        return tag.get('content', '').strip() if tag else ''

    if job_info['title'] == 'N/A':
        job_info['title'] = (get_meta(soup, {'property': 'og:title'}) or 
                             get_meta(soup, {'name': 'twitter:title'}) or 
                             get_meta(soup, {'name': 'title'}) or 'N/A')

    if job_info['description'] == 'N/A':
        job_info['description'] = (get_meta(soup, {'property': 'og:description'}) or 
                                   get_meta(soup, {'name': 'twitter:description'}) or 
                                   get_meta(soup, {'name': 'description'}) or 'N/A')

    if job_info['date_posted'] == 'N/A':
        job_info['date_posted'] = (get_meta(soup, {'name': 'date'}) or 
                                   get_meta(soup, {'property': 'article:published_time'}) or 'N/A')
    return job_info

def parse_greenhouse_soup(soup):
    job_info = copy.deepcopy(JOB_DATA_FORMAT)
    if not soup: return job_info

    # 1. JSON-LD
    script_tag = soup.find('script', type='application/ld+json')
    if script_tag:
        try:
            job_data = json.loads(script_tag.string)
            if isinstance(job_data, list): job_data = job_data[0]
            job_info['title'] = job_data.get('title', 'N/A')
            job_info['description'] = job_data.get('description', 'N/A')
            job_info['date_posted'] = job_data.get('datePosted', 'N/A')
        except: pass

    # 2. DOM (HTML) - Overwrite only if empty or placeholder
    if job_info['description'] == 'N/A' or len(job_info['description']) < 200:
        title_tag = soup.find('h1', class_='section-header') or soup.find(class_='app-title')
        if title_tag: job_info['title'] = title_tag.get_text(strip=True)
        
        desc_tag = (soup.find('div', class_='job__description') or 
                    soup.find('div', id='content') or 
                    soup.find('div', class_='contents'))
        if desc_tag: job_info['description'] = desc_tag.get_text(separator='\n', strip=True)

    # 3. Meta Fallback
    return get_meta_fallback(soup, job_info)

def parse_lever_soup(soup):
    job_info = copy.deepcopy(JOB_DATA_FORMAT)
    if not soup: return job_info

    # 1. JSON-LD (Usually contains the date)
    script_tag = soup.find('script', type='application/ld+json')
    if script_tag:
        try:
            job_data = json.loads(script_tag.string)
            if isinstance(job_data, list): job_data = job_data[0]
            job_info['title'] = job_data.get('title', 'N/A')
            job_info['description'] = job_data.get('description', 'N/A')
            job_info['date_posted'] = job_data.get('datePosted', 'N/A')
        except: pass

    # 2. DOM (HTML) - Get Full Sections
    headline_div = soup.find('div', class_='posting-headline')
    if headline_div and headline_div.find('h2'):
        job_info['title'] = headline_div.find('h2').get_text(strip=True)

    desc_sections = []
    for qa_attr in ['job-description', 'salary-range', 'closing-description']:
        section = soup.find('div', attrs={'data-qa': qa_attr})
        if section: desc_sections.append(section.get_text(separator='\n', strip=True))
    
    if desc_sections:
        job_info['description'] = "\n\n".join(desc_sections)

    # 3. Meta Fallback
    return get_meta_fallback(soup, job_info)

def parse_ashby_soup(soup):
    job_info = copy.deepcopy(JOB_DATA_FORMAT)
    if not soup: return job_info

    # 1. JSON-LD
    script_tag = soup.find('script', type='application/ld+json')
    if script_tag:
        try:
            job_data = json.loads(script_tag.string)
            job_info['title'] = job_data.get('title', 'N/A')
            job_info['description'] = job_data.get('description', 'N/A')
            job_info['date_posted'] = job_data.get('datePosted', 'N/A')
        except: pass

    # 2. DOM (HTML)
    if job_info['description'] == 'N/A':
        title_elem = soup.find('h1')
        if title_elem: job_info['title'] = title_elem.get_text(strip=True)
        
        desc_elem = soup.find('div', class_=re.compile(r'jobDescription')) or soup.find('article')
        if desc_elem: job_info['description'] = desc_elem.get_text(separator='\n', strip=True)

    # 3. Meta Fallback
    return get_meta_fallback(soup, job_info)

def parse_jobvite_soup(soup):
    if not soup: return JOB_DATA_FORMAT

    title_elem = soup.find('h2', class_='jv-header')
    title = title_elem.get_text(strip=True) if title_elem else "N/A"
    desc_elem = soup.find('div', class_='jv-job-detail-description')
    description = desc_elem.get_text(separator='\n', strip=True) if desc_elem else "N/A"

    job_json = copy.deepcopy(JOB_DATA_FORMAT)
    job_json.update({'title': title, 'description': description})
    return job_json

def parse_html(url, html_soup, client=None):
    """
    Umbrella function to route the soup to the correct parser based on URL.
    Falls back to OpenAI-based parsing for unsupported sites (requires client).
    """
    if not html_soup:
        return JOB_DATA_FORMAT
        
    if is_workday_url(url):
        return parse_workday_soup(html_soup)
    elif is_greenhouse_url(url):
        return parse_greenhouse_soup(html_soup)
    elif is_lever_url(url):
        return parse_lever_soup(html_soup)
    elif is_ashby_url(url):
        return parse_ashby_soup(html_soup)
    elif is_jobvite_url(url):
        return parse_jobvite_soup(html_soup)
    else:
        # Generic fallback: use OpenAI to parse
        return parse_misc_soup(html_soup, client)

# --- Threaded stage1 pipeline ---

def _process_single_job(url, combined_row, client):
    """Fetch and parse a single job URL. Called from thread pool."""
    html_soup = fetch_html(url)
    
    if is_lever_url(url) or is_ashby_url(url) or is_greenhouse_url(url) or is_jobvite_url(url) or is_workday_url(url):
        combined_row['is_supported'] = True
        
    job_info = parse_html(url, html_soup, client)
    
    if job_info is None: 
        print(f"Warning: parse_html returned None for {url}")
        job_info = copy.deepcopy(JOB_DATA_FORMAT)
    
    failed = (job_info == JOB_DATA_FORMAT)
    
    for key, value in job_info.items():
        combined_row[f'parsed_{key}'] = value
        
    return combined_row, failed


def _sanitize_value(v):
    """Convert a single value to a JSON-safe type."""
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    try:
        if pd.isna(v):
            return None
    except (ValueError, TypeError):
        pass
    return v


def _sanitize_record(record):
    """Convert pandas types (NaN, Timestamp, etc.) for valid JSON serialization."""
    return {k: _sanitize_value(v) for k, v in record.items()}


def parse_jd_stage1(s0_out):
    config = load_config()
    max_http_threads = config.get('concurrency', {}).get('max_http_threads', 10)
    
    # Initialize the model client (semaphore is internal)
    client = ModelClient()
    
    np_failures: int = 0
    new_fetches: int = 0
    cache_hits: int = 0
    total_written: int = 0
    
    # Load past stage1 records keyed by Link for O(1) lookup
    past_records = {}
    if os.path.exists('data/s1_out.json'):
        try:
            past_df = pd.read_json('data/s1_out.json', lines=True)
            for _, row in past_df.iterrows():
                record = row.to_dict()
                past_records[record['Link']] = record
        except Exception as e:
            print(f"Could not load past s1 records: {e}")

    # Track which links we process so we can merge inactive records later
    processed_links = set()
    
    # Separate cached vs new jobs
    jobs_to_fetch = []  # (url, combined_row) tuples for new jobs
    
    # Open output file for streaming writes (cache is already in memory)
    os.makedirs('data', exist_ok=True)
    outfile = open('data/s1_out.json', 'w')
    lock = threading.Lock()
    
    def _write_record(record):
        """Write a single JSONL record and flush to disk immediately."""
        nonlocal total_written
        clean = _sanitize_record(record)
        outfile.write(json.dumps(clean, ensure_ascii=False) + '\n')
        outfile.flush()
        total_written += 1
    
    for _, row in s0_out.iterrows():
        url = row['Link']
        if is_lever_url(url): 
            url = url.removesuffix('/apply')
        
        combined_row = row.to_dict()
        processed_links.add(url)
        
        # If we already have parsed data for this job, carry it forward
        if url in past_records and past_records[url].get('parsed_title') is not None:
            past = past_records[url]
            if past.get('parsed_title', 'N/A') == 'N/A':
                np_failures += 1
                continue
            # Update s0 metadata (company, location, etc.) but keep parsed fields
            past.update(combined_row)
            _write_record(past)
            cache_hits += 1
            continue
        
        # Queue for parallel fetching
        jobs_to_fetch.append((url, combined_row))
    
    # Parallel fetch+parse for new jobs — results stream to disk as they complete
    new_fetches = len(jobs_to_fetch)
    if jobs_to_fetch:
        pbar = tqdm(total=len(jobs_to_fetch), desc="Fetching new jobs")
        
        def _worker(args):
            url, combined_row = args
            result, failed = _process_single_job(url, combined_row, client)
            with lock:
                if not failed:
                    _write_record(result)
                pbar.update(1)
            return failed
        
        with ThreadPoolExecutor(max_workers=max_http_threads) as executor:
            for failed in executor.map(_worker, jobs_to_fetch):
                if failed:
                    np_failures += 1
        
        pbar.close()

    # Merge inactive past records not in current run (O(n) with set lookup)
    for link, record in past_records.items():
        if link not in processed_links:
            record['is_active'] = False
            _write_record(record)

    outfile.close()
    
    print(f"\nStage 1 Summary:")
    print(f"  Cache hits (skipped): {cache_hits}")
    print(f"  New fetches ({max_http_threads} threads): {new_fetches}")
    print(f"  Failed to parse (N/A): {np_failures}")
    print(f"  Total rows: {total_written}")