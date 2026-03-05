from jobspy import scrape_jobs
import pandas as pd

jobs = scrape_jobs(
    site_name=["indeed", "linkedin", "zip_recruiter", "glassdoor", "google"],
    search_term="software engineer new grad",
    location="San Francisco, CA",
    results_wanted=10,
    hours_old=72,
    country_alp2="US",
)

print(f"Found {len(jobs)} jobs")
if len(jobs) > 0:
    print("Columns:", jobs.columns.tolist())
    # Save the raw output to inspect
    jobs.to_csv("jobspy_sample.csv")
    print(jobs.head(2).to_dict('records'))
