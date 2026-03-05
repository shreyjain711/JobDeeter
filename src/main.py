import time
from dotenv import load_dotenv
load_dotenv()

from stage0 import update_dfs_stage0, read_stage0_data
from stage1 import parse_jd_stage1

if __name__ == '__main__':
    t0 = time.time()
    
    # Stage 0: Parse markdown lists → s0_out.json
    print("=" * 50)
    print("STAGE 0: Parsing job lists")
    print("=" * 50)
    s0_data = update_dfs_stage0()
    print(f"Stage 0 completed in {time.time() - t0:.1f}s\n")
    
    # Stage 1: Fetch & parse HTML for active jobs only
    active_jobs = s0_data[s0_data['is_active'] == True]
    print("=" * 50)
    print(f"STAGE 1: Processing {len(active_jobs)} active jobs (skipping {len(s0_data) - len(active_jobs)} inactive)")
    print("=" * 50)
    
    t1 = time.time()
    parse_jd_stage1(active_jobs)
    print(f"Stage 1 completed in {time.time() - t1:.1f}s")
    
    print(f"\nTotal pipeline time: {time.time() - t0:.1f}s")
