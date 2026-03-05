import pandas as pd
from src.stage1 import parse_jd_stage1

s0_out = pd.DataFrame([
    {'Link': 'https://jobs.lever.co/example/123/apply', 'Company': 'Example Corp'}
])
parse_jd_stage1(s0_out)
