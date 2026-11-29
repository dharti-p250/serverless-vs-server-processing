# Serverless vs Server-Based Data Processing (College Data Case Study)

M.Sc. IT Sem 1 | Data Engineering Tiny Project

## How to run
1. Clone the repository
2. `pip install -r requirements.txt`
3. `python main.py`

## What it does
- Generates college workloads (1K, 10K, 100K, 1M records)
- Runs the same processing job (clean, grade, per-department analytics) through a
  serverless model (chunks, parallel functions) and a server-based model (one always-on machine)
- Compares time, cost per run, monthly cost, break-even point and management effort
- Runs 8 test cases

## Outputs (outputs/ folder)
- 0_architecture_diagram.png
- 1_time_and_cost_per_run.png
- 2_break_even.png
- 3_college_year_cost.png
- comparison_table.csv, department_results.csv, management_comparison.csv
- test_results.csv, summary.txt

## Assumptions
Prices are approximate public cloud pricing (Lambda: $0.20 per 1M requests, $0.0000166667 per GB-second;
EC2 t3.medium: $0.0416/hour). Throughputs (2,000 rec/s per function, 8,000 rec/s per server),
concurrency (50), cold start (0.25s) and chunk size (10,000) are modelling assumptions set at the top of main.py.
