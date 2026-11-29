"""
Serverless vs Server-Based Data Processing - College Data Case Study
M.Sc. IT Sem 1 | Data Engineering Tiny Project

Run:  python main.py
Output: data/*.csv, outputs/*.png, outputs/*.csv, outputs/summary.txt
"""
import math
import time
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ----------------------------------------------------------------------
# 1. ASSUMPTIONS (state these clearly in your report)
# ----------------------------------------------------------------------
# Serverless (AWS Lambda style, approximate public pricing)
LAMBDA_PRICE_PER_REQUEST = 0.20 / 1_000_000   # USD per invocation
LAMBDA_PRICE_PER_GB_SEC = 0.0000166667        # USD per GB-second
LAMBDA_MEMORY_GB = 0.5                        # 512 MB function
LAMBDA_THROUGHPUT = 2_000                     # records/sec per invocation (ETL job)
LAMBDA_CONCURRENCY = 50                       # parallel invocations used
LAMBDA_COLD_START_SEC = 0.25                  # startup delay per run
CHUNK_SIZE = 10_000                           # records handled by one invocation
MERGE_SEC_PER_CHUNK = 0.01                    # cost of combining partial results

# Server-based (EC2 t3.medium style, always on)
SERVER_PRICE_PER_HOUR = 0.0416                # USD per hour, billed even when idle
SERVER_THROUGHPUT = 8_000                     # records/sec on one server (sequential)
HOURS_PER_MONTH = 730
MAX_UTILISATION = 0.70                        # keep 30% headroom on a server

WORKLOAD_SIZES = [1_000, 10_000, 100_000, 1_000_000]
DEPARTMENTS = ["IT", "CS", "Mechanical", "Electrical", "Civil"]
PASS_MARK = 40

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ----------------------------------------------------------------------
# 2. WORKLOAD GENERATION
# ----------------------------------------------------------------------
def generate_workload(n, seed=42):
    """Synthetic college records: student, department, semester, marks, attendance."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "student_id": np.arange(1, n + 1),
        "department": rng.choice(DEPARTMENTS, n),
        "semester": rng.integers(1, 9, n),
        "marks": rng.normal(62, 16, n).clip(0, 100).round(1),
        "attendance": rng.normal(78, 12, n).clip(0, 100).round(1),
    })
    # inject ~1% missing marks so the cleaning step has real work to do
    missing = rng.choice(n, size=max(1, n // 100), replace=False)
    df.loc[missing, "marks"] = np.nan
    return df


# ----------------------------------------------------------------------
# 3. THE PROCESSING JOB (same job for both architectures)
# ----------------------------------------------------------------------
def to_grade(m):
    if m >= 75: return "A"
    if m >= 60: return "B"
    if m >= PASS_MARK: return "C"
    return "F"


def process_chunk(chunk):
    """Clean -> transform -> partial aggregate (sums and counts, so chunks can be merged)."""
    chunk = chunk.dropna(subset=["marks"]).copy()          # clean
    chunk["grade"] = chunk["marks"].map(to_grade)           # transform
    chunk["passed"] = (chunk["marks"] >= PASS_MARK).astype(int)
    return chunk.groupby("department").agg(
        sum_marks=("marks", "sum"),
        sum_att=("attendance", "sum"),
        count=("marks", "count"),
        passed=("passed", "sum"),
    )


def finalise(partial):
    """Turn summed partials into final per-department results."""
    total = partial.groupby(level=0).sum()
    return pd.DataFrame({
        "avg_marks": total["sum_marks"] / total["count"],
        "avg_attendance": total["sum_att"] / total["count"],
        "pass_rate_%": 100 * total["passed"] / total["count"],
        "students": total["count"],
    }).round(2)


# ----------------------------------------------------------------------
# 4. SERVER-BASED SIMULATOR (one always-on machine, sequential)
# ----------------------------------------------------------------------
def run_server(df):
    t0 = time.time()
    result = finalise(process_chunk(df))
    measured = time.time() - t0
    n = len(df)
    sim_time = n / SERVER_THROUGHPUT
    run_cost = SERVER_PRICE_PER_HOUR * sim_time / 3600      # marginal cost of this run only
    return result, {"sim_time_s": sim_time, "run_cost_usd": run_cost, "measured_s": measured}


# ----------------------------------------------------------------------
# 5. SERVERLESS SIMULATOR (split into chunks, parallel invocations)
# ----------------------------------------------------------------------
def run_serverless(df):
    t0 = time.time()
    n = len(df)
    chunks = [df.iloc[i:i + CHUNK_SIZE] for i in range(0, n, CHUNK_SIZE)]
    partials = [process_chunk(c) for c in chunks]           # each = one invocation
    result = finalise(pd.concat(partials))
    measured = time.time() - t0

    durations = [len(c) / LAMBDA_THROUGHPUT for c in chunks]
    waves = math.ceil(len(chunks) / LAMBDA_CONCURRENCY)
    sim_time = (LAMBDA_COLD_START_SEC + waves * max(durations)
                + MERGE_SEC_PER_CHUNK * len(chunks))
    gb_seconds = sum(durations) * LAMBDA_MEMORY_GB
    cost = len(chunks) * LAMBDA_PRICE_PER_REQUEST + gb_seconds * LAMBDA_PRICE_PER_GB_SEC
    return result, {"sim_time_s": sim_time, "run_cost_usd": cost, "measured_s": measured,
                    "invocations": len(chunks)}


# ----------------------------------------------------------------------
# 6. MONTHLY COST MODELS (this is where the real difference appears)
# ----------------------------------------------------------------------
SERVERLESS_COST_PER_RECORD = (
    LAMBDA_PRICE_PER_REQUEST / CHUNK_SIZE
    + (1 / LAMBDA_THROUGHPUT) * LAMBDA_MEMORY_GB * LAMBDA_PRICE_PER_GB_SEC
)
SERVER_CAPACITY_PER_MONTH = SERVER_THROUGHPUT * HOURS_PER_MONTH * 3600 * MAX_UTILISATION


def monthly_cost_serverless(records):
    return records * SERVERLESS_COST_PER_RECORD


def monthly_cost_server(records):
    servers = max(1, math.ceil(records / SERVER_CAPACITY_PER_MONTH))
    return servers * SERVER_PRICE_PER_HOUR * HOURS_PER_MONTH


# Spiky college year (records processed per month, in millions)
COLLEGE_YEAR_M = {"Jan": 200, "Feb": 100, "Mar": 150, "Apr": 600, "May": 3000, "Jun": 1500,
                  "Jul": 800, "Aug": 200, "Sep": 100, "Oct": 100, "Nov": 400, "Dec": 2500}


# ----------------------------------------------------------------------
# 7. GRAPHS
# ----------------------------------------------------------------------
def plot_time_cost(table):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(table["records"], table["server_time_s"], "o-", label="Server-based")
    ax[0].plot(table["records"], table["serverless_time_s"], "s-", label="Serverless")
    ax[0].set(xscale="log", yscale="log", xlabel="Records in job", ylabel="Processing time (s)",
              title="Processing time vs workload size")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(table["records"], table["server_run_cost"], "o-", label="Server-based (marginal)")
    ax[1].plot(table["records"], table["serverless_run_cost"], "s-", label="Serverless")
    ax[1].set(xscale="log", yscale="log", xlabel="Records in job", ylabel="Cost per run (USD)",
              title="Cost per run vs workload size")
    ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig("outputs/1_time_and_cost_per_run.png", dpi=150); plt.close()


def plot_break_even():
    records = np.logspace(7, 10.6, 300)                     # 10M .. ~40B records / month
    sl = [monthly_cost_serverless(r) for r in records]
    sv = [monthly_cost_server(r) for r in records]
    be = next((r for r, a, b in zip(records, sl, sv) if a > b), None)
    plt.figure(figsize=(8, 4.5))
    plt.plot(records, sv, label="Server-based (always on, adds servers)")
    plt.plot(records, sl, label="Serverless (pay per use)")
    if be:
        plt.axvline(be, color="red", ls="--", label=f"Break-even ~ {be/1e9:.1f} billion records/month")
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("Records processed per month"); plt.ylabel("Monthly cost (USD)")
    plt.title("Break-even: when does a server become cheaper?")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig("outputs/2_break_even.png", dpi=150); plt.close()
    return be


def plot_college_year():
    months = list(COLLEGE_YEAR_M)
    sl = [monthly_cost_serverless(v * 1e6) for v in COLLEGE_YEAR_M.values()]
    sv = [monthly_cost_server(v * 1e6) for v in COLLEGE_YEAR_M.values()]
    x = np.arange(len(months))
    plt.figure(figsize=(10, 4.5))
    plt.bar(x - 0.2, sv, 0.4, label=f"Server-based (total ${sum(sv):.0f})")
    plt.bar(x + 0.2, sl, 0.4, label=f"Serverless (total ${sum(sl):.0f})")
    plt.xticks(x, months); plt.ylabel("Monthly cost (USD)")
    plt.title("College year: spiky workload (admissions, exams, results)")
    plt.legend(); plt.grid(axis="y", alpha=.3); plt.tight_layout()
    plt.savefig("outputs/3_college_year_cost.png", dpi=150); plt.close()
    return sum(sl), sum(sv)


def draw_architecture():
    def box(ax, x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="black"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(ax, x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.5))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    ax.text(6, 5.75, "Architecture comparison: college data processing", ha="center",
            fontsize=13, weight="bold")
    # Serverless
    ax.text(0.2, 4.9, "SERVERLESS", fontsize=11, weight="bold", color="#1b5e20")
    for i, (t, c) in enumerate([("College data\n(CSV / JSON)", "#e3f2fd"),
                                ("Object store\n(S3)", "#fff3e0"),
                                ("Event trigger", "#f3e5f5"),
                                ("Functions x N\n(Lambda, parallel)", "#c8e6c9"),
                                ("Results store\n+ dashboard", "#e3f2fd")]):
        box(ax, 0.3 + i * 2.3, 3.7, 1.8, 0.9, t, c)
        if i: arrow(ax, 0.3 + i * 2.3 - 0.5, 4.15, 0.3 + i * 2.3, 4.15)
    ax.text(0.3, 3.35, "Pay per use  |  auto-scales  |  no server management  |  cold-start delay",
            fontsize=9, style="italic")
    # Server-based
    ax.text(0.2, 2.5, "SERVER-BASED", fontsize=11, weight="bold", color="#b71c1c")
    for i, (t, c) in enumerate([("College data\n(CSV / JSON)", "#e3f2fd"),
                                ("Upload / ingest\nservice", "#fff3e0"),
                                ("Always-on server\n(EC2 / VM)", "#ffcdd2"),
                                ("Database\n(SQL)", "#fff3e0"),
                                ("Results +\ndashboard", "#e3f2fd")]):
        box(ax, 0.3 + i * 2.3, 1.3, 1.8, 0.9, t, c)
        if i: arrow(ax, 0.3 + i * 2.3 - 0.5, 1.75, 0.3 + i * 2.3, 1.75)
    ax.text(0.3, 0.95, "Fixed hourly cost  |  fixed capacity  |  patching, monitoring, scaling by admin",
            fontsize=9, style="italic")
    plt.tight_layout(); plt.savefig("outputs/0_architecture_diagram.png", dpi=150); plt.close()


# ----------------------------------------------------------------------
# 8. TEST CASES
# ----------------------------------------------------------------------
def run_tests(comparison, results_match, be):
    tests = []

    def add(name, inp, expected, actual, ok):
        tests.append({"Test Case": name, "Input": inp, "Expected Output": expected,
                      "Actual Output": actual, "Status": "Pass" if ok else "Fail"})

    d = generate_workload(1000)
    add("Row count of generated data", "n=1000", "1000 rows", f"{len(d)} rows", len(d) == 1000)
    add("Cleaning removes nulls", "1000 rows with ~1% missing marks", "0 nulls after dropna",
        f"{d.dropna(subset=['marks'])['marks'].isna().sum()} nulls",
        d.dropna(subset=["marks"])["marks"].isna().sum() == 0)
    add("Both architectures give identical results", "100K records", "Results equal",
        "Equal" if results_match else "Different", results_match)
    add("Costs are never negative", "all workloads", "cost >= 0",
        f"min={comparison[['server_run_cost','serverless_run_cost']].min().min():.8f}",
        (comparison[["server_run_cost", "serverless_run_cost"]] >= 0).all().all())
    add("Serverless cost grows with workload", "1K -> 1M records", "increasing",
        "increasing" if comparison["serverless_run_cost"].is_monotonic_increasing else "not increasing",
        comparison["serverless_run_cost"].is_monotonic_increasing)
    add("Server time grows with workload", "1K -> 1M records", "increasing",
        "increasing" if comparison["server_time_s"].is_monotonic_increasing else "not increasing",
        comparison["server_time_s"].is_monotonic_increasing)
    big = comparison.iloc[-1]
    add("Serverless faster on largest job", "1M records", "serverless time < server time",
        f"{big['serverless_time_s']:.1f}s vs {big['server_time_s']:.1f}s",
        big["serverless_time_s"] < big["server_time_s"])
    add("Break-even point exists", "10M-40B records/month", "a break-even value",
        f"{be/1e9:.2f} billion" if be else "none", be is not None)
    pd.DataFrame(tests).to_csv("outputs/test_results.csv", index=False)
    return pd.DataFrame(tests)


# ----------------------------------------------------------------------
# 9. MAIN
# ----------------------------------------------------------------------
def main():
    print("Generating workloads and running both architectures...\n")
    rows, last_match = [], True
    for n in WORKLOAD_SIZES:
        df = generate_workload(n)
        if n <= 100_000:
            df.to_csv(f"data/college_{n}.csv", index=False)
        res_sv, m_sv = run_server(df)
        res_sl, m_sl = run_serverless(df)
        match = np.allclose(res_sv.values, res_sl.values)
        if n == 100_000:
            last_match = match
        rows.append({
            "records": n,
            "server_time_s": round(m_sv["sim_time_s"], 3),
            "serverless_time_s": round(m_sl["sim_time_s"], 3),
            "server_run_cost": m_sv["run_cost_usd"],
            "serverless_run_cost": m_sl["run_cost_usd"],
            "invocations": m_sl["invocations"],
            "results_match": match,
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv("outputs/comparison_table.csv", index=False)
    print(comparison.to_string(index=False), "\n")

    print("Sample analytical result (100K records, per department):")
    sample = run_serverless(generate_workload(100_000))[0]
    sample.to_csv("outputs/department_results.csv")
    print(sample, "\n")

    draw_architecture()
    plot_time_cost(comparison)
    be = plot_break_even()
    sl_total, sv_total = plot_college_year()

    mgmt = pd.DataFrame({
        "Factor": ["Setup effort", "Maintenance / patching", "Scaling", "Monitoring",
                   "Idle cost", "Startup delay", "Cost predictability", "Best for"],
        "Serverless": ["Low (upload function)", "Provider handles it", "Automatic, parallel",
                       "Built-in logs", "None (pay per use)", "Cold start ~0.25s",
                       "Varies with usage", "Spiky / occasional workloads"],
        "Server-based": ["Medium (provision, install)", "Admin must patch / update",
                         "Manual (add servers)", "Admin sets up tools", "Paid 24x7",
                         "None (always running)", "Fixed monthly bill", "Steady heavy workloads"],
    })
    mgmt.to_csv("outputs/management_comparison.csv", index=False)

    tests = run_tests(comparison, last_match, be)
    print("Test results:")
    print(tests[["Test Case", "Status"]].to_string(index=False), "\n")

    summary = f"""SUMMARY OF FINDINGS
-------------------
1. Speed: for the 1M-record job, serverless takes {comparison.iloc[-1]['serverless_time_s']:.1f}s vs {comparison.iloc[-1]['server_time_s']:.1f}s on one server (parallel scaling).
2. Small jobs: server is faster for 1K records (serverless pays a cold-start delay).
3. Spiky college year: serverless costs ${sl_total:.2f} vs ${sv_total:.2f} for an always-on server.
4. Break-even: server becomes cheaper above ~{be/1e9:.1f} billion records/month (steady, heavy load).
5. Recommendation: serverless for admissions/exam/result spikes; a server (or hybrid) only if
   the college runs constant, very large processing all month.
"""
    open("outputs/summary.txt", "w").write(summary)
    print(summary)
    print("All outputs saved in the outputs/ and data/ folders.")


if __name__ == "__main__":
    main()
