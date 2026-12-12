"""Execute the phase-2 notebooks one after another and check the reported key results.

Used by ``notebooks/00_run_all.ipynb`` for the final consolidated run: every
notebook is executed in place (outputs are kept), with the code of this
checkout. The data must already be downloaded (``scripts/download_data.py``).

Run from the repository root::

    python scripts/run_all_notebooks.py            # all notebooks
    python scripts/run_all_notebooks.py 05 08      # only those whose name starts with 05 or 08
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

#: Notebooks of phase 2 in execution order (09 needs no data and no GPU and is kept as executed on CPU).
NOTEBOOKS = ["02_preprocessing_iforest", "03_feature_analysis", "04_failure_profiles",
             "05_temporal_detectors", "06_drift_adaptation", "07_explanations", "08_sensitivity",
             "10_report_figures"]

#: Seed-42 results recorded in docs/04_Methodology_Phase2/development_log.md
#: (file, row filter, column, reported value).
REPORTED = [
    ("wp3/wp3_runs.csv", {"detector": "if_1", "seed": 42}, "false_alarms_per_day", 0.153),
    ("wp3/wp3_runs.csv", {"detector": "lstm_ae", "seed": 42}, "false_alarms_per_day", 12.937),
    ("wp3/wp3_runs.csv", {"detector": "lstm_ae_1min", "seed": 42}, "false_alarms_per_day", 9.117),
    ("wp3b/wp3b_runs.csv", {"detector": "lstm_ae", "variant": "A", "seed": 42}, "false_alarms_per_day", 0.970),
    ("wp3b/wp3b_runs.csv", {"detector": "lstm_ae_1min", "variant": "A", "seed": 42}, "false_alarms_per_day", 1.460),
    ("wp3b/wp3b_runs.csv", {"detector": "lstm_ae", "variant": "B", "seed": 42}, "false_alarms_per_day", 1.696),
    ("wp6/wp6_runs.csv", {"variant": "IF-1 AND LSTM-AE-A", "seed": 42}, "false_alarms_per_day", 0.145),
    ("wp6/wp6_runs.csv", {"variant": "+uninterrupted load", "config": "if_1", "seed": 42}, "false_alarms_per_day", 0.344),
]


def run_notebooks(names: list[str]) -> pd.DataFrame:
    """Execute notebooks in place; a failure does not stop the following ones."""
    env = dict(os.environ, CASE_STUDY_SKIP_SETUP="1")
    rows = []
    for name in names:
        path = ROOT / "notebooks" / f"{name}.ipynb"
        if not path.exists():
            rows.append({"notebook": name, "status": "missing", "minutes": 0.0})
            continue
        print(f"[{time.strftime('%H:%M:%S')}] running {name} ...", flush=True)
        t0 = time.time()
        res = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                              "--inplace", "--ExecutePreprocessor.timeout=-1", str(path)],
                             cwd=path.parent, env=env, capture_output=True, text=True)
        minutes = (time.time() - t0) / 60
        ok = res.returncode == 0
        rows.append({"notebook": name, "status": "ok" if ok else "FAILED", "minutes": round(minutes, 1)})
        print(f"    {'ok' if ok else 'FAILED'} in {minutes:.1f} min", flush=True)
        if not ok:
            print(res.stderr[-3000:], flush=True)
    return pd.DataFrame(rows)


def check_reported(results_dir: Path | None = None) -> pd.DataFrame:
    """Compare the seed-42 key results of this run with the reported values."""
    results_dir = results_dir or ROOT / "results" / "phase2"
    rows = []
    for rel, flt, col, value in REPORTED:
        f = results_dir / rel
        got = float("nan")
        if f.exists():
            d = pd.read_csv(f)
            for k, v in flt.items():
                d = d[d[k] == v]
            if len(d) == 1:
                got = round(float(d[col].iloc[0]), 3)
        rows.append({"result": f"{rel}: " + ", ".join(f"{k}={v}" for k, v in flt.items()),
                     "reported": value, "this_run": got, "same": bool(got == value)})
    return pd.DataFrame(rows)


def main() -> None:
    wanted = sys.argv[1:]
    names = [n for n in NOTEBOOKS if not wanted or any(n.startswith(w) for w in wanted)]
    log = run_notebooks(names)
    out = ROOT / "results" / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    log.to_csv(out / "final_run_log.csv", index=False)
    print("\n", log.to_string(index=False))
    check = check_reported()
    check.to_csv(out / "final_run_reproduction_check.csv", index=False)
    print("\n", check.to_string(index=False))
    print("\nREPRODUCTION OK" if check["same"].all() else "\nREPRODUCTION FAILED - compare with the development log")


if __name__ == "__main__":
    main()
