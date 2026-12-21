"""Event-level metrics of the final comparison, computed from the stored run results.

Adds two per-alarm metrics to the final comparison of ``results/phase2/report/``:

* **alarm precision**: share of alarm episodes that fall in a warning window
  (from 2 h before a failure to its end), i.e. how many alarms the maintenance
  team would see are real;
* **event F1**: harmonic mean of alarm precision and event recall.

Both are computed per seed from ``n_alarm_episodes`` and ``n_false_alarm_episodes``
and then averaged, like the other columns of ``final_comparison.csv``. No model
is run. Accuracy is not reported: about 97 % of the test windows are normal, so a
detector that never alarms would reach about 97 % accuracy.

Run from the repository root::

    python scripts/event_metrics.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase2"
OUT = RES / "report" / "event_metrics.csv"


def _add_event_metrics(runs: pd.DataFrame) -> pd.DataFrame:
    runs = runs.copy()
    true = runs["n_alarm_episodes"] - runs["n_false_alarm_episodes"]
    runs["alarm_precision"] = true / runs["n_alarm_episodes"]
    p, r = runs["alarm_precision"], runs["event_recall"]
    runs["event_f1"] = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return runs


def _summary(name: str, runs: pd.DataFrame, n_runs: str) -> dict:
    runs = _add_event_metrics(runs)
    has_auc = "roc_auc" in runs and runs["roc_auc"].notna().any()
    return {
        "configuration": name,
        "runs": n_runs,
        "failures_detected_mean": 4 * runs["event_recall"].mean(),
        "early_warnings_mean": runs["n_early_warnings"].mean(),
        "alarm_precision_mean": runs["alarm_precision"].mean(),
        "alarm_precision_min": runs["alarm_precision"].min(),
        "alarm_precision_max": runs["alarm_precision"].max(),
        "event_f1_mean": runs["event_f1"].mean(),
        "false_alarms_per_day_mean": runs["false_alarms_per_day"].mean(),
        "false_alarms_per_day_median": runs["false_alarms_per_day"].median() if len(runs) > 1 else np.nan,
        "window_f1_mean": runs["window_f1"].mean(),
        "roc_auc_mean": runs["roc_auc"].mean() if has_auc else np.nan,
    }


def main() -> None:
    w3 = pd.read_csv(RES / "wp3" / "wp3_runs.csv")
    w6 = pd.read_csv(RES / "wp6" / "wp6_runs.csv")
    rnd = pd.read_csv(RES / "wp6" / "wp6_random_baseline.csv")
    phase1 = pd.read_csv(RES / "detector_comparison.csv", index_col=0)["threshold_baseline"]
    main_ = w6[w6["variant"] == "main"]

    rule = pd.DataFrame([phase1]).astype(float)
    rows = [
        _summary("Random alarms (rate of IF-1)", rnd[(rnd["variant"] == "main") & (rnd["config"] == "if_1")],
                 "100 runs (means)"),
        _summary("Threshold rule (phase-1 protocol)", rule, "1 run"),
        _summary("IF-1 (static)", main_[main_["config"] == "if_1"], "5 seeds"),
        _summary("LSTM-AE (static)", w3[w3["detector"] == "lstm_ae"], "5 seeds"),
        _summary("LSTM-AE (rolling)", main_[main_["config"] == "lstm_ae_A"], "5 seeds"),
        _summary("LSTM-AE-1min (rolling)", main_[main_["config"] == "lstm_ae_1min_A"], "5 seeds"),
        _summary("IF-1 AND LSTM-AE (rolling)", w6[w6["variant"] == "IF-1 AND LSTM-AE-A"], "5 seeds"),
    ]
    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))
    print(f"written: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
