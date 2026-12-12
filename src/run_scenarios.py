"""WP5 runner: simulated scenarios with known truth and pre-registered criteria.

For every scenario of :data:`src.synthetic.SCENARIOS` the three detectors are
run with their main settings and the observed outcome is compared with the
criterion fixed in the development log (WP5).

Run::

    python -m src.run_scenarios
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.alarm_logic import AlarmConfig, AlarmRule, iqr_threshold, low_pass
from src.data_loading import find_flatlines
from src.detectors import IForestConfig, IsolationForestDetector
from src.drift import DriftConfig, rolling_thresholds
from src.evaluation import alarm_episodes, evaluate_events, score_metrics
from src.preprocessing import PreprocessConfig
from src.run_temporal import TemporalConfig, build_inputs
from src.synthetic import SCENARIOS, Scenario, SimConfig, lps_onset, simulate
from src.temporal_detectors import LSTMAEConfig, LSTMAutoencoder
from src.threshold_baseline import BaselineConfig, ThresholdBaseline
from src.threshold_baseline import window_features as baseline_features

MAIN_PRE = PreprocessConfig(select_features=True, extra_features=True)
DETECTORS = ["baseline", "if_1", "lstm_ae_static", "lstm_ae_A"]
HORIZON, WINDOW = "2h", "10min"
WP5_DIR = config.PHASE2_DIR / "wp5"


def _filtered(exceed: pd.Series) -> pd.Series:
    a = AlarmConfig()
    return (low_pass(exceed, a.alpha, a.window) > a.level).rename("alarm")


def detector_alarms(df: pd.DataFrame, sc: Scenario, lstm: LSTMAutoencoder | None, tcfg: TemporalConfig,
                    pre: PreprocessConfig = MAIN_PRE) -> tuple[dict[str, pd.Series], dict, LSTMAutoencoder]:
    """Alarms of every detector for one simulated data set.

    The LSTM autoencoder is trained once (first call) and reused, because the
    training period is identical in all scenarios; this is checked.
    """
    out, info = {}, {}
    # threshold-rule baseline
    feats = baseline_features(df, WINDOW)
    base = ThresholdBaseline(BaselineConfig()).fit(feats[feats.index <= config.TRAIN_END])
    out["baseline"] = base.predict(feats[feats.index > config.TRAIN_END])

    inp = build_inputs(df, pre, tcfg, with_signals=False)
    e, X = inp.ends, inp.X_all
    info.update(features=list(X.columns), ends=e, n_frozen_segments=len(inp.data.frozen_segments),
                frozen_segments=inp.data.frozen_segments)
    det = IsolationForestDetector(IForestConfig(random_state=tcfg.seeds[0])).fit(inp.data.train)
    if_val, if_test = det.score(X.loc[e["val"]]), det.score(X.loc[e["test"]])
    if_rule = AlarmRule(AlarmConfig()).fit(if_val)
    out["if_1"] = if_rule.predict(if_test)

    if lstm is None:
        lstm = LSTMAutoencoder(LSTMAEConfig(seed=tcfg.seeds[0], max_epochs=tcfg.max_epochs))
        lstm.fit(inp.feat["fit"], inp.feat["stop"])
        lstm.train_reference_ = inp.feat["train"].copy()
        lstm.columns_ = list(X.columns)
    else:
        if lstm.columns_ != list(X.columns) or not np.array_equal(lstm.train_reference_, inp.feat["train"]):
            raise RuntimeError(f"{sc.key}: training data differ from the reference scenario")
    val = pd.Series(lstm.score(inp.feat["val"]), index=e["val"])
    test = pd.Series(lstm.score(inp.feat["test"]), index=e["test"])
    thr0 = iqr_threshold(val, AlarmConfig().iqr_factor)
    out["lstm_ae_static"] = _filtered(test > thr0)
    thr, _ = rolling_thresholds(test, X.index, thr0, tcfg.seq_len, DriftConfig(), periods=sc.failure)
    out["lstm_ae_A"] = _filtered(test > thr)
    info["scores"] = {"if_1": if_test, "if_thr": if_rule.threshold_, "if_val_max": float(if_val.max()),
                      "lstm_ae": test, "lstm_thr_static": thr0, "lstm_thr_A": thr}
    return out, info, lstm


def _starts_in(alarms: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp) -> int:
    eps = alarm_episodes(alarms, WINDOW)
    return int(((eps["start"] >= lo) & (eps["start"] <= hi)).sum())


def run_all(sim: SimConfig | None = None, tcfg: TemporalConfig | None = None, verbose: bool = True) -> dict:
    """Run all scenarios; return per-detector results, the criteria table and the data for figures."""
    sim = sim or SimConfig()
    tcfg = tcfg or TemporalConfig()
    lstm, rows, crit, store = None, [], [], {}
    for sc in SCENARIOS:
        df = simulate(sc, sim)
        alarms, info, lstm = detector_alarms(df, sc, lstm, tcfg)
        periods = sc.failure
        onset_lps = lps_onset(df, pd.Timestamp(sc.leak[0])) if sc.leak else None
        res = {}
        for name in DETECTORS:
            events, s = evaluate_events(alarms[name], HORIZON, WINDOW, periods=periods)
            first = events["first_alarm"].iloc[0] if len(events) and bool(events["detected"].iloc[0]) else pd.NaT
            row = {"scenario": sc.key, "title": sc.title, "detector": name,
                   "detected": bool(len(events) and events["detected"].iloc[0]),
                   "first_alarm": first,
                   "minutes_after_onset": ((first - pd.Timestamp(sc.leak[0])) / pd.Timedelta("1min")
                                           if sc.leak and pd.notna(first) else np.nan),
                   "lps_onset": onset_lps,
                   "lead_vs_lps_min": ((onset_lps - first) / pd.Timedelta("1min")
                                       if onset_lps is not None and pd.notna(first) else np.nan),
                   "n_alarm_episodes": s["n_alarm_episodes"],
                   "n_false_alarm_episodes": s["n_false_alarm_episodes"],
                   "false_alarms_per_day": s["false_alarms_per_day"],
                   "observed_test_days": s["observed_test_days"],
                   "alarm_share": float(alarms[name].mean())}
            # descriptive, threshold-free: does the score rank the leak windows highest?
            key = {"if_1": "if_1", "lstm_ae_static": "lstm_ae"}.get(name)
            if key and sc.leak:
                m = score_metrics(info["scores"][key], HORIZON, periods)
                row.update(roc_auc=m["roc_auc"], pr_auc=m["pr_auc"])
            if name == "if_1":
                row.update(threshold=info["scores"]["if_thr"], max_test_score=float(info["scores"]["if_1"].max()))
            if name == "lstm_ae_static":
                row.update(threshold=info["scores"]["lstm_thr_static"],
                           max_test_score=float(info["scores"]["lstm_ae"].max()))
            rows.append(row)
            res[name] = row
        store[sc.key] = {"df": df, "alarms": alarms, "info": info}

        # ---- pre-registered criteria -------------------------------------
        def add(detector, observed, passed):
            crit.append({"scenario": sc.key, "title": sc.title, "criterion": sc.criterion,
                         "detector": detector, "observed": observed,
                         "passed": (None if passed is None else bool(passed))})

        if sc.key == "S0":
            for name in DETECTORS:
                fa = res[name]["false_alarms_per_day"]
                add(name, f"{fa:.3f} false-alarm episodes per day ({res[name]['n_false_alarm_episodes']})", fa <= 0.1)
        elif sc.key == "S1":
            s0 = {r["detector"]: r["n_false_alarm_episodes"] for r in rows if r["scenario"] == "S0"}
            for name in DETECTORS:
                m, nf = res[name]["minutes_after_onset"], res[name]["n_false_alarm_episodes"]
                ok = res[name]["detected"] and m <= 30 and nf <= s0[name]
                txt = f"alarm {m:.0f} min after onset" if res[name]["detected"] else "not detected"
                add(name, f"{txt}; {nf} false alarms (S0: {s0[name]})", ok)
        elif sc.key == "S2":
            for name in DETECTORS:
                lead = res[name]["lead_vs_lps_min"]
                txt = (f"alarm {lead:.0f} min before LPS ({res[name]['minutes_after_onset'] / 60:.1f} h after leak start)"
                       if res[name]["detected"] else "not detected")
                add(name, txt, None if name == "baseline" else (res[name]["detected"] and lead > 0))
        elif sc.key == "S3":
            a, b = res["lstm_ae_static"]["n_false_alarm_episodes"], res["lstm_ae_A"]["n_false_alarm_episodes"]
            sa, sb = res["lstm_ae_static"]["alarm_share"], res["lstm_ae_A"]["alarm_share"]
            add("lstm_ae", f"false-alarm episodes: static {a}, rolling {b} "
                           f"(share of windows in alarm: static {sa:.1%}, rolling {sb:.1%})", b < a)
            for name in ["baseline", "if_1"]:
                add(name, f"{res[name]['n_false_alarm_episodes']} false-alarm episodes (descriptive)", None)
        elif sc.key == "S4":
            f0, f1 = (pd.Timestamp(t) for t in sc.frozen)
            seg = info["frozen_segments"]
            step = config.SAMPLING_INTERVAL
            found = (len(seg) == 1 and abs(seg["start"].iloc[0] - f0) <= step
                     and abs(seg["end"].iloc[0] - (f1 - step)) <= step)
            add("preprocessing", f"{len(seg)} segment(s) found: "
                + "; ".join(f"{a:%d %b %H:%M:%S} - {b:%d %b %H:%M:%S}" for a, b in zip(seg["start"], seg["end"])), found)
            for name in ["if_1", "lstm_ae_static", "lstm_ae_A"]:
                n = _starts_in(alarms[name], f0, f1 + pd.Timedelta("2h"))
                add(name, f"{n} alarm(s) starting inside or within 2 h after the segment", n == 0)
            # descriptive: without removal
            raw_alarms, _, _ = detector_alarms(df, sc, lstm, tcfg, pre=PreprocessConfig(
                select_features=True, extra_features=True, mask_frozen=False))
            for name in ["if_1", "lstm_ae_static", "lstm_ae_A"]:
                n = _starts_in(raw_alarms[name], f0, f1 + pd.Timedelta("2h"))
                add(name + " (no removal)", f"{n} alarm(s) starting inside or within 2 h after the segment (descriptive)", None)
        elif sc.key == "S5":
            g0, g1 = (pd.Timestamp(t) for t in sc.gap)
            ends = info["ends"]["test"]
            span = tcfg.seq_len * pd.Timedelta(WINDOW)
            spanning = int((((ends - span) < g0) & (ends > g1)).sum())   # starts before, ends after the gap
            add("sequences", f"{spanning} sequence(s) spanning the gap", spanning == 0)
            for name in DETECTORS:
                n = _starts_in(alarms[name], g1, g1 + pd.Timedelta("2h"))
                add(name, f"{n} alarm(s) starting within 2 h after the gap", n == 0)
        elif sc.key == "S6":
            for name in DETECTORS:
                txt = (f"alarm {res[name]['minutes_after_onset'] / 60:.1f} h after leak start"
                       if res[name]["detected"] else "no alarm")
                add(name, f"{txt}; {res[name]['n_false_alarm_episodes']} false alarms (descriptive)", None)
        if verbose:
            print(sc.key, sc.title, "done")
    return {"results": pd.DataFrame(rows), "criteria": pd.DataFrame(crit), "store": store, "lstm": lstm}


def main() -> None:
    """Run the scenarios and save the tables to results/phase2/wp5."""
    out = run_all()
    WP5_DIR.mkdir(parents=True, exist_ok=True)
    out["results"].to_csv(WP5_DIR / "wp5_scenario_results.csv", index=False)
    out["criteria"].to_csv(WP5_DIR / "wp5_criteria.csv", index=False)
    c = out["criteria"]
    print(c[["scenario", "detector", "observed", "passed"]].to_string(index=False))
    tested = c["passed"].notna()
    print(f"\n{int(c.loc[tested, 'passed'].sum())} of {int(tested.sum())} criteria passed")


if __name__ == "__main__":
    main()
