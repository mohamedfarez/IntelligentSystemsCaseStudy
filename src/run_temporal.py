"""WP3 experiment: the detector ladder under one protocol.

Ladder (development log, WP3):

1. ``if_1``          Isolation Forest on one window (24 features)
2. ``if_seq``        Isolation Forest on the flattened 2-h sequence
3. ``pca_seq``       PCA reconstruction of the 2-h sequence (8 components)
4. ``lstm_ae``       LSTM autoencoder on the 2-h sequence of window features
5. ``lstm_ae_1min``  LSTM autoencoder on the 2-h sequence of one-minute signals

All detectors are evaluated on the same window ends (those with a complete
2-h history), with the threshold from the validation week, the same
low-pass filter, the same event-level evaluation and a random baseline at
each detector's exceedance rate.

Run::

    python -m src.run_temporal
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config
from src.alarm_logic import AlarmConfig, AlarmRule
from src.detectors import IForestConfig, IsolationForestDetector
from src.evaluation import evaluate_events, lps_onsets, score_metrics
from src.preprocessing import PreparedData, PreprocessConfig, frozen_mask, prepare
from src.random_baseline import run_random_baseline
from src.sequences import (SEQUENCE_SIGNALS, MinuteScaler, feature_sequences, minute_signals,
                           sequence_ends, signal_sequences)
from src.temporal_detectors import LSTMAEConfig, LSTMAutoencoder, SequenceIForest, SequencePCA

logger = logging.getLogger(__name__)

#: Order of the ladder (used for tables and figures).
LADDER: list[str] = ["if_1", "if_seq", "pca_seq", "lstm_ae", "lstm_ae_1min"]

WP3_DIR = config.PHASE2_DIR / "wp3"


@dataclass
class TemporalConfig:
    """Settings of the WP3 experiment (fixed in the development log)."""

    seq_len: int = 12                 # windows per sequence (2 h)
    seq_minutes: int = 120            # minutes per one-minute sequence (2 h)
    stop_days: int = 3                # end of the training period used for early stopping
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
    horizon: str = "2h"
    n_random: int = 100
    detectors: tuple[str, ...] = tuple(LADDER)
    max_epochs: int = 200             # LSTM training budget (fixed in WP3)
    hidden: int = 32                  # LSTM units (fixed in WP3)
    bottleneck: int = 8               # bottleneck size (fixed in WP3)


@dataclass
class TemporalInputs:
    """Data shared by all detectors of the ladder."""

    data: PreparedData
    X_all: pd.DataFrame                       # scaled windows of all periods
    ends: dict[str, pd.DatetimeIndex]         # fit / stop / train / val / test
    feat: dict[str, np.ndarray]               # window-feature sequences per part
    sig: dict[str, np.ndarray] = field(default_factory=dict)   # one-minute sequences per part
    info: dict = field(default_factory=dict)
    raw_features: pd.DataFrame | None = None   # UNscaled selected features, all windows (WP3b refits the scaler)
    minutes_raw: pd.DataFrame | None = None    # UNscaled one-minute signals (WP3b)


def build_inputs(df: pd.DataFrame, pre_cfg: PreprocessConfig | None = None,
                 tcfg: TemporalConfig | None = None, with_signals: bool = True) -> TemporalInputs:
    """Preprocess, find the common window ends and build all sequences."""
    pre_cfg = pre_cfg or PreprocessConfig(select_features=True, extra_features=True)
    tcfg = tcfg or TemporalConfig()
    data = prepare(df, pre_cfg)
    X_all = pd.concat([data.train, data.val, data.test]).sort_index()
    ends = sequence_ends(X_all.index, tcfg.seq_len, pre_cfg.window)

    train_e = ends[ends.isin(data.train.index)]
    stop_start = data.train.index.max() - pd.Timedelta(days=tcfg.stop_days)
    span = (tcfg.seq_len - 1) * pd.Timedelta(pre_cfg.window)
    parts = {
        "train": train_e,
        "fit": train_e[train_e <= stop_start],
        "stop": train_e[(train_e - span) > stop_start],   # no window shared with "fit"
        "val": ends[ends.isin(data.val.index)],
        "test": ends[ends.isin(data.test.index)],
    }
    feat = {k: feature_sequences(X_all, v, tcfg.seq_len) for k, v in parts.items()}
    info = {
        "n_features": X_all.shape[1],
        "features": list(X_all.columns),
        "stop_start": stop_start,
        **{f"n_seq_{k}": len(v) for k, v in parts.items()},
        "n_test_windows_all": len(data.test),
        "n_test_windows_common": len(parts["test"]),
        "n_val_windows_all": len(data.val),
    }

    raw = data.features.loc[X_all.index, list(X_all.columns)].astype("float32")
    sig, minutes_raw = {}, None
    if with_signals:
        clean = df.loc[~frozen_mask(df, data.frozen_segments).to_numpy()]
        minutes_raw = minute_signals(clean, SEQUENCE_SIGNALS)
        scaler = MinuteScaler().fit(minutes_raw, data.train.index.max())
        minutes = scaler.transform(minutes_raw)
        sig = {k: signal_sequences(minutes, v, tcfg.seq_minutes) for k, v in parts.items()}
        info["minutes_missing_share_test"] = float(np.isnan(
            minutes[minutes.index >= config.TRAIN_END].to_numpy()).mean())
    return TemporalInputs(data, X_all, parts, feat, sig, info, raw, minutes_raw)


def evaluate_scores(val_scores: pd.Series, test_scores: pd.Series, lps: pd.Series,
                    horizon: str, window: str) -> dict:
    """Threshold from validation scores, alarms, events and KPIs."""
    rule = AlarmRule(AlarmConfig(window=window)).fit(val_scores)
    alarms = rule.predict(test_scores)
    events, summary = evaluate_events(alarms, horizon, window, lps=lps)
    summary.update(score_metrics(test_scores, horizon))
    summary["threshold"] = rule.threshold_
    summary["exceed_rate"] = float((test_scores > rule.threshold_).mean())
    return {"rule": rule, "alarms": alarms, "events": events, "summary": summary}


def _scores_for(name: str, seed: int, inp: TemporalInputs, max_epochs: int = 200,
                hidden: int = 32, bottleneck: int = 8) -> tuple[pd.Series, pd.Series, object, float]:
    """Fit one detector and return validation / test scores, the model and fit time."""
    e, t0 = inp.ends, time.time()
    if name == "if_1":
        model = IsolationForestDetector(IForestConfig(random_state=seed)).fit(inp.data.train)
        val = model.score(inp.X_all.loc[e["val"]])
        test = model.score(inp.X_all.loc[e["test"]])
        return val, test, model, time.time() - t0
    if name == "if_seq":
        model = SequenceIForest(seed).fit(inp.feat["train"])
        v, t = model.score(inp.feat["val"]), model.score(inp.feat["test"])
    elif name == "pca_seq":
        model = SequencePCA(n_components=8).fit(inp.feat["train"])
        v, t = model.score(inp.feat["val"]), model.score(inp.feat["test"])
    elif name == "lstm_ae":
        model = LSTMAutoencoder(LSTMAEConfig(seed=seed, last_steps=1, max_epochs=max_epochs,
                                             hidden=hidden, bottleneck=bottleneck))
        model.fit(inp.feat["fit"], inp.feat["stop"])
        v, t = model.score(inp.feat["val"]), model.score(inp.feat["test"])
    elif name == "lstm_ae_1min":
        model = LSTMAutoencoder(LSTMAEConfig(seed=seed, last_steps=10, max_epochs=max_epochs,
                                             hidden=hidden, bottleneck=bottleneck))
        model.fit(inp.sig["fit"], inp.sig["stop"])
        v, t = model.score(inp.sig["val"]), model.score(inp.sig["test"])
    else:
        raise KeyError(name)
    return (pd.Series(v, index=e["val"], name="score"), pd.Series(t, index=e["test"], name="score"),
            model, time.time() - t0)


def run_ladder(df: pd.DataFrame, tcfg: TemporalConfig | None = None,
               pre_cfg: PreprocessConfig | None = None, inp: TemporalInputs | None = None,
               verbose: bool = True) -> dict:
    """Run every detector of the ladder with every seed and evaluate it.

    Returns:
        Dict with ``runs`` (one row per detector and seed), ``events``,
        ``random`` (random-baseline mean per detector, main seed),
        ``primary`` (main-seed outputs per detector: scores, alarms, model)
        and ``inputs``.
    """
    tcfg = tcfg or TemporalConfig()
    pre_cfg = pre_cfg or PreprocessConfig(select_features=True, extra_features=True)
    inp = inp or build_inputs(df, pre_cfg, tcfg, with_signals="lstm_ae_1min" in tcfg.detectors)
    lps = lps_onsets(df, tcfg.horizon)
    runs, events, randoms, primary = [], [], [], {}
    for name in tcfg.detectors:
        seeds = (tcfg.seeds[0],) if name == "pca_seq" else tcfg.seeds   # PCA has no randomness
        for seed in seeds:
            val, test, model, secs = _scores_for(name, seed, inp, tcfg.max_epochs)
            res = evaluate_scores(val, test, lps, tcfg.horizon, pre_cfg.window)
            row = {"detector": name, "seed": seed, "fit_seconds": secs, **res["summary"]}
            if isinstance(model, LSTMAutoencoder):
                row.update(best_epoch=model.history.best_epoch, epochs=len(model.history.stop_loss),
                           n_parameters=model.n_parameters())
            runs.append(row)
            ev = res["events"].copy()
            ev.insert(0, "seed", seed)
            ev.insert(0, "detector", name)
            events.append(ev)
            if verbose:
                s = res["summary"]
                print(f"{name:13s} seed {seed}: {s['n_detected']}/{s['n_failures']} detected, "
                      f"{s['n_early_warnings']} early, FA/day {s['false_alarms_per_day']:.3f}, "
                      f"PR-AUC {s['pr_auc']:.3f}  ({secs:.0f} s)")
            if seed == tcfg.seeds[0]:
                primary[name] = {"val_scores": val, "test_scores": test, "model": model, **res}
                rb = run_random_baseline(inp.ends["test"], res["summary"]["exceed_rate"], tcfg.horizon,
                                         tcfg.n_random, config.RANDOM_SEED, AlarmConfig(window=pre_cfg.window))
                randoms.append({"detector": name, "exceed_rate": res["summary"]["exceed_rate"],
                                **rb.mean(numeric_only=True).to_dict(),
                                "share_runs_4of4": float((rb["n_detected"] == rb["n_failures"]).mean())})
    return {"runs": pd.DataFrame(runs), "events": pd.concat(events, ignore_index=True),
            "random": pd.DataFrame(randoms), "primary": primary, "inputs": inp}


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Main-seed value and mean / standard deviation over seeds per detector."""
    cols = ["n_detected", "n_early_warnings", "median_lead_time_min", "n_false_alarm_episodes",
            "false_alarms_per_day", "window_precision", "window_recall", "window_f1",
            "roc_auc", "pr_auc"]
    main_seed = runs.groupby("detector")["seed"].transform("min")
    main = runs[runs["seed"] == main_seed].set_index("detector")[cols]
    agg = runs.groupby("detector")[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    out = main.join(agg)
    out.insert(0, "n_seeds", runs.groupby("detector")["seed"].nunique())
    order = [d for d in LADDER if d in out.index]
    return out.loc[order]


def main() -> None:
    """Command-line entry point: run the ladder and save the tables to results/phase2/wp3."""
    from src.data_loading import load_metropt3

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    out = run_ladder(load_metropt3())
    WP3_DIR.mkdir(parents=True, exist_ok=True)
    out["runs"].to_csv(WP3_DIR / "wp3_runs.csv", index=False)
    out["events"].to_csv(WP3_DIR / "wp3_events.csv", index=False)
    out["random"].to_csv(WP3_DIR / "wp3_random_baseline.csv", index=False)
    summarise(out["runs"]).to_csv(WP3_DIR / "wp3_ladder.csv")
    print(summarise(out["runs"]).round(3).to_string())


if __name__ == "__main__":
    main()
