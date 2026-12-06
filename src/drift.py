"""WP3b: adaptation to drift — rolling threshold and weekly retraining.

Design fixed in the development log (WP3b) before any run:

* **static** — model and threshold from February (the WP3 result);
* **A** — February model, threshold recomputed every 7 days from the scores
  of the last 7 days;
* **B** — every 7 days the scaler and model are refitted on the 3 weeks
  before the last 7 days, and the threshold is computed from the last 7
  days with the new model (the February design, repeated weekly).

At an update at time ``u``, windows of reported failures that ended before
``u`` are excluded (what maintenance knows at ``u``); nothing about current
or future failures is used. A model or threshold set at ``u`` scores the
windows ending after ``u`` until the next update.

Window ends are used as time stamps throughout: "data up to ``u``" means
windows ending at or before ``u``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config
from src.alarm_logic import AlarmConfig, iqr_threshold, low_pass
from src.detectors import IForestConfig, IsolationForestDetector
from src.evaluation import evaluate_events, score_metrics
from src.random_baseline import run_random_baseline
from src.run_temporal import LADDER, TemporalConfig, TemporalInputs, _scores_for
from src.sequences import MinuteScaler, feature_sequences, sequence_ends, signal_sequences
from src.temporal_detectors import LSTMAEConfig, LSTMAutoencoder, SequenceIForest, SequencePCA

VARIANTS: list[str] = ["static", "A", "B"]


@dataclass
class DriftConfig:
    """Schedule and data rules of WP3b."""

    update_every: str = "7D"
    threshold_days: int = 7
    fit_days: int = 21
    stop_days: int = 3                     # end of the fitting weeks, LSTM early stopping
    min_threshold_windows: int = 288       # 2 days of 10-min windows
    min_fit_windows: int = 1008            # 7 days of 10-min windows
    first_update: pd.Timestamp = config.TRAIN_END + pd.Timedelta("7D")
    horizon: str = "2h"                    # margin before a reported failure that is excluded


def update_times(last: pd.Timestamp, cfg: DriftConfig | None = None) -> pd.DatetimeIndex:
    """Update times from ``cfg.first_update`` every ``cfg.update_every``, before ``last``."""
    cfg = cfg or DriftConfig()
    times = pd.date_range(cfg.first_update, last, freq=cfg.update_every)
    return times[times < last]


def known_failure_mask(index: pd.DatetimeIndex, at: pd.Timestamp, horizon: str = "2h",
                       periods: pd.DataFrame = config.FAILURE_PERIODS) -> np.ndarray:
    """Windows in ``[start - horizon, end]`` of failures that ENDED before ``at``."""
    h = pd.Timedelta(horizon)
    mask = np.zeros(len(index), dtype=bool)
    for start, end in zip(periods["start"], periods["end"]):
        if end < at:
            mask |= (index >= start - h) & (index <= end)
    return mask


def sequence_touches(window_mask: pd.Series, ends: pd.DatetimeIndex, seq_len: int) -> np.ndarray:
    """True for sequence ends whose ``seq_len`` windows contain a masked window."""
    hit = window_mask.astype(int).rolling(seq_len, min_periods=1).max().astype(bool)
    return hit.reindex(ends).to_numpy()


def _between(index: pd.DatetimeIndex, lo: pd.Timestamp, hi: pd.Timestamp) -> np.ndarray:
    """``lo < index <= hi``."""
    return (index > lo) & (index <= hi)


def rolling_thresholds(test_scores: pd.Series, window_index: pd.DatetimeIndex, thr0: float,
                       seq_len: int = 12, dcfg: DriftConfig | None = None, k: float = 3.0,
                       periods: pd.DataFrame = config.FAILURE_PERIODS) -> tuple[pd.Series, list[dict]]:
    """Variant A: threshold recomputed at every update from the last ``threshold_days``.

    Args:
        test_scores: Scores of the fixed (February) model on the common test window ends.
        window_index: All window ends (to locate windows of reported failures).
        thr0: February threshold, used until the first applied update.
        seq_len: Windows per sequence (a sequence touching a known failure is excluded).
        dcfg: Schedule and data rules.
        k: IQR factor of the threshold (3 in the main configuration).
        periods: Reported failures (other than MetroPT-3's only in simulations).

    Returns:
        ``(thresholds, rows)``: threshold valid for every test window, and one
        dict per update (applied, number of windows, threshold).
    """
    dcfg = dcfg or DriftConfig()
    test_e = test_scores.index
    window = pd.Timedelta("10min")
    updates = update_times(test_e.max(), dcfg)
    thr = pd.Series(thr0, index=test_e, dtype="float64")
    current, rows = thr0, []
    for i, u in enumerate(updates):   # not "k": that name is the IQR factor
        nxt = updates[i + 1] if i + 1 < len(updates) else test_e.max() + window
        known = pd.Series(known_failure_mask(window_index, u, dcfg.horizon, periods), index=window_index)
        sel = _between(test_e, u - pd.Timedelta(days=dcfg.threshold_days), u) & \
            ~sequence_touches(known, test_e, seq_len)
        applied = int(sel.sum()) >= dcfg.min_threshold_windows
        if applied:
            current = iqr_threshold(test_scores[sel], k)
        thr[_between(test_e, u, nxt)] = current
        rows.append({"update": u, "A_applied": applied, "A_n_threshold": int(sel.sum()), "A_threshold": current})
    return thr, rows


@dataclass
class _Scorer:
    """A fitted model together with the scaled inputs it expects."""

    name: str
    model: object
    Xs: pd.DataFrame                 # scaled window features, all windows
    minutes: pd.DataFrame | None     # scaled one-minute signals (lstm_ae_1min)
    seq_len: int
    seq_minutes: int

    def __call__(self, ends: pd.DatetimeIndex) -> np.ndarray:
        if len(ends) == 0:
            return np.empty(0)
        if self.name == "if_1":
            return self.model.score(self.Xs.loc[ends]).to_numpy()
        if self.name == "lstm_ae_1min":
            return self.model.score(signal_sequences(self.minutes, ends, self.seq_minutes))
        return self.model.score(feature_sequences(self.Xs, ends, self.seq_len))


def _fit_model(name: str, seed: int, Xs: pd.DataFrame, minutes: pd.DataFrame | None,
               fit_rows: pd.DatetimeIndex, fit_e: pd.DatetimeIndex, stop_e: pd.DatetimeIndex,
               tcfg: TemporalConfig):
    """Fit one detector on the given (already scaled) data."""
    if name == "if_1":
        return IsolationForestDetector(IForestConfig(random_state=seed)).fit(Xs.loc[fit_rows])
    all_e = fit_e.union(stop_e)
    if name == "if_seq":
        return SequenceIForest(seed).fit(feature_sequences(Xs, all_e, tcfg.seq_len))
    if name == "pca_seq":
        return SequencePCA(n_components=8).fit(feature_sequences(Xs, all_e, tcfg.seq_len))
    if name == "lstm_ae":
        m = LSTMAutoencoder(LSTMAEConfig(seed=seed, last_steps=1, max_epochs=tcfg.max_epochs))
        return m.fit(feature_sequences(Xs, fit_e, tcfg.seq_len), feature_sequences(Xs, stop_e, tcfg.seq_len))
    if name == "lstm_ae_1min":
        m = LSTMAutoencoder(LSTMAEConfig(seed=seed, last_steps=10, max_epochs=tcfg.max_epochs))
        return m.fit(signal_sequences(minutes, fit_e, tcfg.seq_minutes),
                     signal_sequences(minutes, stop_e, tcfg.seq_minutes))
    raise KeyError(name)


def run_detector(name: str, seed: int, inp: TemporalInputs, tcfg: TemporalConfig | None = None,
                 dcfg: DriftConfig | None = None, verbose: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores and thresholds of the three variants for one detector and seed.

    Returns:
        ``(series, updates)``: ``series`` is indexed by the common test window
        ends with columns ``score_<variant>`` and ``thr_<variant>``;
        ``updates`` has one row per update time and variant B / A details.
    """
    tcfg = tcfg or TemporalConfig()
    dcfg = dcfg or DriftConfig()
    window = pd.Timedelta("10min")
    span = (tcfg.seq_len - 1) * window
    test_e = inp.ends["test"]
    all_e = sequence_ends(inp.X_all.index, tcfg.seq_len, "10min")

    # --- static model (identical to WP3) -----------------------------------
    val_s, test_s, model, _ = _scores_for(name, seed, inp, tcfg.max_epochs)
    thr0 = iqr_threshold(val_s, AlarmConfig().iqr_factor)
    out = pd.DataFrame(index=test_e)
    out["score_static"] = test_s.to_numpy()
    out["thr_static"] = thr0

    # --- variant A: February model, weekly threshold ------------------------
    thr_a, rows = rolling_thresholds(test_s, inp.X_all.index, thr0, tcfg.seq_len, dcfg)
    out["score_A"] = out["score_static"]
    out["thr_A"] = thr_a.to_numpy()
    updates = update_times(test_e.max(), dcfg)

    # --- variant B: weekly refit of scaler, model and threshold -------------
    raw, mraw = inp.raw_features, inp.minutes_raw
    static_minutes = None
    if name == "lstm_ae_1min":
        static_minutes = MinuteScaler().fit(mraw, inp.data.train.index.max()).transform(mraw)
    scorer = _Scorer(name, model, inp.X_all, static_minutes, tcfg.seq_len, tcfg.seq_minutes)
    thr_b, score_b = pd.Series(thr0, index=test_e), pd.Series(test_s.to_numpy(), index=test_e)
    current_thr = thr0
    for k, u in enumerate(updates):
        t0 = time.time()
        nxt = updates[k + 1] if k + 1 < len(updates) else test_e.max() + window
        fit_lo = u - pd.Timedelta(days=dcfg.threshold_days + dcfg.fit_days)
        fit_hi = u - pd.Timedelta(days=dcfg.threshold_days)
        known = pd.Series(known_failure_mask(raw.index, u, dcfg.horizon), index=raw.index)
        fit_rows = raw.index[_between(raw.index, fit_lo, fit_hi) & ~known.to_numpy()]
        touch = sequence_touches(known, all_e, tcfg.seq_len)
        fit_seq = all_e[_between(all_e, fit_lo, fit_hi) & ~touch]
        thr_seq = all_e[_between(all_e, fit_hi, u) & ~touch]
        n_fit = len(fit_rows) if name == "if_1" else len(fit_seq)
        stop_start = fit_hi - pd.Timedelta(days=dcfg.stop_days)
        fit_e = fit_seq[fit_seq <= stop_start]
        stop_e = fit_seq[(fit_seq - span) > stop_start]
        applied = n_fit >= dcfg.min_fit_windows and len(thr_seq) >= dcfg.min_threshold_windows
        if name.startswith("lstm"):   # technical: early stopping needs at least one sequence
            applied = applied and len(stop_e) > 0 and len(fit_e) > 0
        info = {"B_applied": applied, "B_n_fit": n_fit, "B_n_threshold": len(thr_seq)}
        if applied:
            sc = StandardScaler().fit(raw.loc[fit_rows].to_numpy())
            Xs = pd.DataFrame(sc.transform(raw.to_numpy()), index=raw.index,
                              columns=raw.columns).astype("float32")
            minutes = None
            if name == "lstm_ae_1min":
                mk = pd.Series(known_failure_mask(mraw.index + pd.Timedelta("1min"), u, dcfg.horizon),
                               index=mraw.index)
                mfit = mraw[_between(mraw.index + pd.Timedelta("1min"), fit_lo, fit_hi) & ~mk.to_numpy()]
                minutes = MinuteScaler().fit(mfit, fit_hi).transform(mraw)
            m = _fit_model(name, seed, Xs, minutes, fit_rows, fit_e, stop_e, tcfg)
            scorer = _Scorer(name, m, Xs, minutes, tcfg.seq_len, tcfg.seq_minutes)
            current_thr = iqr_threshold(pd.Series(scorer(thr_seq)), AlarmConfig().iqr_factor)
            if isinstance(m, LSTMAutoencoder):
                info.update(B_best_epoch=m.history.best_epoch, B_epochs=len(m.history.stop_loss))
        period = test_e[_between(test_e, u, nxt)]
        score_b[period] = scorer(period)
        thr_b[period] = current_thr
        info.update(B_threshold=current_thr, B_seconds=time.time() - t0)
        rows[k].update(info)
        if verbose:
            print(f"  {name} seed {seed} update {u:%d %b}: B {'refit' if applied else 'kept'}"
                  f" (fit {n_fit}, thr {len(thr_seq)}) {time.time() - t0:.0f} s")
    out["score_B"] = score_b.to_numpy()
    out["thr_B"] = thr_b.to_numpy()
    upd = pd.DataFrame(rows)
    upd.insert(0, "seed", seed)
    upd.insert(0, "detector", name)
    return out, upd


def evaluate_variant(scores: pd.Series, thr: pd.Series, lps: pd.Series, horizon: str = "2h",
                     window: str = "10min") -> dict:
    """Alarms from a time-varying threshold, then the unchanged filter and evaluation."""
    cfg = AlarmConfig(window=window)
    exceed = scores > thr
    alarms = (low_pass(exceed, cfg.alpha, cfg.window) > cfg.level).rename("alarm")
    events, summary = evaluate_events(alarms, horizon, window, lps=lps)
    summary.update(score_metrics(scores, horizon))
    summary["exceed_rate"] = float(exceed.mean())
    return {"alarms": alarms, "events": events, "summary": summary}


def run_drift(inp: TemporalInputs, lps: pd.Series, tcfg: TemporalConfig | None = None,
              dcfg: DriftConfig | None = None, cache_dir: Path | None = None,
              verbose: bool = True) -> dict:
    """All detectors x seeds x variants. Per (detector, seed) results are cached
    in ``cache_dir`` so an interrupted run can continue where it stopped."""
    tcfg = tcfg or TemporalConfig()
    dcfg = dcfg or DriftConfig()
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    runs, events, updates, randoms, series = [], [], [], [], {}
    for name in tcfg.detectors:
        seeds = (tcfg.seeds[0],) if name == "pca_seq" else tcfg.seeds
        for seed in seeds:
            t0 = time.time()
            f_ser = Path(cache_dir) / f"{name}_{seed}_series.csv.gz" if cache_dir else None
            f_upd = Path(cache_dir) / f"{name}_{seed}_updates.csv" if cache_dir else None
            if f_ser is not None and f_ser.exists() and f_upd.exists():
                ser = pd.read_csv(f_ser, index_col=0, parse_dates=True)
                upd = pd.read_csv(f_upd, parse_dates=["update"])
                cached = True
            else:
                ser, upd = run_detector(name, seed, inp, tcfg, dcfg)
                cached = False
                if f_ser is not None:
                    ser.to_csv(f_ser)
                    upd.to_csv(f_upd, index=False)
            updates.append(upd)
            if seed == tcfg.seeds[0]:
                series[name] = ser
            for v in VARIANTS:
                res = evaluate_variant(ser[f"score_{v}"], ser[f"thr_{v}"], lps, tcfg.horizon)
                runs.append({"detector": name, "variant": v, "seed": seed, **res["summary"]})
                ev = res["events"].copy()
                ev.insert(0, "seed", seed)
                ev.insert(0, "variant", v)
                ev.insert(0, "detector", name)
                events.append(ev)
                if seed == tcfg.seeds[0]:
                    rb = run_random_baseline(ser.index, res["summary"]["exceed_rate"], tcfg.horizon,
                                             tcfg.n_random, config.RANDOM_SEED, AlarmConfig())
                    randoms.append({"detector": name, "variant": v,
                                    "exceed_rate": res["summary"]["exceed_rate"],
                                    **rb.mean(numeric_only=True).to_dict(),
                                    "share_runs_4of4": float((rb["n_detected"] == rb["n_failures"]).mean())})
            if verbose:
                r = {x["variant"]: x for x in runs[-3:]}
                print(f"{name:13s} seed {seed}: FA/day static {r['static']['false_alarms_per_day']:.3f} | "
                      f"A {r['A']['false_alarms_per_day']:.3f} | B {r['B']['false_alarms_per_day']:.3f}  "
                      f"detected {r['static']['n_detected']}/{r['A']['n_detected']}/{r['B']['n_detected']}  "
                      f"({'cached' if cached else f'{time.time() - t0:.0f} s'})")
    return {"runs": pd.DataFrame(runs), "events": pd.concat(events, ignore_index=True),
            "updates": pd.concat(updates, ignore_index=True), "random": pd.DataFrame(randoms),
            "series": series}


def summarise_drift(runs: pd.DataFrame) -> pd.DataFrame:
    """Main-seed values and mean over seeds per detector and variant."""
    cols = ["n_detected", "n_early_warnings", "median_lead_time_min", "n_false_alarm_episodes",
            "false_alarms_per_day", "exceed_rate", "window_precision", "window_recall", "window_f1",
            "roc_auc", "pr_auc"]
    main_seed = runs.groupby("detector")["seed"].transform("min")
    main = runs[runs["seed"] == main_seed].set_index(["detector", "variant"])[cols]
    agg = runs.groupby(["detector", "variant"])[["false_alarms_per_day", "n_early_warnings",
                                                 "window_f1", "pr_auc"]].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    out = main.join(agg)
    order = [(d, v) for d in LADDER for v in VARIANTS if (d, v) in out.index]
    return out.loc[order]
