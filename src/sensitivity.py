"""WP6: sensitivity analyses.

Each variant changes ONE setting of a main configuration (development log,
WP6). Scores are computed once per (input, model settings, seed) and reused
by all variants that only change the alarm logic or the evaluation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

from src import config
from src.alarm_logic import AlarmConfig, iqr_threshold, low_pass
from src.drift import DriftConfig, rolling_thresholds
from src.evaluation import evaluate_events, lps_onsets, score_metrics
from src.preprocessing import PreprocessConfig
from src.random_baseline import run_random_baseline
from src.run_temporal import TemporalConfig, TemporalInputs, _scores_for, build_inputs

MAIN_PRE = PreprocessConfig(select_features=True, extra_features=True)

#: Detector behind each configuration and whether its threshold is rolling (variant A).
CONFIG_DETECTOR: dict[str, tuple[str, bool]] = {
    "if_1": ("if_1", False),
    "lstm_ae_A": ("lstm_ae", True),
    "lstm_ae_1min_A": ("lstm_ae_1min", True),
}


@dataclass
class Variant:
    """One sensitivity variant (one changed setting)."""

    name: str
    part: str
    configs: tuple[str, ...]
    pre: PreprocessConfig = field(default_factory=lambda: MAIN_PRE)
    seq_len: int = 12
    hidden: int = 32
    bottleneck: int = 8
    k: float = 3.0
    alpha: float = 0.3
    horizon: str = "2h"
    combine: str | None = None        # "and" / "or" (part 4)
    posthoc: bool = False

    def input_key(self) -> tuple:
        p = self.pre
        return (p.mask_frozen, p.rate_features, tuple(p.force_features), self.seq_len)


def variants() -> list[Variant]:
    """All variants of the pre-registered design."""
    both = ("if_1", "lstm_ae_A")
    three = ("if_1", "lstm_ae_A", "lstm_ae_1min_A")
    v = [Variant("main", "main", three)]
    v += [Variant("k=2", "1 alarm logic", three, k=2.0), Variant("k=4", "1 alarm logic", three, k=4.0),
          Variant("alpha=0.2", "1 alarm logic", three, alpha=0.2),
          Variant("alpha=0.5", "1 alarm logic", three, alpha=0.5),
          Variant("horizon=1h", "1 evaluation", three, horizon="1h"),
          Variant("horizon=4h", "1 evaluation", three, horizon="4h")]
    v += [Variant("+uninterrupted load", "2 inputs", both, posthoc=True,
                  pre=replace(MAIN_PRE, force_features=("load_run_max_min", "Motor_current_min"))),
          Variant("+physics rates", "2 inputs", both, pre=replace(MAIN_PRE, rate_features=True)),
          Variant("frozen kept", "2 inputs", both, pre=replace(MAIN_PRE, mask_frozen=False))]
    v += [Variant("seq=6", "3 LSTM", ("lstm_ae_A",), seq_len=6),
          Variant("seq=24", "3 LSTM", ("lstm_ae_A",), seq_len=24),
          Variant("size 16/4", "3 LSTM", ("lstm_ae_A",), hidden=16, bottleneck=4),
          Variant("size 64/16", "3 LSTM", ("lstm_ae_A",), hidden=64, bottleneck=16)]
    v += [Variant("IF-1 AND LSTM-AE-A", "4 combination", ("if_1+lstm_ae_A",), combine="and"),
          Variant("IF-1 OR LSTM-AE-A", "4 combination", ("if_1+lstm_ae_A",), combine="or")]
    return v


def _scores(cfg: str, seed: int, inp: TemporalInputs, var: Variant, tcfg: TemporalConfig,
            cache: dict, cache_dir: Path | None) -> tuple[pd.Series, pd.Series]:
    """Validation and test scores, computed once per input / model settings / seed."""
    det, _ = CONFIG_DETECTOR[cfg]
    model_key = (det,) if det == "if_1" else (det, var.hidden, var.bottleneck, tcfg.max_epochs)
    key = (var.input_key(), model_key, seed)
    if key in cache:
        return cache[key]
    fname = None
    if cache_dir is not None:
        fname = Path(cache_dir) / ("_".join(map(str, [*var.input_key(), *model_key, seed]))
                                   .replace("(", "").replace(")", "").replace(",", "").replace(" ", "")
                                   .replace("'", "") + ".csv.gz")
        if fname.exists():
            d = pd.read_csv(fname, index_col=0, parse_dates=True)
            out = (d.loc[d["part"] == "val", "score"], d.loc[d["part"] == "test", "score"])
            cache[key] = out
            return out
    val, test, _, _ = _scores_for(det, seed, inp, tcfg.max_epochs, var.hidden, var.bottleneck)
    if fname is not None:
        pd.concat([val.to_frame("score").assign(part="val"),
                   test.to_frame("score").assign(part="test")]).to_csv(fname)
    cache[key] = (val, test)
    return val, test


def _exceed(cfg: str, val: pd.Series, test: pd.Series, inp: TemporalInputs, var: Variant,
            dcfg: DriftConfig) -> pd.Series:
    """Boolean exceedance of the (static or rolling) threshold."""
    _, rolling = CONFIG_DETECTOR[cfg]
    thr0 = iqr_threshold(val, var.k)
    if rolling:
        thr, _ = rolling_thresholds(test, inp.X_all.index, thr0, var.seq_len, dcfg, var.k)
        return test > thr
    return test > thr0


def _evaluate(exceed: pd.Series, scores: pd.Series | None, var: Variant,
              lps: pd.Series) -> tuple[pd.DataFrame, dict]:
    a = AlarmConfig(alpha=var.alpha)
    alarms = low_pass(exceed, a.alpha, a.window) > a.level
    events, summary = evaluate_events(alarms, var.horizon, a.window, lps=lps)
    if scores is not None:
        summary.update(score_metrics(scores, var.horizon))
    summary["exceed_rate"] = float(exceed.mean())
    return events, summary


def run_sensitivity(df: pd.DataFrame, seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
                    tcfg: TemporalConfig | None = None, dcfg: DriftConfig | None = None,
                    cache_dir: Path | None = None, only: list[str] | None = None,
                    n_random: int = 100, verbose: bool = True) -> dict:
    """Run all variants and return one row per variant, configuration and seed."""
    base_tcfg = tcfg or TemporalConfig()
    dcfg = dcfg or DriftConfig()
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    lps_by_horizon: dict[str, pd.Series] = {}
    inputs: dict[tuple, TemporalInputs] = {}
    cache: dict = {}
    rows, randoms, events = [], [], []
    for var in variants():
        if only and var.name not in only:
            continue
        t0 = time.time()
        tc = replace(base_tcfg, seq_len=var.seq_len, hidden=var.hidden, bottleneck=var.bottleneck)
        key = var.input_key()
        if key not in inputs:
            need_signals = any(c == "lstm_ae_1min_A" for c in var.configs)
            inputs[key] = build_inputs(df, var.pre, tc, with_signals=need_signals)
        inp = inputs[key]
        if var.horizon not in lps_by_horizon:
            lps_by_horizon[var.horizon] = lps_onsets(df, var.horizon)
        lps = lps_by_horizon[var.horizon]
        for cfg in var.configs:
            for seed in seeds:
                if var.combine:
                    parts = []
                    for c in ("if_1", "lstm_ae_A"):
                        val, test = _scores(c, seed, inp, var, tc, cache, cache_dir)
                        parts.append(_exceed(c, val, test, inp, var, dcfg))
                    exceed = (parts[0] & parts[1]) if var.combine == "and" else (parts[0] | parts[1])
                    ev, summary = _evaluate(exceed, None, var, lps)
                else:
                    val, test = _scores(cfg, seed, inp, var, tc, cache, cache_dir)
                    exceed = _exceed(cfg, val, test, inp, var, dcfg)
                    ev, summary = _evaluate(exceed, test, var, lps)
                rows.append({"variant": var.name, "part": var.part, "posthoc": var.posthoc, "config": cfg,
                             "seed": seed, "n_features": inp.X_all.shape[1],
                             "n_test_windows": len(exceed), **summary})
                events.append(ev.assign(variant=var.name, config=cfg, seed=seed))
                if seed == seeds[0]:
                    rb = run_random_baseline(exceed.index, summary["exceed_rate"], var.horizon, n_random,
                                             config.RANDOM_SEED, AlarmConfig(alpha=var.alpha))
                    randoms.append({"variant": var.name, "config": cfg, "exceed_rate": summary["exceed_rate"],
                                    **rb.mean(numeric_only=True).to_dict(),
                                    "share_runs_4of4": float((rb["n_detected"] == rb["n_failures"]).mean())})
        if verbose:
            last = pd.DataFrame(rows)
            last = last[last["variant"] == var.name].groupby("config")[["n_detected", "false_alarms_per_day"]].mean()
            txt = ", ".join(f"{c}: {r.n_detected:.1f}/4, FA {r.false_alarms_per_day:.3f}" for c, r in last.iterrows())
            print(f"{var.name:22s} {txt}  ({time.time() - t0:.0f} s)")
    return {"runs": pd.DataFrame(rows), "random": pd.DataFrame(randoms),
            "events": pd.concat(events, ignore_index=True)}


def claim_check(runs: pd.DataFrame) -> pd.DataFrame:
    """Pre-registered rule: does each variant support the WP3b claim?

    Supported if IF-1 and LSTM-AE-A both detect >= 3.5 of 4 failures on average
    over the seeds and their mean false-alarm rates differ by less than a factor 3.
    Variants that include only one of the two configurations are compared with
    the main result of the other.
    """
    m = runs.groupby(["variant", "config"]).agg(det=("n_detected", "mean"),
                                                 fa=("false_alarms_per_day", "mean")).reset_index()
    main = m[m["variant"] == "main"].set_index("config")
    out = []
    for v, g in m.groupby("variant", sort=False):
        g = g.set_index("config")
        if "if_1+lstm_ae_A" in g.index:
            continue
        a = g.loc["if_1"] if "if_1" in g.index else main.loc["if_1"]
        b = g.loc["lstm_ae_A"] if "lstm_ae_A" in g.index else main.loc["lstm_ae_A"]
        ratio = max(a.fa, b.fa) / max(min(a.fa, b.fa), 1e-9)
        out.append({"variant": v, "if_1_detected": a.det, "if_1_fa": a.fa, "lstm_ae_A_detected": b.det,
                    "lstm_ae_A_fa": b.fa, "fa_ratio": ratio,
                    "supports_claim": bool(a.det >= 3.5 and b.det >= 3.5 and ratio < 3)})
    return pd.DataFrame(out)
