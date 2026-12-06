"""WP4 runner: build the explained configurations and explain selected alarms.

Configurations (development log, WP4):

* ``if_1``           Isolation Forest, 24 features, February threshold
* ``lstm_ae_A``      LSTM autoencoder on 2-h sequences of the 24 features, rolling threshold
* ``lstm_ae_1min_A`` LSTM autoencoder on 2-h sequences of 5 one-minute signals, rolling threshold
* ``if_36``          Isolation Forest on all 36 window statistics (question 4 only)

All alarms are produced exactly as in WP3 / WP3b, so the explained alarms are
the reported ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.alarm_logic import AlarmConfig, AlarmRule, iqr_threshold, low_pass
from src.detectors import IForestConfig, IsolationForestDetector
from src.drift import DriftConfig, rolling_thresholds
from src.explain import (GROUP_ORDER, groups_of, occlusion, reconstruction_contributions, to_groups,
                         top_group, tree_shap)
from src.preprocessing import PreprocessConfig
from src.run_temporal import TemporalConfig, TemporalInputs, _scores_for
from src.sequences import SEQUENCE_SIGNALS, MinuteScaler, feature_sequences, signal_sequences

CONFIGS: list[str] = ["if_1", "lstm_ae_A", "lstm_ae_1min_A"]


@dataclass
class Explained:
    """A configuration with everything needed to explain its alarms."""

    name: str
    seed: int
    scores: pd.Series                                   # test scores
    alarms: pd.Series                                   # test alarms (after the filter)
    inputs: Callable[[pd.DatetimeIndex], np.ndarray]    # window ends -> model input
    score_fn: Callable[[np.ndarray], np.ndarray]        # model input -> score
    specific: Callable[[pd.DatetimeIndex], pd.DataFrame]  # per-feature contributions (method of the model)
    columns: list[str]
    signal_level: bool
    fill: np.ndarray                                    # February training median per feature (scaled)
    model: object

    @property
    def groups(self) -> dict[str, list[int]]:
        return groups_of(self.columns, self.signal_level)

    def explain(self, ends: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
        """Feature, group and occlusion contributions for the given window ends."""
        ends = pd.DatetimeIndex(ends)
        feat = self.specific(ends)
        grp = to_groups(feat, self.signal_level)
        occ = occlusion(self.score_fn, self.inputs(ends), self.groups, self.fill, ends)
        return {"features": feat, "groups": grp, "occlusion": occ}


def _alarms_rolling(val: pd.Series, test: pd.Series, window_index: pd.DatetimeIndex, seq_len: int,
                    dcfg: DriftConfig) -> pd.Series:
    """Variant A alarms, identical to WP3b."""
    thr, _ = rolling_thresholds(test, window_index, iqr_threshold(val, AlarmConfig().iqr_factor), seq_len, dcfg)
    cfg = AlarmConfig()
    return (low_pass(test > thr, cfg.alpha, cfg.window) > cfg.level).rename("alarm")


def build(name: str, seed: int, inp: TemporalInputs, tcfg: TemporalConfig | None = None,
          dcfg: DriftConfig | None = None) -> Explained:
    """Fit one configuration (as in WP3 / WP3b) and wrap it for explanation."""
    tcfg = tcfg or TemporalConfig()
    dcfg = dcfg or DriftConfig()
    X, cols = inp.X_all, list(inp.X_all.columns)
    fill24 = inp.data.train.median().to_numpy(dtype="float32")
    e = inp.ends
    if name == "if_1":
        det = IsolationForestDetector(IForestConfig(random_state=seed)).fit(inp.data.train)
        val, test = det.score(X.loc[e["val"]]), det.score(X.loc[e["test"]])
        alarms = AlarmRule(AlarmConfig()).fit(val).predict(test)
        return Explained(name, seed, test, alarms,
                         inputs=lambda ends: X.loc[ends].to_numpy(dtype="float32"),
                         score_fn=lambda A: det.score(pd.DataFrame(A, columns=cols)).to_numpy(),
                         specific=lambda ends: tree_shap(det, X.loc[ends])[0],
                         columns=cols, signal_level=False, fill=fill24, model=det)
    if name == "lstm_ae_A":
        val, test, model, _ = _scores_for("lstm_ae", seed, inp, tcfg.max_epochs)
        alarms = _alarms_rolling(val, test, X.index, tcfg.seq_len, dcfg)
        inputs = lambda ends: feature_sequences(X, ends, tcfg.seq_len)
        return Explained(name, seed, test, alarms, inputs=inputs, score_fn=model.score,
                         specific=lambda ends: reconstruction_contributions(model, inputs(ends), ends, cols),
                         columns=cols, signal_level=False, fill=fill24, model=model)
    if name == "lstm_ae_1min_A":
        val, test, model, _ = _scores_for("lstm_ae_1min", seed, inp, tcfg.max_epochs)
        alarms = _alarms_rolling(val, test, X.index, tcfg.seq_len, dcfg)
        train_end = inp.data.train.index.max()
        minutes = MinuteScaler().fit(inp.minutes_raw, train_end).transform(inp.minutes_raw)
        fill = minutes[minutes.index + pd.Timedelta("1min") <= train_end].median().to_numpy(dtype="float32")
        inputs = lambda ends: signal_sequences(minutes, ends, tcfg.seq_minutes)
        sig = list(SEQUENCE_SIGNALS)
        return Explained(name, seed, test, alarms, inputs=inputs, score_fn=model.score,
                         specific=lambda ends: reconstruction_contributions(model, inputs(ends), ends, sig),
                         columns=sig, signal_level=True, fill=fill, model=model)
    raise KeyError(name)


def build_if36(df: pd.DataFrame) -> Explained:
    """The 36-feature Isolation Forest of WP1 (seed 42), on all test windows."""
    from src.run_experiment import run

    out = run(df, "iforest", PreprocessConfig())
    data, det = out["data"], out["detector"]
    X = pd.concat([data.train, data.val, data.test]).sort_index()
    cols = list(X.columns)
    return Explained("if_36", 42, out["test_scores"], out["alarms"],
                     inputs=lambda ends: X.loc[ends].to_numpy(dtype="float32"),
                     score_fn=lambda A: det.score(pd.DataFrame(A, columns=cols)).to_numpy(),
                     specific=lambda ends: tree_shap(det, X.loc[ends])[0],
                     columns=cols, signal_level=False,
                     fill=data.train.median().to_numpy(dtype="float32"), model=det)


def long_table(cfg: Explained, items: pd.DataFrame) -> pd.DataFrame:
    """Explain the windows listed in ``items`` (columns ``item``, ``time``).

    Returns one row per window with the group contributions of the
    model-specific method (``spec_<group>``) and of occlusion
    (``occ_<group>``), the largest group of each, and the three features with
    the largest model-specific contribution.
    """
    if items.empty:
        return pd.DataFrame()
    ex = cfg.explain(pd.DatetimeIndex(items["time"]))
    grp, occ, feat = ex["groups"], ex["occlusion"], ex["features"]
    rows = []
    for i, (_, it) in enumerate(items.iterrows()):
        g, o, f = grp.iloc[i], occ.iloc[i], feat.iloc[i]
        top3 = f.sort_values(ascending=False).head(3)
        row = {"config": cfg.name, "seed": cfg.seed, **it.to_dict(), "score": float(o["score"]),
               "alarm": bool(cfg.alarms.get(it["time"], False)),
               "top_specific": g.idxmax(), "top_occlusion": o[[c for c in GROUP_ORDER if c in o.index]].idxmax(),
               "top_features": "; ".join(f"{k} ({v:.3g})" for k, v in top3.items())}
        row.update({f"spec_{k}": float(v) for k, v in g.items()})
        row.update({f"occ_{k}": float(o[k]) for k in GROUP_ORDER if k in o.index})
        rows.append(row)
    return pd.DataFrame(rows)


def explain_all_alarms(cfg: Explained) -> dict[str, pd.DataFrame]:
    """Explanations of every alarm window of a configuration."""
    ends = cfg.alarms.index[cfg.alarms.to_numpy(dtype=bool)]
    return cfg.explain(ends)


def summary_all_alarms(cfg: Explained, kind: pd.Series, ex: dict | None = None) -> pd.DataFrame:
    """Mean group contributions and share of largest group over ALL alarm windows."""
    ex = ex if ex is not None else explain_all_alarms(cfg)
    ends = ex["groups"].index
    if len(ends) == 0:
        return pd.DataFrame()
    grp, occ = ex["groups"], ex["occlusion"].drop(columns="score")
    k = kind.reindex(ends).to_numpy()
    rows = []
    for label in ["failure", "false"]:
        m = k == label
        if not m.any():
            continue
        for method, frame in [("specific", grp), ("occlusion", occ)]:
            sub = frame[m]
            share = top_group(sub).value_counts(normalize=True)
            for g in [c for c in GROUP_ORDER if c in sub.columns]:
                rows.append({"config": cfg.name, "alarms": label, "n_windows": int(m.sum()), "method": method,
                             "group": g, "mean_contribution": float(sub[g].mean()),
                             "share_largest": float(share.get(g, 0.0))})
    return pd.DataFrame(rows)
