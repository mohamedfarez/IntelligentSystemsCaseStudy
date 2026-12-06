"""WP4: explanations of the alarms.

Design fixed in the development log (WP4) before any explanation was
computed. Three methods:

* :func:`tree_shap` — exact Shapley values (Lundberg & Lee, 2017) of an
  Isolation Forest with TreeSHAP (Lundberg et al., 2020). TreeSHAP explains
  the mean path length in the trees; a shorter path means a more anomalous
  window. The values are returned with the sign reversed, so a **positive**
  contribution pushes the window **towards an alarm**.
* :func:`reconstruction_contributions` — the score of an autoencoder is the
  mean of the per-feature squared errors of the last window, so these errors
  divided by the number of features add up exactly to the score.
* :func:`occlusion` — model-agnostic: the features of one group are replaced
  by their February training median and the drop of the score is recorded.

Features are assigned to the sensor they are computed from (:data:`GROUPS`).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src import config
from src.evaluation import alarm_episodes

#: Group of each one-minute signal.
SIGNAL_GROUP: dict[str, str] = {"Motor_current": "Load cycle", "TP2": "Pressure", "TP3": "Pressure",
                                "H1": "H1", "Oil_temperature": "Oil temperature"}

#: Order of the groups in tables and figures.
GROUP_ORDER: list[str] = ["Load cycle", "Pressure", "H1", "Oil temperature", "Other digital"]

_LOAD = ("Motor_current", "load_ratio", "load_run", "rest_run", "n_load_starts", "COMP", "DV_electric", "MPG")
_PRESSURE = ("TP2", "TP3", "tp2_tp3", "Reservoirs", "DV_pressure")


def feature_group(feature: str) -> str:
    """Sensor group of a window feature (also for the 36 features of IF-36)."""
    if feature.startswith(_LOAD):
        return "Load cycle"
    if feature.startswith(_PRESSURE):
        return "Pressure"
    if feature.startswith("H1"):
        return "H1"
    if feature.startswith("Oil_temperature"):
        return "Oil temperature"
    return "Other digital"       # Towers, Pressure_switch, Oil_level, Caudal_impulses (IF-36 only)


def groups_of(columns: list[str], signal_level: bool = False) -> dict[str, list[int]]:
    """Column indices per group, in :data:`GROUP_ORDER`."""
    lookup = SIGNAL_GROUP if signal_level else None
    out: dict[str, list[int]] = {}
    for i, c in enumerate(columns):
        g = lookup[c] if signal_level else feature_group(c)
        out.setdefault(g, []).append(i)
    return {g: out[g] for g in GROUP_ORDER if g in out}


def to_groups(contrib: pd.DataFrame, signal_level: bool = False) -> pd.DataFrame:
    """Sum per-feature (or per-signal) contributions into groups."""
    g = groups_of(list(contrib.columns), signal_level)
    return pd.DataFrame({name: contrib.iloc[:, idx].sum(axis=1) for name, idx in g.items()},
                        index=contrib.index)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
def tree_shap(detector, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """TreeSHAP of an :class:`~src.detectors.IsolationForestDetector`.

    Returns:
        ``(contributions, base)``: per-feature contributions towards an alarm
        (= minus the Shapley value of the mean path length) and the mean path
        length of the training data. ``base - contributions.sum(1)`` is the
        mean path length of each window.
    """
    import shap

    explainer = shap.TreeExplainer(detector.model)
    values = explainer.shap_values(X.to_numpy())
    base = float(np.ravel(explainer.expected_value)[0])
    return pd.DataFrame(-values, index=X.index, columns=X.columns), base


def reconstruction_contributions(model, X3d: np.ndarray, index: pd.DatetimeIndex,
                                 columns: list[str]) -> pd.DataFrame:
    """Per-feature (or per-signal) share of an autoencoder score; rows add up to the score."""
    err = model.feature_errors(X3d)
    return pd.DataFrame(err / err.shape[1], index=index, columns=columns)


def occlusion(score_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray, groups: dict[str, list[int]],
              fill: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Drop of the score when one group is replaced by its normal value.

    Args:
        score_fn: Maps an input array (2-D windows or 3-D sequences) to scores.
        X: Inputs of the windows to explain; the last axis holds the features.
        groups: Column indices per group (:func:`groups_of`).
        fill: Normal value per feature (February training median, scaled).
        index: Time stamps of the rows.

    Returns:
        Frame with one column per group (positive = the group raised the score)
        and the column ``score``.
    """
    base = np.asarray(score_fn(X), dtype=float)
    out = {"score": base}
    for name, idx in groups.items():
        Xc = X.copy()
        Xc[..., idx] = fill[idx]
        out[name] = base - np.asarray(score_fn(Xc), dtype=float)
    return pd.DataFrame(out, index=index)


def top_group(contrib: pd.DataFrame) -> pd.Series:
    """Name of the group with the largest contribution per row."""
    cols = [c for c in contrib.columns if c in GROUP_ORDER]
    return contrib[cols].idxmax(axis=1)


# ---------------------------------------------------------------------------
# Which alarm windows are explained
# ---------------------------------------------------------------------------
def _interval(p: pd.Series, horizon: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return p["start"] - pd.Timedelta(horizon), p["end"]


def detection_windows(alarms: pd.Series, horizon: str = "2h",
                      periods: pd.DataFrame = config.FAILURE_PERIODS) -> dict[int, pd.Timestamp]:
    """First alarm in ``[start - horizon, end]`` per failure (detected failures only)."""
    on = alarms.index[alarms.to_numpy(dtype=bool)]
    out = {}
    for _, p in periods.iterrows():
        lo, hi = _interval(p, horizon)
        hits = on[(on >= lo) & (on <= hi)]
        if len(hits):
            out[int(p["failure_id"])] = hits.min()
    return out


def episode_start(alarms: pd.Series, t: pd.Timestamp, window: str = "10min") -> pd.Timestamp:
    """First window of the alarm episode that contains the alarm at ``t``."""
    eps = alarm_episodes(alarms, window)
    hit = eps[(eps["start"] <= t) & (eps["end"] >= t)]
    return hit["start"].iloc[0] if len(hit) else t


def longest_false_episodes(alarms: pd.Series, k: int = 10, horizon: str = "2h", window: str = "10min",
                           periods: pd.DataFrame = config.FAILURE_PERIODS) -> pd.DataFrame:
    """The ``k`` longest alarm episodes that do not overlap any failure interval."""
    eps = alarm_episodes(alarms, window)
    true = np.zeros(len(eps), dtype=bool)
    for _, p in periods.iterrows():
        lo, hi = _interval(p, horizon)
        true |= ((eps["end"] >= lo) & (eps["start"] <= hi)).to_numpy()
    false = eps[~true].copy()
    false["duration_h"] = (false["end"] - false["start"]) / pd.Timedelta("1h") + pd.Timedelta(window) / pd.Timedelta("1h")
    return false.sort_values(["duration_h", "start"], ascending=[False, True]).head(k).reset_index(drop=True)


def alarm_kind(index: pd.DatetimeIndex, horizon: str = "2h",
               periods: pd.DataFrame = config.FAILURE_PERIODS) -> pd.Series:
    """'failure' for windows in ``[start - horizon, end]`` of a failure, else 'false'."""
    kind = pd.Series("false", index=index)
    for _, p in periods.iterrows():
        lo, hi = _interval(p, horizon)
        kind[(index >= lo) & (index <= hi)] = "failure"
    return kind
