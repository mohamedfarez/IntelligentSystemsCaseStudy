"""Sequences of past windows for the temporal detectors (WP3).

A sequence ends at a window end ``t`` and contains the ``seq_len`` windows
ending at ``t - (seq_len - 1) * window, ..., t``. It only uses data up to
``t`` (causal) and exists only if all of its windows exist, so a sequence is
never built across a recording gap or a removed frozen segment. Its anomaly
score is assigned to ``t``.

Two inputs are supported (design fixed in the development log, WP3):

* **window features** — the scaled 24 window features of
  :func:`src.preprocessing.prepare`, shape ``(n, seq_len, n_features)``;
* **one-minute signals** — per-minute means of the analogue signals behind
  the 24 features, covering the same 2 h, shape ``(n, seq_minutes, n_signals)``.
  Minutes without records inside a sequence are filled by linear
  interpolation within that sequence only (never with later data), and the
  values are standardised with statistics of the training period only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config

#: Analogue signals from which the 24 selected window features are computed.
SEQUENCE_SIGNALS: list[str] = ["TP2", "TP3", "H1", "Oil_temperature", "Motor_current"]


def sequence_ends(index: pd.DatetimeIndex, seq_len: int = 12,
                  window: str = "10min") -> pd.DatetimeIndex:
    """Window ends that have a complete history of ``seq_len`` windows.

    Args:
        index: Sorted, unique window end times on a regular grid.
        seq_len: Number of windows per sequence (including the last one).
        window: Window length.

    Returns:
        The window ends ``t`` for which all windows ``t - k * window``
        (``k = 0 .. seq_len - 1``) are present in ``index``.
    """
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("index must be sorted and unique")
    span = (seq_len - 1) * pd.Timedelta(window)
    t = index.to_numpy()
    ok = np.zeros(len(t), dtype=bool)
    if len(t) >= seq_len:
        # on a regular grid, seq_len consecutive entries spanning exactly
        # (seq_len - 1) windows contain no gap
        ok[seq_len - 1:] = (t[seq_len - 1:] - t[: len(t) - seq_len + 1]) == span.to_timedelta64()
    return index[ok]


def feature_sequences(X: pd.DataFrame, ends: pd.DatetimeIndex, seq_len: int = 12) -> np.ndarray:
    """Stack the windows of each sequence into a 3-D array.

    Args:
        X: Scaled window features of *all* periods, sorted by window end.
        ends: Sequence end times (subset of ``X.index`` from :func:`sequence_ends`).
        seq_len: Number of windows per sequence.

    Returns:
        Array of shape ``(len(ends), seq_len, X.shape[1])``, float32.
    """
    pos = X.index.get_indexer(ends)
    if (pos < seq_len - 1).any() or (pos < 0).any():
        raise ValueError("every end must have seq_len - 1 earlier windows in X")
    values = X.to_numpy(dtype="float32")
    idx = pos[:, None] + np.arange(-seq_len + 1, 1)[None, :]
    return values[idx]


def minute_signals(df: pd.DataFrame, signals: list[str] | None = None,
                   min_coverage: float = 0.5) -> pd.DataFrame:
    """Per-minute means of the analogue signals, on a complete minute grid.

    Args:
        df: Raw time-indexed frame AFTER frozen-segment removal.
        signals: Signal names (default :data:`SEQUENCE_SIGNALS`).
        min_coverage: Minimum share of the expected records (6 per minute)
            for a minute to get a value; other minutes are NaN.

    Returns:
        Frame indexed by minute START time (left-closed ``[m, m + 1 min)``).
    """
    signals = signals or SEQUENCE_SIGNALS
    res = df[signals].resample("1min")
    means = res.mean()
    expected = pd.Timedelta("1min") / config.SAMPLING_INTERVAL
    coverage = res[signals[0]].count() / expected
    means[coverage < min_coverage] = np.nan
    return means.astype("float32")


@dataclass
class MinuteScaler:
    """Standardisation of the one-minute signals with training statistics."""

    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, minutes: pd.DataFrame, train_end: pd.Timestamp) -> "MinuteScaler":
        """Use only minutes that END at or before ``train_end``."""
        part = minutes[minutes.index + pd.Timedelta("1min") <= train_end]
        self.mean_ = part.mean().to_numpy(dtype="float64")
        std = part.std().to_numpy(dtype="float64")
        self.std_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, minutes: pd.DataFrame) -> pd.DataFrame:
        """Scale with the training statistics (NaN stays NaN)."""
        out = (minutes.to_numpy(dtype="float64") - self.mean_) / self.std_
        return pd.DataFrame(out, index=minutes.index, columns=minutes.columns).astype("float32")


def _fill_inside(seq: np.ndarray) -> np.ndarray:
    """Linear interpolation of NaN per channel, using this sequence only."""
    if not np.isnan(seq).any():
        return seq
    out = seq.copy()
    x = np.arange(len(seq))
    for c in range(seq.shape[1]):
        col = seq[:, c]
        bad = np.isnan(col)
        if bad.all():
            out[:, c] = 0.0           # no value at all: the training mean (0 after scaling)
        elif bad.any():
            out[bad, c] = np.interp(x[bad], x[~bad], col[~bad])   # ends: nearest value
    return out


def signal_sequences(minutes: pd.DataFrame, ends: pd.DatetimeIndex,
                     seq_minutes: int = 120) -> np.ndarray:
    """One-minute signal sequences covering ``[t - seq_minutes, t)`` for each end ``t``.

    Args:
        minutes: Scaled output of :func:`minute_signals` (complete minute grid).
        ends: Sequence end times (window ends).
        seq_minutes: Sequence length in minutes.

    Returns:
        Array of shape ``(len(ends), seq_minutes, n_signals)``, float32,
        with missing minutes filled inside each sequence.
    """
    grid0 = minutes.index[0]
    start = ((ends - pd.Timedelta(minutes=seq_minutes)) - grid0) // pd.Timedelta("1min")
    start = np.asarray(start, dtype="int64")
    if (start < 0).any() or (start + seq_minutes > len(minutes)).any():
        raise ValueError("minute grid does not cover all sequences")
    values = minutes.to_numpy(dtype="float32")
    out = np.empty((len(ends), seq_minutes, values.shape[1]), dtype="float32")
    for i, s in enumerate(start):
        out[i] = _fill_inside(values[s:s + seq_minutes])
    return out
