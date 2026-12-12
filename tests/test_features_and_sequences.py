"""Cycle features, feature-selection rules and sequences."""

import numpy as np
import pandas as pd

from src.extra_features import cycle_features
from src.feature_selection import select_features
from src.sequences import SEQUENCE_SIGNALS, feature_sequences, minute_signals, sequence_ends, signal_sequences


def _load_frame(pattern, start="2020-02-01 00:00"):
    """Raw frame at 10 s whose motor current follows a load pattern (True = loaded)."""
    idx = pd.date_range(start, periods=len(pattern), freq="10s")
    return pd.DataFrame({"Motor_current": np.where(pattern, 6.0, 0.04)}, index=idx)


def test_cycle_features_count_starts_and_run_lengths():
    # 10 min: rest 2 min, load 3 min, rest 4 min, load 1 min
    pattern = np.array([False] * 12 + [True] * 18 + [False] * 24 + [True] * 6)
    f = cycle_features(_load_frame(pattern)).iloc[0]
    assert f["n_load_starts"] == 2
    assert np.isclose(f["load_run_max_min"], 3.0 - 1 / 6, atol=1e-6)   # elapsed time at the last loaded record
    assert np.isclose(f["rest_run_max_min"], 4.0 - 1 / 6, atol=1e-6)


def test_load_runs_are_not_bridged_across_gaps():
    df = _load_frame(np.array([True] * 120))                    # 20 min continuously loaded
    cut = df.drop(df.index[30:60])                              # 5 min of records missing
    f = cycle_features(cut)
    assert f["load_run_max_min"].max() < 10.0                   # shorter than without the gap ...
    assert cycle_features(df)["load_run_max_min"].max() > 19.0  # ... where the run lasts 20 min


def test_selection_rules_drop_constant_and_redundant_features():
    rng = np.random.default_rng(0)
    n = 500
    base = rng.normal(size=n)
    train = pd.DataFrame({
        "load_ratio": base,
        "TP3_mean": rng.normal(size=n),
        "TP3_max": rng.normal(size=n),
        "Motor_current_mean": base * 2.0 + 1e-3 * rng.normal(size=n),   # redundant with load_ratio
        "Oil_level_active": np.ones(n),                                 # constant
    })
    sel = select_features(train)
    assert "Oil_level_active" not in sel.kept
    assert "Motor_current_mean" not in sel.kept and "load_ratio" in sel.kept   # the priority feature stays
    assert {"TP3_mean", "TP3_max"} <= set(sel.kept)


def test_no_sequence_is_built_across_a_gap():
    idx = pd.date_range("2020-02-01 00:10", periods=40, freq="10min").delete([15, 16])
    X = pd.DataFrame({"a": np.arange(len(idx), dtype=float)}, index=idx)
    ends = sequence_ends(X.index, 12)
    assert ends[0] == pd.Timestamp("2020-02-01 02:00")          # first end with 12 windows of history
    gap_time = pd.Timestamp("2020-02-01 00:10") + 15 * pd.Timedelta("10min")
    assert not any((t - pd.Timedelta("110min") <= gap_time <= t) for t in ends)
    seq = feature_sequences(X, ends, 12)
    assert seq.shape == (len(ends), 12, 1)
    for t, s in zip(ends, seq):
        assert np.array_equal(s[:, 0], X.loc[t - pd.Timedelta("110min"):t, "a"].to_numpy())


def test_minute_sequences_are_filled_without_future_data():
    r = pd.date_range("2020-02-01", "2020-02-01 06:00", freq="10s", inclusive="left")
    df = pd.DataFrame({c: np.arange(len(r), dtype=float) for c in SEQUENCE_SIGNALS}, index=r)
    df = df.drop(df.index[(df.index >= "2020-02-01 03:58") & (df.index < "2020-02-01 04:00")])
    minutes = minute_signals(df)
    end = pd.DatetimeIndex(["2020-02-01 04:00"])
    seq = signal_sequences(minutes, end, 120)[0, :, 0]
    assert not np.isnan(seq).any()
    last_known = minutes.loc["2020-02-01 03:57", "TP2"]
    assert np.allclose(seq[-2:], last_known)                    # missing end: last known value, not 04:00
    changed = minutes.copy()
    changed.loc["2020-02-01 04:00":] = 1e6                      # the future does not matter
    assert np.array_equal(seq, signal_sequences(changed, end, 120)[0, :, 0])
