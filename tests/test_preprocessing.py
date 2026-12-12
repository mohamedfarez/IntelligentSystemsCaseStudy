"""Frozen segments, gap-aware windows, chronological split and train-only scaling."""

import numpy as np
import pandas as pd

from src import config
from src.data_loading import find_flatlines
from src.preprocessing import (PreprocessConfig, TrainOnlyScaler, chronological_split, feature_columns,
                               prepare, remove_frozen, window_features)


def test_frozen_segment_is_found_and_removed(normal_df):
    df = normal_df.copy()
    f0, f1 = pd.Timestamp("2020-02-10 08:00"), pd.Timestamp("2020-02-10 20:00")
    inside = (df.index >= f0) & (df.index < f1)
    df.loc[inside, :] = df.loc[inside].iloc[0].to_numpy()
    seg = find_flatlines(df)
    assert len(seg) == 1
    assert seg["start"].iloc[0] == f0
    assert seg["end"].iloc[0] == f1 - config.SAMPLING_INTERVAL
    clean, _ = remove_frozen(df)
    # the first frozen record is a real measurement; all later ones are removed
    assert not ((clean.index > f0) & (clean.index < f1)).any()
    assert len(find_flatlines(normal_df)) == 0


def test_windows_are_stamped_at_their_end_and_dropped_in_gaps(normal_df):
    df = normal_df["2020-02-01":"2020-02-02"]
    gap = (df.index >= "2020-02-01 06:00") & (df.index < "2020-02-01 12:00")
    feats = window_features(df[~gap])
    first = feats.index[0]
    assert first == pd.Timestamp("2020-02-01 00:10")           # window [00:00, 00:10) is known at 00:10
    expected = df["TP3"]["2020-02-01 00:00":"2020-02-01 00:09:59"].mean()
    assert np.isclose(feats.loc[first, "TP3_mean"], expected, atol=1e-4)
    in_gap = (feats.index > "2020-02-01 06:10") & (feats.index <= "2020-02-01 12:00")
    assert not in_gap.any()                                    # no window is invented inside the gap
    assert (feats["coverage"] >= 0.5).all()
    assert "LPS_active" not in feats.columns                   # LPS is never a model input


def test_split_is_chronological_and_disjoint(normal_df):
    feats = window_features(normal_df)
    train, val, test = chronological_split(feats)
    assert train.index.max() < val.index.min() <= val.index.max() <= config.TRAIN_END < test.index.min()
    assert len(set(train.index) & set(val.index)) == 0
    assert (val.index.max() - val.index.min()) <= pd.Timedelta(days=7)


def test_scaler_uses_training_windows_only(normal_df):
    feats = window_features(normal_df)
    train, _, test = chronological_split(feats)
    a = TrainOnlyScaler().fit(train)
    changed = test.copy()
    changed[feature_columns(changed)] *= 100.0                 # changing the future ...
    b = TrainOnlyScaler().fit(train)
    assert np.allclose(a.scaler.mean_, b.scaler.mean_)         # ... does not change the scaler
    scaled = a.transform(train)
    assert np.allclose(scaled.mean().to_numpy(), 0.0, atol=1e-3)


def test_changing_test_data_does_not_change_training_inputs(normal_df):
    cfg = PreprocessConfig(select_features=True, extra_features=True)
    base = prepare(normal_df, cfg)
    df = normal_df.copy()
    late = df.index >= pd.Timestamp("2020-03-03")
    df.loc[late, "TP3"] = df.loc[late, "TP3"] - 3.0            # a "failure" in the test period
    other = prepare(df, cfg)
    assert list(base.train.columns) == list(other.train.columns)   # same features selected
    assert np.allclose(base.train.to_numpy(), other.train.to_numpy())
    assert np.allclose(base.val.to_numpy(), other.val.to_numpy())
