"""Rolling threshold (variant A): schedule, IQR factor, causality, exclusion of past failures."""

import numpy as np
import pandas as pd

from src.alarm_logic import iqr_threshold
from src.drift import DriftConfig, known_failure_mask, rolling_thresholds, update_times

IDX = pd.date_range("2020-03-01 00:10", "2020-04-12 00:00", freq="10min")
PERIODS = pd.DataFrame({"failure_id": [1], "start": [pd.Timestamp("2020-03-10 12:00")],
                        "end": [pd.Timestamp("2020-03-11 12:00")]})
NONE = PERIODS.iloc[0:0]


def _scores(seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(1.0, 0.1, len(IDX)) + np.linspace(0, 1, len(IDX)), index=IDX)


def test_updates_are_weekly_from_one_week_after_the_test_start():
    u = update_times(IDX.max())
    assert u[0] == pd.Timestamp("2020-03-08") and all(np.diff(u) == pd.Timedelta("7D"))
    assert all(t.day_name() == "Sunday" for t in u)


def test_threshold_uses_the_last_seven_days_and_the_given_factor():
    s = _scores()
    for k in (2.0, 3.0, 4.0):                                   # regression test: WP6 run 1 used 0, 1, 2, ...
        thr, rows = rolling_thresholds(s, IDX, thr0=9.9, k=k, periods=NONE)
        assert (thr[:"2020-03-08 00:00"] == 9.9).all()          # February threshold until the first update
        for row in rows:
            u = row["update"]
            week = s[(s.index > u - pd.Timedelta("7D")) & (s.index <= u)]
            assert np.isclose(row["A_threshold"], iqr_threshold(week, k))
            assert np.isclose(thr[thr.index > u].iloc[0], row["A_threshold"])   # valid AFTER the update


def test_threshold_is_causal():
    s = _scores()
    thr, _ = rolling_thresholds(s, IDX, thr0=9.9, periods=NONE)
    changed = s.copy()
    cut = pd.Timestamp("2020-03-22")
    changed[changed.index > cut] += 50.0
    thr2, _ = rolling_thresholds(changed, IDX, thr0=9.9, periods=NONE)
    assert np.array_equal(thr[:cut].to_numpy(), thr2[:cut].to_numpy())
    assert not np.array_equal(thr[cut:].to_numpy(), thr2[cut:].to_numpy())


def test_only_failures_that_are_over_are_excluded():
    before = known_failure_mask(IDX, pd.Timestamp("2020-03-11 00:00"), "2h", PERIODS)
    after = known_failure_mask(IDX, pd.Timestamp("2020-03-15 00:00"), "2h", PERIODS)
    assert not before.any()                                     # failure still going on: not known
    assert IDX[after].min() == pd.Timestamp("2020-03-10 10:00") and IDX[after].max() == pd.Timestamp("2020-03-11 12:00")
    s = _scores()
    s["2020-03-10 12:00":"2020-03-11 12:00"] += 100.0           # huge scores during the failure
    with_excl, _ = rolling_thresholds(s, IDX, thr0=9.9, periods=PERIODS)
    without, _ = rolling_thresholds(s, IDX, thr0=9.9, periods=NONE)
    week = "2020-03-16"                                         # threshold set on 15 March
    assert with_excl[week].iloc[0] < without[week].iloc[0]


def test_too_few_windows_keep_the_previous_threshold():
    s = _scores()
    short = s[(s.index <= "2020-03-08") | (s.index > "2020-03-14 12:00")]   # most of one week missing
    thr, rows = rolling_thresholds(short, IDX, thr0=9.9, dcfg=DriftConfig(), periods=NONE)
    second = rows[1]
    assert not second["A_applied"] and np.isclose(second["A_threshold"], rows[0]["A_threshold"])
