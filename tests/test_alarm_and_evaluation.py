"""Threshold, low-pass filter, event-level evaluation and random baseline."""

import numpy as np
import pandas as pd

from src.alarm_logic import AlarmConfig, AlarmRule, iqr_threshold, low_pass
from src.evaluation import alarm_episodes, evaluate_events, warning_window_labels
from src.random_baseline import random_alarms

PERIODS = pd.DataFrame({"failure_id": [1], "start": [pd.Timestamp("2020-03-05 12:00")],
                        "end": [pd.Timestamp("2020-03-05 18:00")]})


def _index(start="2020-03-05 00:10", periods=144):
    return pd.date_range(start, periods=periods, freq="10min")


def test_iqr_threshold_value():
    scores = np.arange(1, 101, dtype=float)                    # Q1 = 25.75, Q3 = 75.25
    assert np.isclose(iqr_threshold(scores, 3.0), 75.25 + 3 * 49.5)
    assert np.isclose(iqr_threshold(scores, 2.0), 75.25 + 2 * 49.5)


def test_low_pass_formula_and_alarm_after_two_exceedances():
    idx = _index(periods=6)
    exceed = pd.Series([False, True, True, True, False, False], index=idx)
    y = low_pass(exceed, alpha=0.3)
    assert np.allclose(y.to_numpy(), [0, 0.3, 0.51, 0.657, 0.4599, 0.32193])
    alarms = y > AlarmConfig().level
    assert alarms.tolist() == [False, False, True, True, False, False]


def test_low_pass_is_reset_at_a_recording_gap():
    idx = _index(periods=4).append(pd.date_range("2020-03-06 00:10", periods=3, freq="10min"))
    exceed = pd.Series([True, True, True, True, True, False, False], index=idx)
    y = low_pass(exceed, alpha=0.3)
    assert y.iloc[3] > 0.7
    assert np.isclose(y.iloc[4], 0.3)                          # starts again from zero after the gap


def test_alarm_rule_fit_and_predict():
    idx = _index(periods=50)
    normal = pd.Series(np.linspace(0.0, 1.0, 50), index=idx)
    rule = AlarmRule(AlarmConfig()).fit(normal)
    assert np.isclose(rule.threshold_, iqr_threshold(normal, 3.0))
    test = pd.Series([0.5, 10.0, 10.0, 10.0, 0.5], index=_index(periods=5))
    assert rule.predict(test).tolist() == [False, False, True, True, False]


def test_evaluation_lead_time_and_false_alarms():
    idx = _index()                                              # one day of windows
    alarms = pd.Series(False, index=idx)
    alarms["2020-03-05 02:00":"2020-03-05 02:20"] = True        # false alarm, one episode of 3 windows
    alarms["2020-03-05 11:00":"2020-03-05 12:30"] = True        # starts 60 min before the failure
    events, s = evaluate_events(alarms, "2h", "10min", periods=PERIODS)
    assert bool(events["detected"].iloc[0]) and bool(events["early_warning"].iloc[0])
    assert events["lead_time_min"].iloc[0] == 60
    assert s["n_alarm_episodes"] == 2 and s["n_false_alarm_episodes"] == 1
    assert np.isclose(s["observed_test_days"], 1.0)
    assert np.isclose(s["false_alarms_per_day"], 1.0)


def test_evaluation_late_alarm_and_missed_failure():
    idx = _index()
    late = pd.Series(False, index=idx)
    late["2020-03-05 12:30":"2020-03-05 13:00"] = True
    events, _ = evaluate_events(late, "2h", "10min", periods=PERIODS)
    assert events["lead_time_min"].iloc[0] == -30 and not bool(events["early_warning"].iloc[0])
    none = pd.Series(False, index=idx)
    events, s = evaluate_events(none, "2h", "10min", periods=PERIODS)
    assert not bool(events["detected"].iloc[0]) and s["n_detected"] == 0


def test_alarm_before_the_horizon_is_a_false_alarm():
    idx = _index()
    alarms = pd.Series(False, index=idx)
    alarms["2020-03-05 08:00":"2020-03-05 08:30"] = True        # 4 h before: outside the 2-h horizon
    events, s = evaluate_events(alarms, "2h", "10min", periods=PERIODS)
    assert not bool(events["detected"].iloc[0]) and s["n_false_alarm_episodes"] == 1


def test_episodes_are_split_at_gaps_and_labels_cover_the_horizon():
    idx = _index(periods=3).append(pd.date_range("2020-03-05 03:00", periods=3, freq="10min"))
    eps = alarm_episodes(pd.Series(True, index=idx), "10min")
    assert len(eps) == 2
    labels = warning_window_labels(_index(), "2h", PERIODS)
    assert labels.idxmax() == pd.Timestamp("2020-03-05 10:00") and labels.sum() == 49


def test_random_alarms_pass_through_the_same_filter():
    idx = pd.date_range("2020-03-01 00:10", periods=20000, freq="10min")
    assert random_alarms(idx, 0.0, np.random.default_rng(0)).sum() == 0
    always = random_alarms(idx, 1.0, np.random.default_rng(0))
    assert always.iloc[2:].all() and not always.iloc[0]         # the filter needs two exceedances
    some = random_alarms(idx, 0.1, np.random.default_rng(0))
    assert 0 < some.mean() < 0.1                                # isolated exceedances are filtered out
    again = random_alarms(idx, 0.1, np.random.default_rng(0))
    assert some.equals(again)                                   # reproducible with the same generator
