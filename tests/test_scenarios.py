"""Simulator: physical sanity and identical training period across scenarios."""

import pandas as pd

from src import config
from src.synthetic import SCENARIOS, SimConfig, lps_onset, simulate

SHORT = SimConfig(end="2020-03-24")
BY_KEY = {s.key: s for s in SCENARIOS}


def test_normal_operation_is_plausible(normal_df):
    loaded = normal_df["Motor_current"] > config.MOTOR_LOAD_CURRENT_A
    assert 0.05 < loaded.mean() < 0.15                          # duty cycle as in February (EDA)
    assert normal_df["TP3"].between(8.0, 10.5).all()            # two-point control keeps the pressure
    assert normal_df["LPS"].max() == 0                          # no low-pressure symptom
    assert list(normal_df.columns) == list(config.SENSOR_COLS)
    assert (normal_df.index.to_series().diff().dropna() == config.SAMPLING_INTERVAL).all()


def test_all_scenarios_share_the_training_period():
    feb = slice(None, "2020-02-29 23:59:50")
    base = simulate(BY_KEY["S0"], SHORT)
    for key in ["S1", "S2", "S3", "S6"]:
        assert simulate(BY_KEY[key], SHORT)[feb].equals(base[feb]), key


def test_large_leak_causes_low_pressure_and_small_leak_does_not():
    start = pd.Timestamp(BY_KEY["S1"].leak[0])
    big = simulate(BY_KEY["S1"], SHORT)
    onset = lps_onset(big, start)
    assert onset is not None and onset - start < pd.Timedelta("30min")
    small = simulate(BY_KEY["S6"], SHORT)
    assert lps_onset(small, start) is None
    during = small[BY_KEY["S6"].leak[0]:"2020-03-23"]
    loaded = during["Motor_current"] > config.MOTOR_LOAD_CURRENT_A
    assert loaded.mean() > 0.15                                 # the compressor works more to compensate


def test_slow_leak_shows_load_before_the_pressure_symptom():
    start = pd.Timestamp(BY_KEY["S2"].leak[0])
    d = simulate(BY_KEY["S2"], SHORT)
    onset = lps_onset(d, start)
    assert onset is not None and onset - start > pd.Timedelta("24h")
    before = d[start + pd.Timedelta("12h"):onset - pd.Timedelta("1h")]
    assert (before["Motor_current"] > config.MOTOR_LOAD_CURRENT_A).mean() > 0.3
