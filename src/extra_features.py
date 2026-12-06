"""Cycle, trend and pressure-difference features (WP2b).

The window statistics of :mod:`src.preprocessing` describe only the last
10 minutes. These features add what the physics of an air leak suggests:
a leak makes the compressor run under load longer and rest less, and it
develops over hours. Definitions were fixed in the development log before
any evaluation (``docs/04_Methodology_Phase2/development_log.md``, WP2b).

All features are causal: a window only uses records up to its end time.

* ``n_load_starts`` – transitions from not-loaded to loaded in the window;
* ``load_run_max_min`` – longest time under load without interruption,
  observed in the window (minutes, may exceed the window length);
* ``rest_run_max_min`` – the same for the time without load;
* ``load_ratio_1h``, ``load_ratio_6h`` – mean ``load_ratio`` of the windows
  in the trailing 1 h and 6 h;
* ``tp2_tp3_max_diff`` – ``TP2_max - TP3_max`` (compressor peak pressure
  minus panel peak pressure).

Physics-based rates (WP2c), from the mass balance of the reservoir air
``dp/dt = (R T / V)(m_in - m_consumers - m_leak)``:

* ``tp3_rate_rest`` – rate of change of ``TP3`` while the compressor rests
  [bar/min]; a leak makes it more negative;
* ``tp3_rate_load`` – the same while the compressor is loaded; a leak makes
  it smaller;
* ``oil_temp_rate`` – least-squares slope of the oil temperature in the
  window [°C/min].

The two pressure rates are window medians of per-record rates (consecutive
records at most ``max_gap`` apart and in the same state), averaged over the
trailing hour; windows without any value remain NaN and are filled with the
training median in :func:`src.preprocessing.prepare`.

Runs are broken at recording gaps longer than ``max_gap``, so durations are
never bridged across missing data.
"""

from __future__ import annotations

import pandas as pd

from src import config

#: Names of the features added by :func:`add_extra_features`, in priority order.
EXTRA_FEATURES: list[str] = ["load_run_max_min", "rest_run_max_min", "n_load_starts",
                             "load_ratio_1h", "load_ratio_6h", "tp2_tp3_max_diff",
                             "tp3_rate_rest", "tp3_rate_load", "oil_temp_rate"]

#: WP2c features that may be missing in a window (filled with the training median).
RATE_FEATURES: list[str] = ["tp3_rate_rest", "tp3_rate_load"]


def cycle_features(df: pd.DataFrame, window: str = "10min",
                   load_current_a: float = config.MOTOR_LOAD_CURRENT_A,
                   max_gap: str = "60s") -> pd.DataFrame:
    """Load-cycle features per window, indexed by window END time.

    Args:
        df: Time-indexed raw frame (after frozen-segment removal).
        window: Window length (same as for the window statistics).
        load_current_a: Motor current above which the compressor is loaded.
        max_gap: Time difference between records that breaks a run.

    Returns:
        Frame with ``n_load_starts``, ``load_run_max_min``, ``rest_run_max_min``.
    """
    t = df.index.to_series()
    load = df["Motor_current"] > load_current_a
    gap = (t.diff() > pd.Timedelta(max_gap)).fillna(True)
    new_run = (load != load.shift()).fillna(True) | gap
    run_id = new_run.cumsum()
    run_start = t.groupby(run_id).transform("min")
    elapsed = (t - run_start) / pd.Timedelta("1min")

    prev_load = load.shift(fill_value=False)
    starts = (load & ~prev_load & ~gap).astype("int32")

    rec = pd.DataFrame({
        "n_load_starts": starts,
        "load_run_max_min": elapsed.where(load, 0.0),
        "rest_run_max_min": elapsed.where(~load, 0.0),
    }, index=df.index)
    res = rec.resample(window)
    out = pd.concat([res["n_load_starts"].sum(),
                     res["load_run_max_min"].max(),
                     res["rest_run_max_min"].max()], axis=1)
    out.index = out.index + pd.Timedelta(window)
    out.index.name = "window_end"
    return out


def rate_features(df: pd.DataFrame, window: str = "10min",
                  load_current_a: float = config.MOTOR_LOAD_CURRENT_A,
                  max_gap: str = "60s") -> pd.DataFrame:
    """Pressure rates per operating state and oil-temperature slope per window.

    Args:
        df: Time-indexed raw frame (after frozen-segment removal).
        window: Window length.
        load_current_a: Motor current above which the compressor is loaded.
        max_gap: Largest time step between two records used for a rate.

    Returns:
        Frame indexed by window END time with ``tp3_rate_rest``,
        ``tp3_rate_load`` (window medians, NaN if the state does not occur)
        and ``oil_temp_rate``.
    """
    t = df.index.to_series()
    dt_min = t.diff() / pd.Timedelta("1min")
    load = df["Motor_current"] > load_current_a
    valid = (t.diff() <= pd.Timedelta(max_gap)) & (load == load.shift())
    rate = (df["TP3"].diff() / dt_min).where(valid)

    rest_rate = rate.where(~load)
    load_rate = rate.where(load)

    # least-squares slope of the oil temperature per window (time in minutes from window start)
    tr = (t - t.dt.floor(window)) / pd.Timedelta("1min")
    y = df["Oil_temperature"].astype("float64")
    sums = pd.DataFrame({"n": 1.0, "t": tr, "y": y, "ty": tr * y, "tt": tr * tr},
                        index=df.index).resample(window).sum()
    denom = sums["tt"] - sums["t"] ** 2 / sums["n"]
    slope = (sums["ty"] - sums["t"] * sums["y"] / sums["n"]) / denom.where(denom > 0)

    out = pd.concat([rest_rate.resample(window).median().rename("tp3_rate_rest"),
                     load_rate.resample(window).median().rename("tp3_rate_load"),
                     slope.rename("oil_temp_rate")], axis=1)
    out.index = out.index + pd.Timedelta(window)
    out.index.name = "window_end"
    return out


def add_extra_features(feats: pd.DataFrame, df: pd.DataFrame, window: str = "10min",
                       load_current_a: float = config.MOTOR_LOAD_CURRENT_A,
                       include_rates: bool = False) -> pd.DataFrame:
    """Add the WP2b features to the window statistics.

    Args:
        feats: Output of :func:`src.preprocessing.window_features`.
        df: The raw frame the windows were built from.
        window: Window length.
        load_current_a: Load threshold for the motor current.
        include_rates: Also add the WP2c rate features.

    Returns:
        ``feats`` with the columns of :data:`EXTRA_FEATURES` added; windows
        without a value for a non-rate feature are dropped (rate features
        may stay NaN and are filled later with the training median).
    """
    out = feats.join(cycle_features(df, window, load_current_a), how="left")
    if include_rates:
        out = out.join(rate_features(df, window, load_current_a), how="left")
    out["load_ratio_1h"] = out["load_ratio"].rolling("1h").mean()
    out["load_ratio_6h"] = out["load_ratio"].rolling("6h").mean()
    out["tp2_tp3_max_diff"] = out["TP2_max"] - out["TP3_max"]
    if include_rates:
        for col in RATE_FEATURES:   # trailing 1 h mean of the window medians (NaNs skipped)
            out[col] = out[col].rolling("1h").mean()
    required = [c for c in out.columns if c not in RATE_FEATURES]
    return out.dropna(subset=required).astype("float32")
