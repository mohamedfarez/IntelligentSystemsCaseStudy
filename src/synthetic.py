"""Minimal simulator of the air production unit for validation scenarios (WP5).

The simulator produces the 15 MetroPT-3 signals at the same 10-s sampling
from a simple physical model, so that the pipeline can be tested on data in
which the truth is known. It is **not** a model of the real compressor and
its numbers are not predictions for MetroPT-3 (development log, WP5).

Model
-----
* Reservoir pressure ``p`` [bar] from the mass balance
  ``dp/dt = charge * loaded - (consumption + leak) * p / p_ref``:
  the compressor charges at a constant rate while loaded; consumers and a
  leak let air out in proportion to the pressure.
* Two-point control: the compressor loads when ``p`` falls to ``p_low`` and
  unloads when it reaches ``p_high``; it idles for one minute after unloading.
* Oil temperature: first-order heating under load and cooling towards the
  ambient temperature.
* The other signals follow from the compressor state; the low-pressure
  switch (LPS) is active below ``lps_bar``.

All random numbers are drawn before the simulation from one seed, so two
scenarios with the same seed are identical until their injected events differ.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config


@dataclass
class SimConfig:
    """Physical parameters of the simulator (fixed in the development log, WP5)."""

    start: str = "2020-02-01"
    end: str = "2020-04-10"
    seed: int = config.RANDOM_SEED
    p_low: float = 8.2            # bar, compressor loads
    p_high: float = 10.2          # bar, compressor unloads
    p_ref: float = 9.0            # bar, reference pressure of the outflow rates
    charge: float = 0.50          # bar/min while loaded
    consumption: float = 0.045    # bar/min at p_ref (duty cycle about 9 %)
    daily_amplitude: float = 0.3  # relative daily variation of the consumption
    consumption_noise: float = 0.10   # relative, constant over 10 min
    ambient: float = 45.0         # deg C
    heating: float = 1.25         # deg C/min while loaded
    tau_cool: float = 20.0        # min
    lps_bar: float = 7.0          # bar, low-pressure switch
    idle_steps: int = 6           # 60 s idling after unloading


@dataclass
class Scenario:
    """An injected event on top of normal operation."""

    key: str
    title: str
    leak: tuple[str, str, float, str] | None = None   # (start, end, rate bar/min, "step" or "ramp")
    drift: tuple[float, float] | None = None           # (consumption factor, ambient offset) reached at the end
    frozen: tuple[str, str] | None = None
    gap: tuple[str, str] | None = None
    criterion: str = ""

    @property
    def failure(self) -> pd.DataFrame:
        """Failure periods in the format of ``config.FAILURE_PERIODS`` (empty if no leak)."""
        if self.leak is None:
            return pd.DataFrame({"failure_id": pd.Series(dtype=int),
                                 "start": pd.Series(dtype="datetime64[ns]"),
                                 "end": pd.Series(dtype="datetime64[ns]")})
        return pd.DataFrame({"failure_id": [1], "start": [pd.Timestamp(self.leak[0])],
                             "end": [pd.Timestamp(self.leak[1])]})


#: Onset of every injected event (after two weekly threshold updates).
EVENT_START = "2020-03-20 08:00"

SCENARIOS: list[Scenario] = [
    Scenario("S0", "Normal operation",
             criterion="<= 0.1 false-alarm episodes per observed day for every detector"),
    Scenario("S1", "Sudden large leak (6 h)", leak=(EVENT_START, "2020-03-20 14:00", 0.80, "step"),
             criterion="every detector alarms within 30 min of the onset; no more false alarms than in S0"),
    Scenario("S2", "Slowly growing leak (48 h)", leak=(EVENT_START, "2020-03-22 08:00", 0.80, "ramp"),
             criterion="every learned detector alarms before the LPS onset"),
    Scenario("S3", "Seasonal drift, no failure", drift=(1.30, 10.0),
             criterion="LSTM-AE: fewer false-alarm episodes with the rolling than with the static threshold"),
    Scenario("S4", "Frozen logger (12 h), no failure", frozen=(EVENT_START, "2020-03-20 20:00"),
             criterion="segment found (+- one sample) and removed; no alarm starts inside or within 2 h after it"),
    Scenario("S5", "Recording gap (2 days), no failure", gap=("2020-03-20 00:00", "2020-03-22 00:00"),
             criterion="no sequence spans the gap; no alarm starts within 2 h after the gap"),
    Scenario("S6", "Small compensated leak (3 days)", leak=(EVENT_START, "2020-03-23 08:00", 0.045, "step"),
             criterion="descriptive (no criterion)"),
]


def simulate(scenario: Scenario | None = None, cfg: SimConfig | None = None) -> pd.DataFrame:
    """Simulate one scenario.

    Args:
        scenario: Injected event; ``None`` or ``S0`` gives normal operation.
        cfg: Physical parameters.

    Returns:
        Time-indexed frame with the canonical MetroPT-3 signal names, in the
        format returned by :func:`src.data_loading.load_metropt3`.
    """
    cfg = cfg or SimConfig()
    scenario = scenario or SCENARIOS[0]
    idx = pd.date_range(cfg.start, cfg.end, freq=config.SAMPLING_INTERVAL, inclusive="left")
    n = len(idx)
    dt = config.SAMPLING_INTERVAL / pd.Timedelta("1min")
    rng = np.random.default_rng(cfg.seed)

    # all random numbers first, in a fixed order (identical for every scenario)
    blocks = int(np.ceil(n / 60))
    cons_noise = np.repeat(rng.normal(0.0, cfg.consumption_noise, blocks), 60)[:n]
    eps = {k: rng.normal(0.0, 1.0, n) for k in ["tp2", "tp3", "h1", "dv", "res", "oil", "mc"]}

    hours = (idx.hour + idx.minute / 60.0).to_numpy()
    cons = cfg.consumption * (1 + cfg.daily_amplitude * np.sin(2 * np.pi * (hours - 9.0) / 24.0)) * (1 + cons_noise)
    ambient = np.full(n, cfg.ambient)
    leak = np.zeros(n)

    test_frac = np.asarray(np.clip((idx - config.TRAIN_END) / (idx[-1] - config.TRAIN_END), 0, 1), dtype=float)
    if scenario.drift is not None:
        factor, offset = scenario.drift
        cons = cons * (1 + (factor - 1) * test_frac)
        ambient = ambient + offset * test_frac
    if scenario.leak is not None:
        t0, t1, rate, shape = scenario.leak
        t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
        inside = np.asarray((idx >= t0) & (idx < t1))
        ramp = np.asarray(np.clip((idx - t0) / (t1 - t0), 0, 1), dtype=float)
        leak = np.where(inside, rate * (ramp if shape == "ramp" else 1.0), 0.0)

    # --- state simulation (two-point control needs a loop) -------------------
    p_arr = np.empty(n)
    loaded = np.zeros(n, dtype=bool)
    idle = np.zeros(n, dtype=bool)
    temp = np.empty(n)
    p, t_oil, is_loaded, idle_left = 9.0, cfg.ambient + 2.0, False, 0
    out_rate = (cons + leak) / cfg.p_ref
    for i in range(n):
        p += ((cfg.charge if is_loaded else 0.0) - out_rate[i] * p) * dt
        if p < 0.2:
            p = 0.2
        if not is_loaded and p <= cfg.p_low:
            is_loaded = True
        elif is_loaded and p >= cfg.p_high:
            is_loaded, idle_left = False, cfg.idle_steps
        t_oil += ((cfg.heating if is_loaded else 0.0) - (t_oil - ambient[i]) / cfg.tau_cool) * dt
        p_arr[i], loaded[i], temp[i] = p, is_loaded, t_oil
        if not is_loaded and idle_left > 0:
            idle[i] = True
            idle_left -= 1

    df = pd.DataFrame({
        "TP2": np.where(loaded, p_arr + 0.15 + 0.05 * eps["tp2"], -0.012 + 0.002 * eps["tp2"]),
        "TP3": p_arr + 0.02 * eps["tp3"],
        "H1": np.where(loaded, p_arr - 0.30, p_arr - 0.05) + 0.03 * eps["h1"],
        "DV_pressure": np.where(idle, 1.9, -0.02) + 0.005 * eps["dv"],
        "Reservoirs": p_arr - 0.01 + 0.02 * eps["res"],
        "Oil_temperature": temp + 0.3 * eps["oil"],
        "Motor_current": np.where(loaded, 5.9 + 0.15 * eps["mc"],
                                  np.where(idle, 3.8 + 0.05 * eps["mc"], 0.04 + 0.01 * eps["mc"])),
        "COMP": (~loaded).astype("float32"),
        "DV_electric": loaded.astype("float32"),
        "Towers": ((np.arange(n) // 12) % 2).astype("float32"),
        "MPG": (~loaded).astype("float32"),
        "LPS": (p_arr < cfg.lps_bar).astype("float32"),
        "Pressure_switch": np.ones(n, dtype="float32"),
        "Oil_level": np.ones(n, dtype="float32"),
        "Caudal_impulses": np.ones(n, dtype="float32"),
    }, index=idx)
    df = df[[c for c in config.SENSOR_COLS if c in df.columns]].astype("float32")
    df.index.name = config.TIMESTAMP_COL

    if scenario.frozen is not None:
        f0, f1 = (pd.Timestamp(t) for t in scenario.frozen)
        inside = (df.index >= f0) & (df.index < f1)
        df.loc[inside, :] = df.loc[inside].iloc[0].to_numpy()
    if scenario.gap is not None:
        g0, g1 = (pd.Timestamp(t) for t in scenario.gap)
        df = df[~((df.index >= g0) & (df.index < g1))]
    return df


def lps_onset(df: pd.DataFrame, after: pd.Timestamp) -> pd.Timestamp | None:
    """First time the low-pressure switch is active at or after ``after``."""
    on = df.index[(df["LPS"].to_numpy() > 0.5) & (df.index >= after)]
    return on.min() if len(on) else None
