"""Rule-based feature selection on the training windows (WP2).

The rules were fixed from an analysis of the February training windows
(notebook ``03_feature_analysis``) before any evaluation on the test period;
see ``docs/04_Methodology_Phase2/development_log.md``. They use the
training windows only, so no test information enters the selection.

1. **Constant** – one single value in the training windows.
2. **No normal variation** – training IQR below ``min_rel_iqr`` (1 %) of the
   training range of the underlying signal. For a statistic of an analogue
   signal (``TP2_min``, ``TP2_mean`` ...) that range runs from the smallest
   window minimum to the largest window maximum of the signal; for a share
   of time (``*_active``, ``load_ratio*``) it is 0-1; for the other WP2b
   features it is the feature's own training range. Such features only
   reflect sensor noise in normal operation and explode after scaling.
3. **Redundant** – walking through the features in a fixed priority order,
   a feature is dropped if its Spearman |rho| with an already kept feature
   is at least ``max_abs_rho`` (0.95).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src import config
from src.preprocessing import ANALOG_STATS

#: Order in which features are kept when two of them are redundant.
SIGNAL_PRIORITY: list[str] = ["TP2", "TP3", "H1", "Oil_temperature", "Motor_current",
                              "Reservoirs", "DV_pressure"]
STAT_PRIORITY: list[str] = ["mean", "std", "max", "min"]


def priority_order(columns: list[str]) -> list[str]:
    """Fixed priority: load_ratio, WP2b features, analogue statistics, digital shares."""
    from src.extra_features import EXTRA_FEATURES
    ordered = ["load_ratio"] if "load_ratio" in columns else []
    ordered += [c for c in EXTRA_FEATURES if c in columns]
    for sig in SIGNAL_PRIORITY:
        for stat in STAT_PRIORITY:
            name = f"{sig}_{stat}"
            if name in columns:
                ordered.append(name)
    ordered += [c for c in columns if c not in ordered]   # digital shares, anything else
    return ordered


def _signal_of(col: str) -> str | None:
    """Analogue signal a window statistic belongs to (None for shares of time)."""
    for stat in ANALOG_STATS:
        suffix = f"_{stat}"
        if col.endswith(suffix) and col[: -len(suffix)] in config.ANALOG_COLS:
            return col[: -len(suffix)]
    return None


def signal_range(train: pd.DataFrame, col: str) -> float:
    """Training range of the signal behind ``col`` (1.0 for shares of time)."""
    sig = _signal_of(col)
    if sig is None:
        if col.endswith("_active") or col.startswith("load_ratio"):
            return 1.0
        return float(train[col].max() - train[col].min())
    lo = train[f"{sig}_min"].min() if f"{sig}_min" in train else train[col].min()
    hi = train[f"{sig}_max"].max() if f"{sig}_max" in train else train[col].max()
    return float(hi - lo)


@dataclass
class FeatureSelection:
    """Result of :func:`select_features`."""

    kept: list[str]
    report: pd.DataFrame          # one row per feature: rule, reason, kept
    dropped: list[str] = field(default_factory=list)


def select_features(train: pd.DataFrame, min_rel_iqr: float = 0.01,
                    max_abs_rho: float = 0.95) -> FeatureSelection:
    """Apply the three selection rules to the (unscaled) training windows.

    Args:
        train: Unscaled training-window features (model input columns only).
        min_rel_iqr: Rule 2 threshold (IQR / signal range).
        max_abs_rho: Rule 3 threshold (absolute Spearman correlation).

    Returns:
        A :class:`FeatureSelection` with the kept columns and a report.
    """
    cols = list(train.columns)
    q1, q3 = train.quantile(0.25), train.quantile(0.75)
    rows = {c: {"rule": "", "reason": ""} for c in cols}

    # Rule 1: constant
    remaining = []
    for c in cols:
        if train[c].nunique() <= 1:
            rows[c].update(rule="1 constant", reason=f"single value {train[c].iloc[0]:.4g}")
        else:
            remaining.append(c)

    # Rule 2: no normal variation
    after2 = []
    for c in remaining:
        rng = signal_range(train, c)
        rel = float((q3[c] - q1[c]) / rng) if rng > 0 else 0.0
        if rel < min_rel_iqr:
            rows[c].update(rule="2 no variation", reason=f"IQR = {100 * rel:.2f} % of signal range")
        else:
            after2.append(c)

    # Rule 3: redundancy (greedy in priority order)
    corr = train[after2].corr(method="spearman").abs()
    kept: list[str] = []
    for c in priority_order(after2):
        partner = next((k for k in kept if corr.loc[c, k] >= max_abs_rho), None)
        if partner is None:
            kept.append(c)
        else:
            rows[c].update(rule="3 redundant", reason=f"|rho| = {corr.loc[c, partner]:.3f} with {partner}")

    report = pd.DataFrame.from_dict(rows, orient="index")
    report["kept"] = report.index.isin(kept)
    report.index.name = "feature"
    dropped = [c for c in cols if c not in kept]
    return FeatureSelection(kept=kept, report=report, dropped=dropped)
