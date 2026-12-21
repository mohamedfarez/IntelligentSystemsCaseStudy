# Development Log – Methodology Phase 2

This log records every step of methodology phase 2 in the order it was done: the problem, the decision and its reason, how it was checked, the result, and what it means for the next step. It is the basis for the phase-2 report.

**Ground rules for all steps**

- Every design decision is based on training or validation data (February 2020) or on the literature, never on the test failures.
- Every change is first verified on synthetic data with a known answer, then run on MetroPT-3.
- Results of earlier milestones stay unchanged; phase-2 outputs go to `results/phase2/`.

| Step | Topic | Code version | Status |
|---|---|---|---|
| WP1 | Evaluation protocol: validation threshold, false-alarm rate, random baseline | 0.4.0 | Done |
| WP2 | February shift and feature selection | 0.5.0.dev1 | Done |
| WP2b | Cycle and trend features, threshold-free metrics, failure profiles | 0.5.0.dev2 | Done |
| WP2c | Physics-based pressure and temperature rates; feature freeze | 0.5.0 | Done |
| WP3 | Temporal detectors and LSTM autoencoder | 0.6.0 | Run done; results recorded |
| WP3b | Adaptation to drift: rolling threshold and weekly retraining | 0.7.0 | Run done; results recorded |
| WP4 | Explanations of the alarms (SHAP, reconstruction error, occlusion) | 0.8.0 | Run done; results recorded |
| WP5 | Validation: unit tests and simulated scenarios | 0.10.0 | Done; results recorded |
| WP6 | Sensitivity analyses | 0.9.1 | Run done; results recorded |

---

## WP1 – Evaluation protocol (12 Nov 2026)

### Problem

A review of the phase-1 protocol found three weaknesses:

1. **In-sample threshold.** The alarm threshold (Q3 + 3·IQR) was computed from the detector's scores on its own training data. A detector usually scores its training data lower than new normal data, so the threshold could be too low and cause extra false alarms.
2. **False-alarm rate diluted by gaps.** False alarms per day were divided by the calendar length of the test period (184 days), although about 18 % of it has no data.
3. **No chance level.** With four failures and alarms on several percent of the windows, some detections can occur by chance. Kim et al. (2022) show that weak protocols can make random scores look good.

### Decisions

| Change | Reason |
|---|---|
| February is split chronologically: 1–21 Feb for training, 22–28 Feb for validation. The detector is fitted on the training part; the threshold is computed from the validation scores. | The validation week is normal data the detector has not seen, like the test data. The same week will be used to stop LSTM training early (WP3). |
| False alarms per day are divided by the *observed* test time (number of windows × 10 min). Both observed days and calendar span are reported. | An alarm can only occur where data exist. |
| A random-alarm baseline: 100 runs in which every test window exceeds the threshold with the same probability as the Isolation Forest, followed by the same low-pass filter. | Shows which event-level results are reachable by chance with a similar amount of threshold exceedances. |

Code: `src/preprocessing.py` (train/validation/test split), `src/run_experiment.py`, `src/evaluation.py`, `src/random_baseline.py` (new).

### Verification

Synthetic data (same schema, 10 s sampling, four simulated leaks): the pipeline ran end to end; the random baseline detected far fewer simulated leaks than the Isolation Forest. The threshold baseline gave the same detections as before.

### Results on MetroPT-3

| | Phase 1 | WP1 |
|---|---|---|
| Windows: train / validation / test | 3,552 / – / 20,683 | 2,644 / 908 / 20,683 |
| Isolation Forest threshold | 0.6371 (training scores) | 0.6387 (validation scores) |
| Test windows above threshold | 9.8 % | 9.5 % |
| False-alarm episodes | 96 | 92 |
| False alarms per day (Isolation Forest) | 0.522 per calendar day | 0.641 per observed day (143.6 days) |
| False alarms per day (threshold rule) | 0.245 per calendar day | 0.295 per observed day (152.3 days) |

Lead times per failure are unchanged (−40, 0, −10, +120 min).

| Random baseline (100 runs) | Value | Isolation Forest |
|---|---|---|
| Failures detected (mean) | 2.44 / 4 | 4 / 4 |
| Runs detecting all four failures | 9 % | – |
| Runs with at least one early warning | 29 % | 1 early warning |
| Runs with a median lead time ≥ that of the Isolation Forest | 7 % | −5 min |
| False alarms per observed day (mean) | 1.39 | 0.64 |
| Window F1 (mean) | 0.015 | 0.584 |

### Interpretation

- The in-sample effect is negligible for the Isolation Forest (threshold +0.3 %), because each tree is built on only 256 windows. The change is still kept, because deep models fit their training data much more closely (WP3).
- The Isolation Forest is clearly better than chance: its alarms concentrate around the failures, while random alarms with the same exceedance rate detect all four failures in only 9 % of the runs and raise twice as many false alarms.
- A single early warning is **not** strong evidence: random alarms produce at least one early warning in 29 % of the runs. Claims about early warning therefore need more than one early-warned failure, or lead times that are clearly better than chance.

### Consequence for the next step

The detector finds the failures but raises 0.64 false alarms per observed day, and 9.5 % of the test windows exceed the threshold. Phase 1 traced this to the shift between February and the later months. WP2 addresses it.

---

## WP2 – February shift and feature selection (12 Nov 2026)

### Problem

After standardisation with February statistics, some test features lie far outside the February range; the minimum compressor pressure per window (`TP2_min`) lies on average 67 February standard deviations away from its February mean. Phase 2 also requires an explicit feature selection; phase 1 used all 36 window features without justification.

### Plan (fixed before looking at any new test result)

1. Describe every feature on the **February training windows only**: spread (standard deviation, IQR), number of distinct values, share of the most frequent value.
2. Measure redundancy between features on the February training windows (Spearman correlation).
3. Decide selection rules from these statistics, write them down here, and only then apply them and evaluate once on the test period.

### Findings on the February training windows (notebook `03_feature_analysis`, 2,644 windows)

| Finding | Features | Evidence |
|---|---|---|
| Constant | `Oil_level_active`, `Caudal_impulses_active` | One single value in all training windows |
| Almost constant | `Pressure_switch_active` | IQR = 0; 95.7 % of the windows have the same value |
| Only the sensor's zero reading | `TP2_min`, `DV_pressure_min` | 12 and 10 distinct values between −0.03 and −0.01 bar, in steps of 0.002 bar: the compressor (TP2) or the dryer outlet (DV) is depressurised at least once in almost every 10-minute window, so the window minimum is the sensor offset |
| Near zero in most windows | `DV_pressure_max`, `DV_pressure_std`, `DV_pressure_mean`, `Motor_current_min` | IQR ≤ 0.004 bar or A; values away from zero only during short discharge peaks or motor starts |
| Duplicated signals | `TP3_*` and `Reservoirs_*` | Spearman ρ ≥ 0.999 for all four statistics |
| Duplicated states | `COMP_active`, `MPG_active`, `DV_electric_active`, `load_ratio` | \|ρ\| ≥ 0.997; `Towers_active` \|ρ\| ≥ 0.965 with all of them |

This explains the shift seen in phase 1: a feature whose February values are only sensor noise has a tiny February spread, so any real value in the test months becomes an extreme z-score (`TP2_min`: 67 February standard deviations).

### Selection rules (fixed on 12 Nov 2026, before the evaluation on the test period)

Applied to the training windows only, in this order:

1. **Constant features** are removed: a single value in the training windows.
2. **Features without normal variation** are removed: training IQR smaller than 1 % of the training range of the underlying signal (for analogue statistics, the range from the smallest window minimum to the largest window maximum of that signal; for shares of time, the range 0–1). Such a feature only reflects sensor noise during normal operation.
3. **Redundant features** are removed: going through the features in a fixed priority order, a feature is dropped if its Spearman |ρ| with an already kept feature is at least 0.95. Priority: `load_ratio` first (it has a direct physical meaning, Section 2.2 of the phase-1 report), then the analogue signals in the order TP2, TP3, H1, Oil_temperature, Motor_current, Reservoirs, DV_pressure with the statistics mean, std, max, min, then the digital shares.

Information is not lost by these rules: whether the compressor rests within a window, which `TP2_min` and `Motor_current_min` encode as a sensor zero, is kept in `load_ratio`; the tank pressure is kept in `TP3_*`.

The rules are implemented in `src/feature_selection.py`. The Isolation Forest is then evaluated once with the selected features, with all other settings unchanged.

### Verification

On synthetic data the rules ran without error and produced a selection report with the reason for every removed feature. The synthetic leak is simulated mainly in the compressor pressure, so after selection only one simulated leak was detected there; this shows that the rules can remove useful information and that the effect has to be measured on the real data.

### Results on MetroPT-3 (notebook `02_preprocessing_iforest`, section 9)

The rules keep **19 of 36** features, exactly the set predicted from the February statistics:
`load_ratio`, `TP2_mean/std/max`, `TP3_mean/std/max/min`, `H1_mean/std/max/min`, `Oil_temperature_mean/std/max/min`, `Motor_current_mean/std/max`.

| Removed by | Features |
|---|---|
| Rule 1, constant | `Oil_level_active`, `Caudal_impulses_active` |
| Rule 2, no normal variation | `TP2_min`, `Motor_current_min`, `DV_pressure_mean/std/min/max`, `Pressure_switch_active` |
| Rule 3, redundant | `Reservoirs_mean/std/min/max` (with `TP3_*`), `COMP_active`, `MPG_active`, `DV_electric_active`, `Towers_active` (with `load_ratio`) |

The largest shift of a scaled test feature drops from 67 to 2.5 February standard deviations. The remaining shift is in `Oil_temperature_*` (summer is warmer than February), followed by `load_ratio`.

| Isolation Forest | 36 features (WP1) | 19 features (WP2) | Random, same exceedance rate (100 runs) |
|---|---|---|---|
| Threshold (validation week) | 0.6387 | 0.6651 | – |
| Test windows above threshold | 9.5 % | 5.7 % | 5.7 % |
| Failures detected | 4 / 4 | 4 / 4 | 1.3 / 4 (0 % of runs detect all 4) |
| Early warnings | 1 (failure 4) | 0 | 0.11 (11 % of runs ≥ 1) |
| Lead time per failure [min] | −40, 0, −10, +120 | −40, 0, −10, −20 | – |
| False-alarm episodes | 92 | **32** | 69 |
| False alarms per observed day | 0.641 | **0.223** | 0.482 |
| Window precision / recall / F1 | 0.422 / 0.947 / 0.584 | 0.456 / 0.921 / 0.610 | 0.027 / 0.004 / 0.007 |

For comparison, the threshold rule raises 0.295 false alarms per observed day.

### Interpretation

- **False alarms fall by 65 %** (0.64 → 0.22 per observed day), below the threshold rule, while all four failures are still detected with the same lead times for failures 1–3. The selection removes the features that turned normal summer operation into extreme values.
- **The only early warning is lost.** With 36 features, failure 4 was announced 120 min ahead; with 19 features the first alarm comes 20 min after the reported start. The early alarm therefore came from one of the removed features, most likely those that record whether the compressor rests within a window (`TP2_min`, `Motor_current_min`). WP1 showed that one early warning alone is reachable by chance (29 % of random runs), so this loss cannot be judged from the counts alone. WP4 (SHAP) will show which features drove the early alarm of the 36-feature model.
- Against chance, the 19-feature model is stronger than before: random alarms with its exceedance rate never detect all four failures.

### Decision

The rules were fixed before the evaluation, so the **19-feature set becomes the default input** for the following steps (`PreprocessConfig(select_features=True)`). The 36-feature model stays in all comparisons as a reference, and the trade-off between false alarms and the lost early warning is reported, not hidden.

### Consequence for the next step

The remaining shift is seasonal (oil temperature). It is kept as a known limitation for now; the LSTM autoencoder (WP3) uses the same 19 features, so both learned detectors are compared on equal inputs.

---

## WP2b – Cycle and trend features, threshold-free metrics (12 Nov 2026)

### Problem

WP2 removed the features that turned normal summer operation into extreme values, and with them the only early warning (failure 4). Those features (`TP2_min`, `Motor_current_min`) encoded *whether the compressor rests within a window* as a sensor zero reading. The information is physically meaningful – a leak makes the compressor run longer and rest less – but it was represented badly. All window features also describe only the last 10 minutes, while a leak develops over hours.

A review of two public Kaggle notebooks on MetroPT-3 (not peer-reviewed, used only as a source of ideas) suggested two further additions: a compressor-to-panel pressure difference, and threshold-free metrics for comparing detectors.

### New features (fixed on 12 Nov 2026, before any evaluation)

Computed from the records after frozen-segment removal. A record is *under load* when the motor current exceeds 4.7 A (phase 1). Runs are broken at recording gaps longer than 60 s.

| Feature | Definition | Physical reason |
|---|---|---|
| `n_load_starts` | Number of transitions from not-loaded to loaded within the window | A leak changes the rhythm of load cycles |
| `load_run_max_min` | Longest time the compressor has been under load without interruption, observed in the window (minutes; can exceed 10 min) | A leak makes load runs longer |
| `rest_run_max_min` | Longest time the compressor has been without load, observed in the window (minutes) | A leak shortens the rest between load runs |
| `load_ratio_1h`, `load_ratio_6h` | Mean `load_ratio` of the windows in the trailing 1 h and 6 h (past windows only) | A leak develops over hours (phase 1: duty cycle 0.145 normal, 0.161 in the 24 h before, 0.975 during a failure) |
| `tp2_tp3_max_diff` | `TP2_max − TP3_max`: peak compressor pressure minus peak panel pressure in the window | Air lost between compressor and panel changes the pressure difference |

A difference between `TP3` and `Reservoirs` is not added: both are identical in the training data (Spearman ρ ≥ 0.999).

The new features pass through the **same three selection rules** as in WP2 (constant, no normal variation, redundancy). In the priority order they come directly after `load_ratio`, because they describe the same physical mechanism in more detail.

### New metrics

Window-level **ROC-AUC** and **average precision (PR-AUC)** of the anomaly score against the warning-window labels (`[start − 2 h, end]`). They measure how well a score ranks failure windows above normal windows *before* any threshold is chosen, so detectors can be compared independently of the alarm logic. They complement, not replace, the event-level metrics.

### New descriptive analysis

Notebook `04_failure_profiles`: (1) every feature around each failure, from 48 h before to 12 h after the reported start, in robust units (median and MAD of the training windows); (2) the median deviation per feature in three periods: training, 24 h – 2 h before a failure, and during a failure. This uses the failure times only for description, not to choose any model setting.

### Evaluation plan

The Isolation Forest is evaluated once with `PreprocessConfig(select_features=True, extra_features=True)` and compared with the 36- and 19-feature models of WP1 and WP2.

### Verification

A hand-made series of 12 records (two load runs) gave the expected starts and run durations. On synthetic data all six features passed the selection rules and the pipeline ran end to end.

### Results on MetroPT-3 (notebook `02_preprocessing_iforest`, section 10)

The selection rules keep **five of the six** new features; `load_run_max_min` is removed as redundant with `load_ratio` (Spearman |ρ| = 0.977 on the training windows). The model input grows from 19 to **24 features**.

| Isolation Forest | 36 features (WP1) | 19 features (WP2) | 24 features (WP2b) | Random, same exceedance rate |
|---|---|---|---|---|
| Failures detected | 4 / 4 | 4 / 4 | 4 / 4 | 1.25 / 4 |
| Early warnings | 1 | 0 | 0 | 0.11 |
| Lead time per failure [min] | −40, 0, −10, +120 | −40, 0, −10, −20 | −40, 0, −10, −20 | – |
| False-alarm episodes | 92 | 32 | **26** | 66 |
| False alarms per observed day | 0.641 | 0.223 | **0.181** | 0.461 |
| Window precision / recall / F1 | 0.422 / 0.947 / 0.584 | 0.456 / 0.921 / 0.610 | 0.468 / 0.921 / **0.620** | 0.027 / 0.004 / 0.006 |
| ROC-AUC | 0.961 | 0.963 | 0.963 | – |
| PR-AUC (chance = 0.026) | 0.463 | 0.446 | **0.500** | – |

### Behaviour around the failures (notebook `04_failure_profiles`)

- **Failure 4:** in the 17 hours before the reported start the compressor ran under load without a single rest, and the oil temperature rose steadily; the data before that (31–17 h) are missing. This is the clearest precursor in the data set and it is physically consistent with a growing leak. The Isolation Forest score rose in this period but stayed just below the threshold.
- **Failure 1:** the 15 hours before the start are a frozen logging segment and were removed, so a precursor cannot be seen.
- **Failures 2 and 3:** the compressor keeps cycling normally until the reported start; no clear precursor in the features shown.
- The period profile (median deviation from February) shows large deviations already in the 24 h – 2 h before the failures (`TP2_*`, `load_ratio_1h/6h`, `tp2_tp3_max_diff`, `Oil_temperature_*`). Because the profile compares with February only, part of this deviation is the seasonal shift; the notebook is extended with a control row (test windows away from failures) for the final run.

### Interpretation

- The new features improve the ranking of failure windows (PR-AUC 0.446 → 0.500, 19× chance) and reduce false alarms by a further 19 % (0.223 → 0.181 per observed day), without losing a detection.
- They do **not** recover the early warning of failure 4. The descriptive analysis shows why this is hard: the precursor of failure 4 is a long period of continuous load, and in summer, long load periods also occur in normal operation.
- **Lesson on the redundancy rule:** `load_run_max_min` was removed because it is almost identical to `load_ratio` *within February*, where load runs rarely exceed 10 minutes. It differs from `load_ratio` exactly when runs last for hours, as before failure 4. Redundancy measured on normal data can remove a feature whose informative range never occurs in normal data. The pre-registered rules are kept; re-adding `load_run_max_min` will be reported as a separate, explicitly post-hoc ablation in WP6.

### Decision

The **24-feature set** (rules applied to the 42 candidate features) becomes the default input for WP3 onward: `PreprocessConfig(select_features=True, extra_features=True)`.

---

## WP2c – Physics-based rate features and feature freeze (12 Nov 2026)

### Problem

All features so far describe how much the compressor works. That depends on air consumption, which changes with the season (WP1, WP2). A leak is better described by **how fast the system loses air**.

### Physical basis

For the air in the reservoirs (volume V, temperature T, gas constant R), the mass balance gives

dp/dt = (R·T / V) · (ṁ_in − ṁ_consumers − ṁ_leak).

A leak adds a negative term in both operating states:

- compressor **at rest** (ṁ_in = 0): the pressure falls **faster** with a leak;
- compressor **under load** (ṁ_in ≈ constant): the pressure rises **more slowly** with a leak.

Pressure-decay measurement is the standard principle of leak testing for compressed-air systems. The relation holds for any pneumatic system; only the numbers (V, consumption, delivery rate) are specific to this unit.

### New features (fixed on 12 Nov 2026, before any evaluation)

Per-record rates are computed from consecutive records that are at most 60 s apart and in the same operating state (load: motor current > 4.7 A). For each window the median rate is taken; to have values also in windows that contain only one state, the window medians are averaged over the trailing 1 h. Windows without any value in the last hour are filled with the median of the training windows.

| Feature | Definition | Expected with a leak |
|---|---|---|
| `tp3_rate_rest` | Rate of change of the panel pressure `TP3` while the compressor rests [bar/min] | more negative (faster decay) |
| `tp3_rate_load` | Rate of change of `TP3` while the compressor is under load [bar/min] | smaller (slower rise) |
| `oil_temp_rate` | Least-squares slope of the oil temperature in the window [°C/min] | positive for longer periods (continuous running, as before failure 4) |

The features pass through the same selection rules, after the WP2b features in the priority order.

### Feature freeze

This is the **last** change to the input features of phase 2. Every feature round so far was fixed before its evaluation, but each round was designed after seeing the previous results on the same four failures; further rounds would increasingly adapt the inputs to these four events. Any further feature idea is recorded as future work. From WP3 onward only the detectors change.

### Verification

A hand-made series (rest: −0.1 bar per 10 s; load: +0.05 bar per 10 s; oil +1/6 °C per 10 s) gave exactly −0.6 bar/min, +0.3 bar/min and +1.0 °C/min. On synthetic data all three features passed the selection rules and no missing values remained after filling.

### Results on MetroPT-3 (notebook `02_preprocessing_iforest`, section 10)

All three rate features pass the selection rules; with the five WP2b features the model input has **27 features**.

| Isolation Forest | 19 features (WP2) | 24 features (WP2b) | **27 features (WP2c, final)** | Random, same exceedance rate |
|---|---|---|---|---|
| Failures detected | 4 / 4 | 4 / 4 | 4 / 4 | 1.42 / 4 (1 % of runs: 4 / 4) |
| Early warnings | 0 | 0 | 0 | 0.15 |
| Lead time per failure [min] | −40, 0, −10, −20 | −40, 0, −10, −20 | −40, −10, −10, −20 | – |
| False alarms per observed day | 0.223 | 0.181 | 0.251 | 0.534 |
| Window F1 | 0.610 | 0.620 | 0.604 | 0.007 |
| ROC-AUC | 0.963 | 0.963 | 0.960 | – |
| PR-AUC (chance 0.026) | 0.446 | 0.500 | 0.408 | – |

### Behaviour around the failures, now with a control period (notebook `04_failure_profiles`)

The profile now includes a control period: test windows more than 24 h away from any failure. Median robust deviation from February:

| Feature | Control (summer, no failure) | 24 h – 2 h before | Difference | During failure |
|---|---|---|---|---|
| `tp3_rate_rest` | −4.04 | −3.83 | +0.20 | (no rest) |
| `tp3_rate_load` | −3.33 | −3.83 | −0.49 | **−8.00** |
| `load_ratio_1h` | 6.45 | 7.49 | +1.04 | 8.00 |
| `n_load_starts` | 0.00 | 1.35 | +1.35 | 0.00 |
| `oil_temp_rate` | −1.21 | −0.53 | +0.68 | 1.62 |

### Interpretation

- **During a failure** the physics features react as predicted: under load the pressure rises far more slowly (`tp3_rate_load` at the clipping limit of −8), and the compressor no longer rests.
- **Before a failure** they hardly differ from normal summer operation. Most of the deviation from February seen in WP2b is **seasonal**: in summer the pressure already falls about 4 robust units faster at rest than in February, i.e. normal air consumption is higher. A small, gradual leak is therefore hidden behind the variation of normal consumption.
- Adding the rates makes the Isolation Forest slightly worse on the test period (false alarms 0.18 → 0.25 per observed day, PR-AUC 0.50 → 0.41), with the same detections. The rates add seasonal variation more than leak information before the failure.
- Together with WP2b, this indicates a limit of the data rather than of the detector: apart from failure 4 (continuous load for 17 h), the available signals show little that separates the 24 h before a failure from normal summer operation.

### Decision and feature freeze

The pre-registered plan was that the new features pass through the selection rules and then form the final input. Choosing now between the 24- and 27-feature sets by their test results would be a selection on the four test failures. Therefore:

- the **27-feature set is the final input** for all following steps (`PreprocessConfig(select_features=True, extra_features=True)`);
- the 24-feature set (without the WP2c rates) is reported as a sensitivity variant in WP6, labelled as such;
- **the features are frozen.** Further ideas go to future work.

### Revised decision (12 Nov 2026, after the results) – disclosed post-hoc choice

After discussing the results above, the team decided to use the **24-feature set (WP2b) as the final input** and to keep the WP2c rate features as a variant (`PreprocessConfig(rate_features=True)`).

**This choice was made after seeing the test results** and is therefore a post-hoc decision on the four test failures. It is stated here so that readers can weigh it. Reasons:

- the 24-feature set is better on every test metric (false alarms 0.181 vs 0.251 per observed day, PR-AUC 0.500 vs 0.408) with the same detections;
- the profile with a control period gives a physical explanation that does not depend on the detector: the rate features mainly add seasonal variation of the normal air consumption, while they hardly differ between normal summer operation and the 24 h before a failure.

Consequences: both learned detectors (Isolation Forest and LSTM autoencoder) use the same 24 features; the 27-feature variant is reported for both in WP6. The features are frozen.

---

## WP3 – Temporal detectors and LSTM autoencoder: pre-registered design (14 Nov 2026)

This section was written **before any temporal detector was run on MetroPT-3**. It fixes the models, their settings, the scores and the comparison, so that the results cannot influence these choices.

### Question

Does a deep sequence model give earlier warnings or fewer false alarms than the simpler detectors, when all are evaluated under the same protocol? If it does, where does the gain come from?

### Problem with a single comparison

Compared with the Isolation Forest on one 10-min window, an LSTM autoencoder differs in three ways at once: it sees a **sequence** of windows, it scores by **reconstruction** instead of isolation, and it is a **non-linear deep** model. A single comparison cannot tell which of the three causes a difference. The comparison is therefore built as a ladder in which each step changes one thing:

| Step | Detector | Input | Changes compared with the step above | Question |
|---|---|---|---|---|
| 1 | Isolation Forest (IF-1) | one window, 24 features | – (WP2b result) | reference |
| 2 | Isolation Forest on sequences (IF-seq) | 12 windows × 24 features, flattened | temporal context | does the last 2 h help? |
| 3 | PCA reconstruction (PCA-seq) | 12 × 24, flattened | reconstruction instead of isolation (linear) | does scoring by reconstruction help? |
| 4 | LSTM autoencoder (LSTM-AE) | 12 × 24 as a sequence | non-linear sequence model | does a deep model help? |
| 5 | LSTM autoencoder on signals (LSTM-AE-1min) | 120 × 5 one-minute signal means | learned features instead of window statistics | does the model gain from less aggregated input? |

Steps 1–4 use the frozen 24-feature set of WP2b, so they differ only in the detector. Step 5 is a secondary experiment: a deep model's main advantage is to learn its own features, which the window statistics partly take away from it.

### Sequences

- A sequence ends at a window end *t* and contains the 12 windows ending at *t* − 110 min, …, *t* (2 h, the same length as the warning horizon). Only the windows up to *t* are used, so every score is causal.
- A sequence exists only if all 12 windows exist, i.e. there is no recording gap or removed frozen segment inside it. Sequences are never built across gaps.
- The score of a sequence is assigned to its end time *t*.
- **Step 5 input:** the five analogue signals from which the 24 features are computed (`TP2`, `TP3`, `H1`, `Oil_temperature`, `Motor_current`), averaged per minute after frozen-segment removal. The one-minute sequence for *t* covers the same 2 h, so step 5 is scored on exactly the same window ends as steps 2–4. Minutes without records inside such a sequence are filled by linear interpolation in time. The one-minute values are standardised with mean and standard deviation of the training period only.

### Common evaluation set

Windows directly after a gap have no complete 2-h history, so the sequence detectors cannot score them. All five detectors are therefore evaluated on the **same set of window ends**: those with a complete 2-h history. IF-1 is fitted as before but its threshold and its evaluation use this common set. The full-set IF-1 result of WP2b is reported next to it, and the number of test windows lost to the history requirement is reported.

### Data split for the sequence models

| Period | Role |
|---|---|
| 1 Feb – 18 Feb | fit the models |
| 19 Feb – 21 Feb (last 3 days of training) | early stopping of the LSTM autoencoders only |
| 22 Feb – 28 Feb (validation week) | alarm threshold, as for all detectors |
| March – August | test, used once per detector |

Sequences whose 2-h history reaches back into the fitting period are removed from the early-stopping set, so the two sets share no window. IF-seq and PCA-seq have no early stopping and are fitted on 1–21 Feb like IF-1.

**Change from WP1, disclosed:** WP1 planned to use the validation week also for early stopping. Using one week both to stop training and to set the threshold would make the validation errors smaller than on unseen normal data, and the threshold too low. The early-stopping period is therefore taken from the end of the training period instead. This change was made before any LSTM run.

### Model settings (fixed, not tuned)

No setting is selected by test results. Selecting by the reconstruction error on normal February data is not used either, because larger models always reconstruct better, including anomalies. Every value is fixed with a reason:

| Setting | Value | Reason |
|---|---|---|
| Sequence length | 12 windows (2 h); 120 minutes in step 5 | equal to the warning horizon |
| IF-seq | 200 trees, 256 samples per tree | same as IF-1 (Liu et al., 2008) |
| PCA-seq | 8 components | same bottleneck size as the LSTM autoencoder |
| LSTM-AE architecture | encoder LSTM (32 units) → linear bottleneck (8) → repeated over the sequence → decoder LSTM (32 units) → linear output per step | encoder–decoder reconstruction model of Malhotra et al. (2016); a bottleneck of 8 for 24 inputs forces compression and prevents copying the input; about 14 000 parameters for about 2 800 training sequences limits overfitting |
| Loss, optimiser | mean squared error over all steps; Adam, learning rate 0.001, batch size 64, gradient norm clipped at 1.0 | standard settings |
| Early stopping | at most 200 epochs; stop after 10 epochs without improvement on the early-stopping set; the best weights are restored | prevents memorising the training period |

### Anomaly score

- **Reconstruction models (PCA-seq, LSTM-AE):** mean squared reconstruction error of the **last window** of the sequence (the last 10 minutes in step 5). The earlier part of the sequence provides context. Averaging the error over the whole sequence was considered and rejected: a change in the last 10 minutes would weigh only 1/12 in the score, and the alarm would come later.
- **IF-seq:** the Isolation Forest score of the flattened sequence.
- All scores pass through the **unchanged** alarm logic (threshold Q3 + 3·IQR of the validation scores, exponential filter α = 0.3, alarm above 0.5) and the unchanged evaluation (events, false alarms per observed day, window metrics, ROC-AUC, PR-AUC, random baseline at the same exceedance rate).
- The per-feature reconstruction error of the last window is stored for every test window. It shows which signals the model could not reconstruct when it raised an alarm and is used in WP4 together with SHAP.

### Reproducibility and seeds

- Seeds are fixed for Python, NumPy and PyTorch; PyTorch runs in deterministic mode; the data loader uses its own seeded generator. The PyTorch version and the device (CPU or GPU) are printed with the results.
- Every detector with randomness (IF-1, IF-seq, both LSTM autoencoders) is run with **five seeds (42–46)**. Seed 42 gives the main result; the other four show the spread. No seed is selected by its result. PCA has no randomness.

### Expectations, written before the runs

1. **Seasonal shift.** WP2c showed that normal summer operation differs strongly from February. The autoencoders are trained on February only and may reconstruct summer operation poorly, which would raise many false alarms. If this happens, it is a finding about the data, not a reason to change the model.
2. **Temporal context.** Context may help only where a precursor develops over hours. Of the four failures, only failure 4 showed such a precursor (continuous load for about 17 h).
3. **Early warning.** Given the profiles of WP2b and WP2c, no detector is expected to warn early for failures 1–3.

### Implementation (code version 0.6.0)

| File | Content |
|---|---|
| `src/sequences.py` | complete-history window ends, window-feature sequences, one-minute signals with train-only scaling and in-sequence interpolation |
| `src/temporal_detectors.py` | `SequenceIForest`, `SequencePCA`, `LSTMAutoencoder` (PyTorch), deterministic seeding |
| `src/run_temporal.py` | builds the common inputs, runs the ladder with all seeds, evaluates every run with the unchanged alarm logic and evaluation, random baseline per detector |
| `notebooks/05_temporal_detectors.ipynb` | the WP3 run; outputs to `results/phase2/wp3/` |

### Verification on synthetic data (before the MetroPT-3 run)

- **Sequences:** on a hand-made series with a recording gap, every sequence contained exactly the 12 windows of its last 2 h, and no sequence spanned the gap. Missing minutes inside a one-minute sequence were filled by interpolation between the neighbouring minutes of the same sequence; no value after the sequence end was used.
- **Early-stopping split:** no window is shared between the fitting and the early-stopping sequences.
- **Reproducibility:** two trainings with seed 42 gave identical scores; seed 43 gave different scores.
- **Model size:** 13 856 parameters (24 inputs) and 10 797 parameters (5 one-minute signals).
- **End-to-end:** on the synthetic data set (known leaks), all five detectors detected all four synthetic failures, and the notebook ran without errors on CPU (about 8 min for all detectors and seeds).

### Later experiments (WP6, labelled as sensitivity analyses)

Other sequence lengths and model sizes, the 27-feature variant, and a combination of the Isolation Forest and LSTM autoencoder scores. These are reported in full, whatever their results, and do not replace the main results above.

---

## WP3 – Results on MetroPT-3 (14 Nov 2026)

Run: notebook `05_temporal_detectors`, code 0.6.0, PyTorch 2.14.1 on a Tesla T4 GPU (Google Colab), about 6 min for all detectors and seeds. No setting was changed after the run.

### Data

- 24 features (as fixed in WP2b). Sequences: 2 109 for fitting, 345 for early stopping, 861 validation, 18 844 test.
- The 2-h history requirement removes **8.9 %** of the test windows (20 683 → 18 844). On this common set, IF-1 (seed 42) gives 0.153 false alarms per observed day, compared with 0.181 on all test windows (WP2b).

### Main seed (42) and spread over seeds 42–46

| Detector | Detected | Early warnings | Median lead [min] | False alarms / observed day | Same, mean (median) over 5 seeds | Exceedance rate | Window F1 | ROC-AUC | PR-AUC | PR-AUC, mean over seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| if_1 | 4/4 | 0 | −15 | **0.153** | 0.915 (0.222) | 5.5 % | **0.611** | 0.962 | 0.554 | 0.490 |
| if_seq | 4/4 | 3 | 115 | 1.735 | 3.187 (2.934) | 63.3 % | 0.080 | 0.948 | 0.400 | 0.381 |
| pca_seq | 4/4 | 1 | −5 | 1.643 | – (one run) | 21.1 % | 0.236 | 0.959 | 0.415 | – |
| lstm_ae | 4/4 | 3 | 95 | 12.937 | 10.859 (10.561) | 58.0 % | 0.089 | 0.959 | 0.499 | 0.490 |
| lstm_ae_1min | 4/4 | 1 | −5 | 9.117 | 3.373 (2.101) | 24.9 % | 0.244 | **0.965** | **0.603** | 0.445 |

### Random baseline at each detector's exceedance rate (100 runs, same filter)

| Detector | Exceedance rate | Detected (mean) | Early warnings (mean) | Runs with 4/4 | False alarms / day |
|---|---|---|---|---|---|
| if_1 | 5.5 % | 1.13 | 0.11 | 1 % | 0.44 |
| if_seq | 63.3 % | 4.00 | 3.00 | 100 % | 19.0 |
| pca_seq | 21.1 % | 3.75 | 1.28 | 76 % | 7.2 |
| lstm_ae | 58.0 % | 4.00 | 2.99 | 100 % | 21.5 |
| lstm_ae_1min | 24.9 % | 3.87 | 1.67 | 88 % | 9.9 |

### Findings

1. **The seasonal shift dominates the sequence models (expectation 1 confirmed).** The median test score relative to the median validation score is 1.27 for IF-1 and IF-seq, 2.95 for PCA-seq, 5.11 for LSTM-AE-1min and **7.64 for LSTM-AE**. From June to August, IF-seq exceeds its threshold in 88–94 % of the windows and LSTM-AE in 58–71 %, IF-1 in at most 10 %. The per-feature errors of the LSTM autoencoder show why: in normal summer operation (control period) the reconstruction error of `load_ratio_6h` is about 50 times, that of the oil-temperature features 26–31 times the validation error. The model has learned February and reconstructs summer operation poorly, whether or not a failure is near.
2. **The early warnings of IF-seq and LSTM-AE are not better than chance.** Both alarm in more than half of the test period; random alarms at the same rate detect all four failures in 100 % of the runs and give three early warnings on average. Only IF-1 is clearly better than its random baseline (4/4 against 1.13/4 detected).
3. **Ranking ability is similar; the difference is calibration.** Threshold-free, all detectors rank failure windows above normal ones about equally well (ROC-AUC 0.948–0.965; PR-AUC averaged over seeds 0.38–0.49, chance 0.026). The deep models do not separate failure windows better than IF-1 — and they are not worse at it. They fail at the step after the score: a threshold learned on one February week does not transfer to summer.
4. **IF-1 is more seed-sensitive than reported so far.** Over seeds 42–46 its false alarms range from 0.153 to 2.835 per observed day (thresholds 0.635–0.674; exceedance 5.5–14.6 %). Earlier work packages reported seed 42 only. The cause is the same as in finding 1: much of the summer test data lies just below the threshold, so a small shift of the threshold changes the alarm rate strongly. All earlier IF results must be read with this spread.
5. **The LSTM autoencoder reached the epoch limit.** For all five seeds the best epoch was 196–200 of 200, so early stopping never triggered; the loss on the early-stopping period was still falling (about 0.18). Following the pre-registration this is kept. Training longer would fit February more closely and, given finding 1, would most likely increase the false alarms further.
6. **Temporal context (expectation 2):** IF-seq and LSTM-AE warn 2 h before failure 4 (and failures 2 and 3), but at their alarm rates this is reached by chance (finding 2). The data do not show whether context helps.
7. **Failures 1–3 (expectation 3):** no detector that is better than chance warns early.

### Answer to the WP3 question

Under one protocol with a model trained on February only, the deep sequence models **do not** give fewer false alarms or useful earlier warnings than the Isolation Forest on single windows; with the main seed they give about 11 to 85 times more false alarms. The step-by-step ladder locates the cause: the loss is already present when temporal context is added (IF-seq) and grows with reconstruction (PCA-seq, LSTM-AE). The detectors' ability to rank failure windows is similar; what fails is the transfer of a February threshold to summer operation. This is a property of the data (seasonal shift) interacting with the detectors' sensitivity to it, not a coding error: the same code detects all synthetic failures without false alarms (see verification above).

### Consequence

The open problem is no longer the detector but **adaptation to slow, normal change in operation** (concept drift). Any remedy changes the protocol for all detectors and must therefore be fixed before it is evaluated (next entry).

---

## WP3b – Adaptation to drift: pre-registered design (14 Nov 2026)

Written **before any drift-adaptation run on MetroPT-3**, after the WP3 results above.

### Question

WP3 showed that all detectors rank failure windows similarly well, but a model and threshold learned in February do not transfer to summer operation. Two questions follow, answered by two variants that change one thing each:

| Variant | Model | Threshold | Question |
|---|---|---|---|
| **static** | February (WP3) | February validation week (WP3) | – (WP3 result) |
| **A – rolling threshold** | February | recomputed every week from the last 7 days | is the threshold alone the problem? |
| **B – weekly retraining** | refitted every week on the 3 weeks before the last 7 days | from the last 7 days, with the new model | does the model also need to learn the new normal? |

Variant B repeats the February design every week: 3 weeks to fit the model (the last 3 days of them for early stopping of the LSTM autoencoders), then 1 week for the threshold. The scaler is refitted together with the model, on the fitting weeks. The features stay frozen (24 features of WP2b); all other settings of WP3 are unchanged.

### Schedule

- Updates at 00:00 every 7 days, starting one week after the test period begins: 8 March, 15 March, …, 30 August 2020 (26 updates; every update is on a Sunday).
- Before the first update (1–8 March) both variants use the static model and threshold.
- A model and threshold set at an update are used until the next update.
- If the data in a period are too few — fewer than 2 days of windows (288) for the threshold, or fewer than 7 days of windows (1 008) for fitting — the previous model and threshold are kept. Recording gaps make this necessary.

### Which data count as normal

The new data are unlabelled, so the windows used to fit and to set the threshold may contain a developing failure. Two rules, both causal:

1. **Reported failures that are over are excluded.** At an update at time *u*, windows in [start − 2 h, end] of every reported failure whose end lies before *u* are removed from the fitting and threshold data (for sequences: every sequence that contains such a window). This is what a maintenance team knows at time *u*: failures that have been repaired and reported. A failure that is still going on at *u*, or has not started yet, is not known and is not excluded.
2. **Robust statistics.** The threshold Q3 + 3·IQR is robust to a minority of anomalous windows in the week used to compute it.

**Rule considered and rejected:** excluding the windows on which the detector itself raised an alarm. For a detector that alarms in most of the summer (LSTM-AE: 58 % of the windows in WP3), this keeps only the windows that look like February, so the model and threshold could never adapt; the rule reinforces itself.

### Evaluation

- Alarms: score above the threshold valid at that time, then the unchanged low-pass filter over the whole test period.
- The unchanged event-level evaluation, on the same common window ends as WP3, with a random baseline at each variant's exceedance rate.
- ROC-AUC and PR-AUC are still reported, but in variant B the scores of different weeks come from different models and are less comparable across the test period.
- All five detectors of the WP3 ladder, five seeds each (PCA: one), main result seed 42.

### Expectations, written before the runs

1. Both variants should reduce the false alarms of the sequence models strongly; variant B more than A for the autoencoders, whose summer errors are far above February (WP3, finding 1).
2. **Risk of adaptation:** a failure that develops slowly over days can enter the threshold week (A, B) or the fitting weeks (B) before it is reported, and can then look normal. If detections or lead times get worse, this is the likely cause and will be reported as such.
3. Whether any variant gives early warnings better than its random baseline is open.

### Implementation (code version 0.7.0)

| File | Content |
|---|---|
| `src/drift.py` | update schedule, exclusion of reported past failures, variants A and B per detector and seed, evaluation with a time-varying threshold, resumable run over all detectors and seeds |
| `src/run_temporal.py` | now also keeps the unscaled features and one-minute signals, needed to refit the scaler in variant B |
| `notebooks/06_drift_adaptation.ipynb` | the WP3b run; outputs to `results/phase2/wp3b/` |

One technical rule was added during implementation: a weekly LSTM refit also needs at least one sequence in each of its fitting and early-stopping parts; otherwise the previous model is kept, like any update with too few data.

### Verification on synthetic data (before the MetroPT-3 run)

- **Causality:** the data after 1 June were replaced by random values; all scores and thresholds of variants A and B up to 1 June stayed identical, and those after 1 June changed. No update uses data from after its own time.
- **Exclusion of past failures:** at the update of 31 May, exactly the windows of failures 1 and 2 (both over) were excluded; failure 3 (not yet started) was not.
- **Schedule:** 26 updates from 8 March to 30 August, all applied on the synthetic data.
- **Resume:** a second run read all stored intermediate results and gave identical tables.
- End-to-end run of the notebook in a short test mode (one seed, three epochs; not used for results).

### Not part of this step

Other update intervals, other window lengths, warm-starting the LSTM from the previous week's weights, or exclusion rules based on the detector's own alarms. Such variants may be reported later as sensitivity analyses, labelled as such.

---

## WP3b – Results on MetroPT-3 (14 Nov 2026)

Run: notebook `06_drift_adaptation`, code 0.7.0, PyTorch 2.14.1 on a Tesla T4 GPU, 71 min. All 26 weekly updates were applied for every detector (smallest threshold week 400 windows, smallest fitting period 1 598 sequences). **The static variant reproduced the WP3 results exactly for every detector and seed** (e.g. IF-1 seed 42: 0.153 false alarms per observed day; LSTM-AE seed 42: 12.937).

### Over all seeds (42–46; PCA one run)

| Detector | Variant | Detected (mean / min) | Early warnings (mean) | False alarms / observed day: mean (median, max) | Window F1 (mean) |
|---|---|---|---|---|---|
| if_1 | static | 4.0 / 4 | 0.6 | 0.915 (0.222, 2.835) | 0.551 |
| if_1 | A | 1.2 / 1 | 0.0 | 0.130 (0.015, 0.397) | 0.086 |
| if_1 | B | 1.6 / 1 | 0.0 | 0.240 (0.122, 0.512) | 0.108 |
| if_seq | static | 4.0 / 4 | 2.2 | 3.187 (2.934, 4.745) | 0.097 |
| if_seq | A | 0.0 / 0 | 0.0 | 0.251 (0.214, 0.397) | 0.000 |
| if_seq | B | 3.2 / 3 | 0.8 | 0.512 (0.504, 0.650) | 0.288 |
| pca_seq | static | 4 | 1 | 1.643 | 0.236 |
| pca_seq | A | 4 | 1 | 0.925 | 0.331 |
| pca_seq | B | 3 | 1 | 0.718 | 0.079 |
| lstm_ae | static | 4.0 / 4 | 3.0 | 10.859 (10.561, 13.977) | 0.085 |
| lstm_ae | **A** | **4.0 / 4** | 1.0 | **1.188** (1.108, 1.643) | 0.264 |
| lstm_ae | B | 2.4 / 2 | 1.0 | 1.469 (1.651, 1.773) | 0.047 |
| lstm_ae_1min | static | 4.0 / 4 | 1.0 | 3.373 (2.101, 9.117) | 0.420 |
| lstm_ae_1min | **A** | **4.0 / 4** | 1.0 | **0.680** (0.543, 1.460) | **0.496** |
| lstm_ae_1min | B | 1.2 / 1 | 0.6 | 0.634 (0.428, 1.192) | 0.078 |

Random baseline at the exceedance rate of the main seed: LSTM-AE-A (16.3 %) 3.38/4 detected, 4.31 false alarms per day; LSTM-AE-1min-A (8.5 %) 2.05/4 detected, 5 % of runs with 4/4, 1.10 false alarms per day.

### Findings

1. **Variant A removes most of the WP3 problem for the reconstruction models.** False alarms of the LSTM autoencoder drop from 10.9 to 1.2 per day, of the one-minute LSTM autoencoder from 3.4 to 0.68, and both keep **4/4 detections for every seed**. Both are now clearly better than their random baselines (4/4 against 3.38/4 and 2.05/4).
2. **Variant A breaks the Isolation Forests.** IF-1 detects 1–2 failures, IF-seq none. The reason is the size of the margin: Isolation Forest scores are bounded and the failure windows lie only about 10–20 % above the February threshold, so a threshold that rises with summer operation passes over them. The reconstruction errors of the autoencoders during a failure are 10–50 times the threshold (WP3: up to several thousand times the validation error for `load_ratio_6h`), so they survive the rising threshold. **The detector and the way its threshold is maintained cannot be chosen independently.**
3. **Variant B is worse than A for every detector (expectation 2 confirmed).** Weekly retraining loses detections (LSTM-AE 2.4/4, LSTM-AE-1min 1.2/4, IF-1 1.6/4) without fewer false alarms than A. Failure 1 is missed by every retrained autoencoder. Retraining on the latest weeks also teaches the model recent unusual operation (for example the long high-load episodes in May), which then no longer stands out. Threshold-free metrics confirm that B's scores are not comparable across weeks (ROC-AUC 0.19–0.91), as noted in the design.
4. **Threshold weeks that contain an ongoing failure** (not yet reported, so not excluded) give very high thresholds for the following week: LSTM-AE-A 32.6 after 24 May and 150.0 after 7 June (normal range 2–8). This did not cost a detection here, because the failure had already been detected in the week before, but a second failure in the same week would be missed. This is the adaptation risk named in expectation 2.
5. **Failure 4: the sequence models alarm about 14 h before the reported start.** For the main seed, the alarm episode that covers failure 4 begins 14.8 h (LSTM-AE static), 13.8 h (LSTM-AE-A), 14.5 h (PCA-seq static) and 13.8 h (PCA-seq-A) before the reported start, i.e. almost as soon as data resume after the recording gap (WP2b: the compressor runs continuously under load from at least 17 h before). IF-1 does not alarm before the start in any variant. Because the evaluation counts lead time only from 2 h before the start, this appears as +120 min in the tables. It is one failure and must not be generalised, but it is the only precursor in the data that any detector caught, and only the models that see a 2-h sequence caught it.
6. **Early warnings for failures 1–3:** none in variant A or B that is better than chance (expectation 3 confirmed).

### Answer after WP3 and WP3b

- With a February model and February threshold, the deep models are far worse than the Isolation Forest (WP3).
- With a rolling threshold, the LSTM autoencoders are **competitive** with the static Isolation Forest: all four failures in every seed, 0.68 (one-minute input) and 1.19 false alarms per day on average, against 0.92 on average (median 0.22) for IF-1 static, whose result varies strongly between seeds. The best single result is still IF-1 static with seed 42 (0.153 per day, window F1 0.611).
- Neither family gives reliable early warnings, except the sequence models for failure 4.
- Retraining the model weekly does not help; adapting the threshold is enough and safer.

### Configurations carried forward (decided now, before WP4 and WP6)

1. **IF-1 static** — the simple reference.
2. **LSTM-AE-1min with variant A** — the best deep configuration (lowest mean false alarms and highest window F1 of the deep models, 4/4 in every seed).
3. **LSTM-AE with variant A** — same input as IF-1, for the explanation comparison in WP4.

This choice uses the test results and is therefore a **post-hoc** selection; it is disclosed here and all other variants remain reported in the tables above.

---

## WP4 – Explanations of the alarms: pre-registered design (14 Nov 2026)

Written **before any explanation was computed on MetroPT-3**.

### Questions

1. Which signals drive the alarms of each configuration: at the detection of each failure, in the early alarm before failure 4, and in the false alarms?
2. Are the explanations physically plausible for an air leak, or do they point to seasonal operation?
3. Are they stable across seeds, and do the two model families agree?
4. Which removed feature drove the early alarm of the 36-feature Isolation Forest before failure 4 (open question from WP2)?

### Configurations explained

The three configurations carried forward from WP3b, plus one reference for question 4:

| Configuration | Model | Threshold and alarms |
|---|---|---|
| IF-1 static | Isolation Forest, 24 features, trained 1–21 Feb | February threshold (WP3) |
| LSTM-AE-A | LSTM autoencoder, 2-h sequences of the 24 features, trained on February | rolling threshold, variant A (WP3b) |
| LSTM-AE-1min-A | LSTM autoencoder, 2-h sequences of 5 one-minute signals | rolling threshold, variant A |
| IF-36 (question 4 only) | Isolation Forest, all 36 window statistics, trained 1–21 Feb | February threshold |

In variant A the model is the February model; only the threshold changes. The explanations therefore describe the February models.

### Methods

| Method | Used for | What it gives |
|---|---|---|
| **TreeSHAP** (Lundberg et al., 2020) | Isolation Forests | exact Shapley values (Lundberg & Lee, 2017) of the mean path length in the trees; reference = the training data (February) stored in the trees. A **shorter** path means **more anomalous**, so a **negative** value means the feature pushes the window towards an alarm. Contributions are reported with the sign reversed (positive = towards alarm). |
| **Reconstruction-error decomposition** | LSTM autoencoders | the score is the mean of the per-feature squared errors of the last window (last 10 minutes for the one-minute model), so the per-feature errors add up exactly to the score |
| **Occlusion** (common check for all models) | all configurations | the features of one group (all 12 windows of the sequence, or all 120 minutes of a signal) are replaced by their February training median; the drop of the score is the group's contribution. Same method for every model, so the families can be compared directly. |

The reconstruction error of a feature is not necessarily its cause: the model compresses all features into 8 numbers, so one unusual feature can increase the error of others. Occlusion tests this directly.

### Signal groups

Every feature is assigned to the sensor it is computed from, so the four groups exist for both input types:

| Group | Window features (24) | One-minute signal |
|---|---|---|
| Load cycle | `Motor_current_mean/std/max`, `load_ratio`, `load_ratio_1h`, `load_ratio_6h`, `n_load_starts`, `rest_run_max_min` | `Motor_current` |
| Pressure | `TP2_mean/std/max`, `TP3_mean/std/min/max`, `tp2_tp3_max_diff` | `TP2`, `TP3` |
| H1 | `H1_mean/std/min/max` | `H1` |
| Oil temperature | `Oil_temperature_mean/std/min/max` | `Oil_temperature` |

Results are reported per feature and per group.

### Alarm windows explained (main seed 42)

1. **Detection:** for every configuration and failure, the first alarm in [start − 2 h, end].
2. **Failure 4, early alarm:** the first window of the alarm episode that covers failure 4 (about 14 h before the start for LSTM-AE-A; WP3b finding 5), and for comparison the same window in the other configurations.
3. **False alarms:** the first window of the **10 longest** false-alarm episodes of each configuration (all of them if there are fewer).
4. **Question 4:** the first alarm of IF-36 before failure 4 (+120 min), and the same window explained in IF-1.
5. **Summary:** mean contribution per group over all alarm windows, separately for alarms inside [start − 2 h, end] of a failure and for false alarms.

### Criteria, fixed before the results

- **Physical plausibility.** An air leak makes the compressor run under load longer and rest less, and lowers the pressure build-up: contributions of the load-cycle and pressure groups. An explanation dominated by oil temperature points to seasonal operation (WP3, finding 1), not to a leak.
- **Agreement of methods:** share of explained alarms whose largest group is the same for the model-specific method and for occlusion.
- **Stability across seeds:** the explanations of items 1–3 are recomputed for seeds 43–46; reported as the share of alarms whose largest group is the same as for seed 42. For seeds 43–46 the same windows are explained, even where that seed did not alarm.
- **Agreement of models:** share of the detection windows (item 1) where IF-1 and the two autoencoders name the same largest group (occlusion).

### Expectations, written before the results

1. The detection alarms are driven by the load cycle (the compressor is loaded almost all the time during a failure; WP2b).
2. The early alarm before failure 4 is driven by the load cycle, in particular `load_ratio_6h` (continuous load for about 17 h; WP2b).
3. A large share of the false alarms is driven by oil temperature (seasonal shift).
4. The early alarm of IF-36 before failure 4 is driven by `TP2_min` or `Motor_current_min` (whether the compressor rests within a window; WP2).

### Implementation

`shap` is added to `requirements.txt` (version printed in the notebook). `src/drift.py` gets a function `rolling_thresholds` that computes variant A alone (no change of results: on synthetic data the refactored code gave identical scores and thresholds to version 0.7.0).

### Implementation (code version 0.8.0)

| File | Content |
|---|---|
| `src/explain.py` | TreeSHAP for Isolation Forests, reconstruction-error decomposition, occlusion, sensor groups, selection of the explained alarm windows |
| `src/run_explain.py` | builds the configurations exactly as in WP3 / WP3b (same alarms) and explains windows |
| `notebooks/07_explanations.ipynb` | the WP4 run; outputs to `results/phase2/wp4/` |

### Verification on synthetic data (before the MetroPT-3 run)

- **Additivity:** for the Isolation Forest, the anomaly score recomputed from the TreeSHAP values (mean path length of the training data minus the contributions, then `2^(-path/c(256))`) equals the model score; for both autoencoders the per-feature contributions add up to the score (all to numerical precision).
- The refactored rolling threshold (`rolling_thresholds`) reproduced the scores and thresholds of version 0.7.0 exactly.
- End-to-end run of the notebook in a short test mode (three epochs; not used for results).
- Observation for the interpretation: groups with more features (pressure: 8 of 24 features; 16 of 36 in IF-36) collect many small contributions. Per-feature results are therefore always reported next to the group results.

---

## WP4 – Results on MetroPT-3 (14 Nov 2026)

Run: notebook `07_explanations`, code 0.8.0, shap 0.54.1, PyTorch 2.14.1 on a Tesla T4 GPU. **The explained alarms are the reported ones:** false alarms per observed day 0.153 (IF-1), 0.970 (LSTM-AE-A), 1.460 (LSTM-AE-1min-A), identical to WP3 / WP3b.

### Which group drives the alarms (share of alarm windows in which the group is the largest)

| Configuration | Alarms | Windows | Model-specific method | Occlusion | Methods agree (all alarms) | Same largest group with seeds 43–46 (model-specific / occlusion) |
|---|---|---|---|---|---|---|
| IF-1 | near a failure | – | load cycle 100 % | load cycle 89 %, pressure 11 % | 89 % | 95 % / 70 % |
| IF-1 | false | – | load cycle 99 % | load cycle 88 %, pressure 11 % | | |
| LSTM-AE-A | near a failure | – | load cycle 100 % | load cycle 100 % | 97 % | 97 % / 90 % |
| LSTM-AE-A | false | – | load cycle 89 %, oil temperature 9 % | load cycle 87 %, oil temperature 12 % | | |
| LSTM-AE-1min-A | near a failure | – | oil temperature 99 % | H1 97 % | **14 %** | **62 % / 38 %** |
| LSTM-AE-1min-A | false | – | pressure 52 %, oil temperature 47 % | H1 79 %, pressure 17 % | | |

All alarm windows: IF-1 997, LSTM-AE-A 3 027, LSTM-AE-1min-A 1 327.

### Findings

1. **Detections are driven by the load cycle (expectation 1 confirmed for IF-1 and LSTM-AE-A).** IF-1: `load_ratio`, `Motor_current_mean` and `TP2_mean` lead at all four failures. LSTM-AE-A: `load_ratio_6h` and `load_ratio_1h` lead at failures 1 and 4; at failures 2 and 3, `H1_max` and `load_ratio_1h` are about equal (occlusion names H1 at failure 3). Both methods agree on every explained window of these two models, and the explanations hardly change with the seed.
2. **The early alarm before failure 4 is driven by `load_ratio_6h` and `load_ratio_1h` (expectation 2 confirmed).** At the first window of the episode (13.8 h before the reported start), these two features make up 74 % of the LSTM-AE-A score (4.2 and 3.2 of 10.0). IF-1 sees the same features in the same window (`load_ratio`, `load_ratio_6h`, `load_ratio_1h` lead) but stays below its threshold. The early warning is therefore the continuous load found in WP2b, and the sequence model alarms on it while the single-window model does not.
3. **The false alarms are not seasonal; they look like failures (expectation 3 not confirmed).** For IF-1 and LSTM-AE-A, 87–99 % of the false-alarm windows are driven by the load cycle, the same signals as the detections; oil temperature leads in only 9–12 % (LSTM-AE-A, mostly in early March). The longest false-alarm episodes (18–21 May, 29 March, 12 March, 12 April, 13 May) coincide with the long high-load episodes already seen in the EDA. The models cannot distinguish these episodes from the beginning of a leak, and the data contain no information on whether they were harmless high demand or unreported minor leaks.
4. **The one-minute autoencoder cannot be explained reliably.** Its two methods agree in only 14 % of the alarm windows: the reconstruction error is largest for oil temperature, but removing H1 lowers the score most. Across seeds, the largest group stays the same in only 62 % (model-specific) and 38 % (occlusion) of the explained windows. Occlusion also gives negative contributions for motor current and pressure: replacing a loaded motor-current sequence by the February median (a resting compressor) creates an input that never occurs, and the error rises. By the criteria fixed before the run (agreement of methods, stability across seeds), its explanations fail, although its alarm performance was the best of the deep models (WP3b).
5. **Question 4 answered (expectation 4 confirmed).** The early alarm of IF-36 120 min before failure 4 is driven by `Motor_current_min` (0.742), `DV_electric_active` (0.502) and `MPG_active` (0.388): all three record that the compressor did not rest within the window, and all three were removed in WP2 (`Motor_current_min` by the variability rule R2, the digital signals as redundant with `load_ratio`). In the same window IF-1 scores 0.655, just below its threshold (0.674). Together with WP2b (`load_run_max_min` removed as redundant), this shows a consistent pattern: the rules, decided on normal February data, removed exactly the features that encode **uninterrupted load**, the only precursor found in the data. The WP6 ablation that re-adds such a feature is therefore well motivated; it remains a post-hoc analysis.
6. **Model agreement on the detections:** IF-1 and LSTM-AE-A name the same largest group (load cycle) at failures 1, 2 and 4; at failure 3 LSTM-AE-A names H1. The one-minute model names H1 everywhere (finding 4).

### Consequences

- The explanations of IF-1 and LSTM-AE-A are consistent, stable and physically plausible: both models respond to the load cycle, i.e. to what an air leak does to a compressor.
- Their false alarms share the same explanation, so better feature engineering or explanation will not remove them; they are a limit of what the signals can show.
- For the one-minute autoencoder there is a trade-off between alarm performance and explainability.

---

## WP6 – Sensitivity analyses: pre-registered design (14 Nov 2026)

Written **before any WP6 run**. Every variant changes **one** setting of a main configuration; all other settings stay as in WP3 / WP3b. All variants are reported, whatever their result, and none replaces a main result.

### Main configurations and the claim being tested

| Configuration | Model | Threshold |
|---|---|---|
| IF-1 static | Isolation Forest, 24 features | February validation week |
| LSTM-AE-A | LSTM autoencoder, 2-h sequences of the 24 features | rolling, weekly (WP3b variant A) |
| LSTM-AE-1min-A | LSTM autoencoder, one-minute signals (part 1 only) | rolling, weekly |

**Claim from WP3b:** *both IF-1 static and LSTM-AE-A detect all four failures, with false-alarm rates of the same order (seed means 0.92 and 1.19 per observed day).* A variant **supports** the claim if both configurations still detect at least 3.5 of 4 failures on average over the seeds and their mean false-alarm rates differ by less than a factor of 3; otherwise it **contradicts** it. This rule is fixed now.

### Part 1 – Alarm logic and evaluation (same scores, no retraining)

| Setting | Main | Variants |
|---|---|---|
| IQR factor *k* of the threshold Q3 + *k*·IQR | 3 | 2, 4 |
| Filter constant α | 0.3 | 0.2, 0.5 |
| Warning horizon in the evaluation | 2 h | 1 h, 4 h |

One setting at a time. For variant A the factor *k* is also used for the weekly thresholds. The horizon changes only the evaluation (which alarms count as detections and which as false alarms), not the alarms.

### Part 2 – Inputs (retrained)

| Variant | Change | Status |
|---|---|---|
| **+ uninterrupted load** | the 24 features plus `load_run_max_min` and `Motor_current_min`, the two removed features that record uninterrupted load (WP2b, WP4 finding 5) | **post-hoc**: motivated by the test results of WP2b and WP4 |
| **+ physics rates** | the 27-feature set of WP2c | planned in WP2c |
| **frozen segments kept** | no removal of frozen logging segments | planned in WP1 |

For IF-1 static and LSTM-AE-A.

### Part 3 – LSTM autoencoder settings (retrained, LSTM-AE-A only)

| Setting | Main | Variants |
|---|---|---|
| Sequence length | 12 windows (2 h) | 6 (1 h), 24 (4 h) |
| Size (LSTM units / bottleneck) | 32 / 8 | 16 / 4, 64 / 16 |

A different sequence length changes the set of windows with a complete history; each variant is evaluated on its own set, and the number of test windows is reported.

### Part 4 – Combining IF-1 and LSTM-AE-A

Both alarm on the same window ends. Before the filter, a window exceeds:

- **AND (2 out of 2):** if both detectors exceed their thresholds;
- **OR (1 out of 2):** if at least one does.

Then the unchanged filter and evaluation. AND is the usual way to reduce false alarms with two independent detectors; OR shows the cost of the opposite choice.

### Common to all parts

- Seeds 42–46 for every configuration and variant (Part 4 pairs seed *s* of IF-1 with seed *s* of LSTM-AE-A); main values and seed means reported; random baseline at the exceedance rate of the main seed.
- **Not included:** the alternative date of failure 4 given by Barros (2020) (17 July instead of 15 July): the thesis gives only a date, not start and end times, so a window cannot be defined without inventing them.

### Expectations, written before the runs

1. *k* and α: lower values raise both detections and false alarms; the claim holds for all values.
2. Evaluation horizon: with 4 h, more alarms before failure 4 count as early warnings; with 1 h fewer.
3. **+ uninterrupted load:** IF-1 may regain the early alarm before failure 4 (as IF-36 had it), at the price of more false alarms in the long high-load episodes (WP4 finding 3).
4. **+ physics rates:** slightly worse, as in WP2c.
5. **Frozen segments kept:** in WP1 this changed the number of false-alarm episodes little (0.637 instead of 0.641 per day) but lowered the window precision, because a frozen segment produces one long false alarm. The same pattern is expected here.
6. LSTM settings: moderate effects; the claim holds.
7. AND gives the fewest false alarms of all configurations; it may lose a detection.

### Implementation (code version 0.9.0)

| File | Content |
|---|---|
| `src/sensitivity.py` | the list of variants, scores computed once per input / model settings / seed and stored, alarm logic with *k* and α, evaluation with the horizon, AND / OR combination, the pre-registered claim check |
| `src/preprocessing.py` | `PreprocessConfig.force_features`: features kept in addition to the selected ones (for the post-hoc variant) |
| `src/run_temporal.py`, `src/drift.py` | LSTM size and the IQR factor of the rolling threshold can be set (defaults unchanged) |
| `notebooks/08_sensitivity.ipynb` | the WP6 run; outputs to `results/phase2/wp6/` |

Verification on synthetic data: every variant ran end-to-end in a short test mode (one seed, three epochs; not used for results); changing *k* changed the exceedance rate and the thresholds, changing the horizon changed only the evaluation, and the "+ uninterrupted load" and "+ physics rates" inputs had 2 and 3 more features than the main input.

### Run 1 rejected: programming error found by the reproduction check (14 Nov 2026)

The first run of notebook 08 (code 0.9.0) reproduced IF-1 exactly (seed 42: 0.153 false alarms per observed day) but **not** the two autoencoders with the rolling threshold (LSTM-AE-A seed 42: 0.779 instead of 0.970; LSTM-AE-1min-A: 1/4 instead of 4/4 detected). Their threshold-free metrics were identical to WP3 (PR-AUC 0.490 and 0.445), so the scores were correct and the error had to be in the rolling threshold.

**Cause:** in version 0.9.0, the new IQR factor `k` of `rolling_thresholds` had the same name as the loop counter over the weekly updates, so the weekly thresholds were computed with factors 0, 1, 2, … instead of 3. Versions 0.7.0 (WP3b) and 0.8.0 (WP4) are not affected: they did not have this parameter (WP4 reproduced WP3b exactly).

**Correction (code 0.9.1):** the counter was renamed. On synthetic data, variants static, A and B again equal version 0.7.0 exactly for IF-1, LSTM-AE and LSTM-AE-1min, and the main variant of WP6 equals variant A of WP3b. Notebook 08 now checks before any table that the main variant reproduces the reported seed-42 results, and states clearly if it does not.

The results of run 1 are **not used**; they are kept in `drafts/phase2_runs/wp6/_raw/run1_rejected/` for the record. No design decision was changed.

---

## WP6 – Results on MetroPT-3 (15 Nov 2026)

Run: notebook `08_sensitivity`, code 0.9.1, PyTorch 2.14.1 on a Tesla T4 GPU, 25 min. **Reproduction check passed:** the main variant gives exactly the reported seed-42 results (IF-1 4/4 and 0.153; LSTM-AE-A 4/4 and 0.970; LSTM-AE-1min-A 4/4 and 1.460 false alarms per observed day).

Runs not used (kept in `drafts/phase2_runs/wp6/_raw/`): run 1 (code 0.9.0, programming error, see above); run 2 (the old code file 0.9.0 was uploaded again); runs 3 and 4 (code 0.9.1 on a different GPU, see "Unplanned observation" below). The reproduction check rejected each of them.

### Means over seeds 42–46 (detected of 4 / false alarms per observed day)

| Part | Variant | IF-1 static | LSTM-AE-A | LSTM-AE-1min-A | Supports the claim |
|---|---|---|---|---|---|
| – | **main** | 4.0 / 0.915 | 4.0 / 1.188 | 4.0 / 0.680 | yes (ratio 1.3) |
| 1 | k = 2 | 4.0 / **7.228** | 4.0 / 1.233 | 4.0 / 1.126 | **no** (ratio 5.9) |
| 1 | k = 4 | **2.2** / 0.079 | 4.0 / 1.097 | 3.8 / 0.352 | **no** (IF-1 misses failures) |
| 1 | α = 0.2 | 4.0 / 0.460 | 4.0 / 0.825 | 4.0 / 0.411 | yes |
| 1 | α = 0.5 | 4.0 / 2.829 | 4.0 / 2.273 | 4.0 / 1.481 | yes |
| 1 | horizon 1 h | 4.0 / 0.917 | 4.0 / 1.188 | 4.0 / 0.682 | yes |
| 1 | horizon 4 h | 4.0 / 0.915 | 4.0 / 1.188 | 4.0 / 0.680 | yes |
| 2 | + uninterrupted load (post-hoc) | 4.0 / 0.738 | 4.0 / 1.114 | – | yes |
| 2 | + physics rates | 4.0 / 0.995 | 4.0 / 0.708 | – | yes |
| 2 | frozen segments kept | 4.0 / 0.874 | 4.0 / 1.055 | – | yes |
| 3 | sequence 6 | – | 4.0 / 0.885 | – | yes |
| 3 | sequence 24 | – | 4.0 / 1.124 | – | yes |
| 3 | size 16 / 4 | – | 4.0 / 1.172 | – | yes |
| 3 | size 64 / 16 | – | 4.0 / 0.975 | – | yes |

**The claim is supported in 12 of 14 variants.**

Part 4, combination (means over seeds): **AND** 4.0 / 0.451 (median 0.199, maximum 1.047, window F1 0.574); **OR** 4.0 / 1.644.

### Findings

1. **The two contradictions both come from IF-1 and the IQR factor (expectation 1 not confirmed).** With *k* = 2 the Isolation Forest raises 7.2 false alarms per day; with *k* = 4 it detects no failure for seeds 42 and 43 and 2.2 of 4 on average. The LSTM autoencoder with the rolling threshold stays at 4/4 and 1.10–1.23 false alarms per day for all three values. This is the margin effect of WP3b seen from the other side: the Isolation Forest scores of failures lie close to the threshold, so its result depends strongly on *k* (and on the seed), whereas the reconstruction errors lie far above any reasonable threshold. **The claim "same order" holds only at *k* = 3; the LSTM autoencoder is the more robust of the two.**
2. **Filter constant:** α = 0.2 halves the false alarms of IF-1 (0.46) and lowers those of LSTM-AE-A (0.83) with all failures detected, at the cost of alarms 20 min later; α = 0.5 roughly doubles to triples them. The claim holds for all values.
3. **Evaluation horizon (expectation 2 confirmed):** detections and false alarms hardly change; the lead time of LSTM-AE-A before failure 4 is 60, 120 and 240 min for horizons of 1, 2 and 4 h, i.e. always the full horizon, in line with the 14-h episode (WP3b).
4. **+ uninterrupted load (post-hoc; expectation 3 confirmed in its first part).** With `load_run_max_min` and `Motor_current_min` added, **IF-1 warns 120 min before failure 4 for all five seeds** (main: seeds 45 and 46 only, 80 min for seed 44, 20 min late for seeds 42 and 43). The false alarms do not rise on average (0.738 against 0.915) and vary less between seeds (0.34–1.51 against 0.15–2.84), but the median is higher (0.657 against 0.222). For LSTM-AE-A the detections and false alarms are unchanged and PR-AUC rises from 0.490 to 0.584. This supports the WP4 conclusion that the selection rules removed the features carrying the only precursor; as a post-hoc result on one failure it is reported, not adopted as the main configuration.
5. **+ physics rates:** IF-1 slightly worse (0.995), as in WP2c; LSTM-AE-A better (0.708 against 1.188). Expectation 4 holds for IF-1 only.
6. **Frozen segments kept (expectation 5 confirmed, and a stronger effect for the autoencoder).** IF-1: false-alarm episodes similar (0.874), window F1 lower (0.450 against 0.551). LSTM-AE-A, in all five seeds: (a) an alarm 120 min "before" failure 1 that is raised on the frozen logger data of 17 April, i.e. a **spurious early warning**; (b) failure 3 is detected **2 300 min (38 h) after its start** instead of 10 min: the frozen segment of 26–28 May lies in the week used for the threshold, the threshold becomes very high, and the failure is only detected after the next weekly update; (c) PR-AUC falls from 0.490 to 0.316 and window F1 from 0.264 to 0.147. Removing frozen segments is therefore necessary, most of all with an adaptive threshold.
7. **LSTM settings (expectation 6 confirmed):** all four variants detect 4/4 for every seed, with 0.89–1.17 false alarms per day.
8. **Combination (expectation 7 confirmed, without a lost detection).** AND detects all four failures for every seed with 0.451 false alarms per day on average, about half of IF-1 alone (0.915) and less than half of LSTM-AE-A alone (1.188), and it has the highest mean window F1 (0.574). It is limited by IF-1: it does not give the early alarm before failure 4 for the seeds where IF-1 does not (main seed: −20 min). OR keeps that early alarm but has the most false alarms (1.644).

### Unplanned observation: a different GPU changes the results as much as a different seed

Runs 3 and 4 used the correct code on an NVIDIA A100 instead of the Tesla T4. IF-1 was identical (it does not use the GPU). The autoencoders differed per seed (LSTM-AE-A seed 42: 0.948 instead of 0.970; LSTM-AE-1min-A seed 42: 0.145 instead of 1.460) but not in their conclusions: 4/4 detections for every seed, mean false alarms 1.003 (T4: 1.188) and 0.705 (T4: 0.680). Fixed seeds therefore make the results reproducible on the same hardware and library versions only; the spread over seeds is the appropriate measure of uncertainty, and the hardware is stated with every result. This observation was not planned and is reported as such.

### Conclusions after WP6

- The main result — both families detect all four failures, with false alarms of the same order — is stable against the filter constant, the evaluation horizon, the input variants and the LSTM settings, but **not** against the IQR factor of the Isolation Forest.
- The LSTM autoencoder with a rolling threshold is less sensitive to the threshold factor and to the seed than the Isolation Forest.
- Requiring both detectors to agree (AND) gives the fewest false alarms without losing a detection.
- Frozen logging segments must be removed; with an adaptive threshold they delay a detection by more than a day and create a spurious early warning.

---

## WP5 – Validation with unit tests and simulated scenarios: pre-registered design (15 Nov 2026)

Written **before the simulator was run through the detectors**. On MetroPT-3 only four failures are known and the truth about every other episode is unknown (WP4, finding 3). A simulation gives data in which the truth is known exactly, so the pipeline can be tested against expected outcomes. The scenarios test **the method and the code, not the real compressor**: the simulator is a simplified model and its numbers must not be read as predictions for MetroPT-3.

### Part A – Unit tests (`tests/`, run with `pytest`)

Small tests with hand-made inputs and known answers for every building block: frozen-segment detection, gap-aware windows, chronological split and train-only scaling, threshold and low-pass filter (including the reset at gaps), event-level evaluation (lead time, false-alarm episodes, observed days), cycle features, feature-selection rules, sequences (no sequence across a gap, interpolation without future data), rolling threshold (update schedule, exclusion of past failures, causality, **the IQR factor is used** — the error of WP6 run 1), random baseline, and additivity of the explanations.

### Part B – Simulator (`src/synthetic.py`)

A minimal physical model of the air production unit at the 10-s sampling of MetroPT-3, with the same 15 signals:

- reservoir pressure from the mass balance: charging while the compressor is loaded, outflow by consumption and by a leak, both proportional to the pressure;
- two-point control: the compressor loads below a lower pressure limit and unloads above an upper limit;
- motor current, compressor pressure, oil temperature (first-order heating under load and cooling towards the ambient temperature) and the digital signals follow from the compressor state; the low-pressure switch (LPS) is active below 7 bar;
- consumption with a daily pattern and noise.

Timeline of every scenario: 1 February – 10 April 2020 (training 1–21 Feb, validation 22–29 Feb, test from 1 March, as on the real data; the dates of the real failures are avoided). All scenarios share the same random numbers, so February is identical in all of them and differences come from the injected event only.

### Part C – Scenarios and pass criteria (fixed now)

Detectors: threshold-rule baseline, IF-1 static, LSTM-AE with rolling threshold (variant A), all with the main settings. For a scenario with a leak, the "failure" interval is from the onset of the leak to its end; LPS onset is the first time the pressure is below 7 bar.

| # | Scenario | Injected event | Expected outcome = pass criterion |
|---|---|---|---|
| S0 | Normal operation | none | at most 0.1 false-alarm episodes per observed day for every detector |
| S1 | Sudden large leak | leak larger than the compressor capacity for 6 h, from 20 March 08:00 | detected by every detector within 30 min of the onset; no more false alarms than in S0 |
| S2 | Slowly growing leak | leak rising linearly from zero over 48 h from 20 March 08:00 until the capacity is exceeded | every learned detector alarms **before** the LPS onset (lead time against LPS > 0) |
| S3 | Seasonal drift, no failure | consumption +30 % and ambient temperature +10 °C, rising linearly over the test period | LSTM-AE: fewer false-alarm episodes with the rolling threshold than with the static February threshold (the WP3 → WP3b result) |
| S4 | Frozen logger, no failure | all signals constant for 12 h | the segment is found with its start and end (± one sample) and removed; with removal, no alarm starts inside it or within 2 h after it |
| S5 | Recording gap, no failure | 2 days of data missing | no sequence spans the gap; no alarm starts within 2 h after the gap |
| S6 | Small leak the compressor can compensate | constant leak equal to the normal consumption for 3 days (the pressure never falls below 7 bar) | **no criterion; descriptive.** Shows whether a leak without a pressure symptom is visible, as the load-driven false alarms of WP4 suggest |

Additional descriptive outputs: lead times of S2 for each detector (does the sequence model warn earlier than the single-window model?), and S4 without frozen-segment removal.

A failed criterion is reported as failed. The simulator's physical parameters are fixed before the detectors are run and are not adjusted afterwards to make a criterion pass.

---

## WP5 – Results (15 Nov 2026)

Code 0.10.0. Notebook `09_validation_scenarios` (executed, outputs kept; CPU, about 1 min; no data download). Unit tests: `pytest tests`.

### Part A – Unit tests

**33 tests, all pass** (15 s on a CPU): preprocessing (5), alarm logic and evaluation (9), features and sequences (5), rolling threshold (5), models and explanations (5), simulator (4). The rolling-threshold tests include a regression test for the error of WP6 run 1 (the weekly threshold must equal Q3 + *k*·IQR of the last seven days for *k* = 2, 3 and 4).

Two tests failed when first written; in both the test was wrong, not the code: one expected the raw exceedance rate from a function that returns filtered alarms, the other compared simulations of different lengths, which draw different random numbers.

### Part B – Simulator

Normal operation as designed: 9.2 % of the time under load in February, reservoir pressure between 8.1 and 10.4 bar, LPS never active; February is identical in all scenarios. Leaks: the sudden leak activates LPS 7 min after its onset; the slowly growing leak after 35.7 h; the small leak never (lowest pressure 8.13 bar, time under load 18 % instead of 9 %). The physical parameters were not changed after the detectors were run.

### Part C – Criteria: **14 of 21 passed**

| # | Scenario | Passed | Observed |
|---|---|---|---|
| S0 | Normal operation | 2 of 4 | baseline and IF-1: no false alarm. **LSTM-AE (static and rolling): 0.25 false-alarm episodes per day** (10 episodes; limit 0.1) |
| S1 | Sudden large leak | 1 of 4 | baseline: alarm after 30 min, no false alarm. **IF-1: not detected.** LSTM-AE: alarm after 20 min, but 17 false alarms (S0: 10) |
| S2 | Slowly growing leak | 2 of 3 | LSTM-AE: alarm 1.3 h after the leak starts, **34 h before LPS**. **IF-1: not detected.** (Baseline, descriptive: 15.7 h after the start, 20 h before LPS) |
| S3 | Seasonal drift | 0 of 1 | false-alarm **episodes**: static 35, rolling 251; share of windows **in alarm**: static 89.0 %, rolling 21.6 % |
| S4 | Frozen logger | 4 of 4 | segment found exactly (08:00:00 – 19:59:50) and removed; no alarm in or after it. Without removal (descriptive): the LSTM-AE raises an alarm in it |
| S5 | Recording gap | 5 of 5 | no sequence spans the gap; no alarm after it |
| S6 | Small compensated leak | descriptive | LSTM-AE: alarm 50 min after the leak starts (ROC-AUC 0.988); baseline and IF-1: no alarm |

### Why the seven criteria failed

Each failure was traced to its cause before interpreting it. None is a programming error; all point to the **threshold rule Q3 + 3·IQR**, not to the scores.

1. **IF-1 detects neither leak (S1, S2): the threshold lies above every possible score.** In the simulated February the Isolation Forest scores of the validation week are spread widely (Q1 0.432, Q3 0.546), because windows with and without a load cycle look different. Q3 + 3·IQR is then 0.890, but the scores never exceed 0.68, even in the leak. Threshold-free, the Isolation Forest ranks the leak windows well (ROC-AUC 0.87 in S1, 0.95 in S2). This is the extreme form of what the real data showed: failure scores only 10–20 % above the threshold (WP3b), and no detection at all for two seeds with *k* = 4 (WP6). **The IQR rule does not suit a bounded score: where the threshold falls relative to the score range depends on the shape of the normal score distribution, not on the anomalies.**
2. **LSTM-AE gives false alarms in stationary normal operation (S0, and therefore S1).** Its reconstruction error has a long right tail: 3.3 % of normal test windows exceed the threshold, the 99th percentile of the validation errors (0.188) is already above it (0.145). The IQR rule assumes a compact distribution.
3. **S1, LSTM-AE: more false alarms than in S0 (17 against 10).** The seven episodes before the leak are the same as in S0. The alarm that covers the leak lasts until 6 h 50 min after its end (the features over 1 h and 6 h stay high after the repair); it overlaps the failure and is not counted as false. After the leak there are 10 single-window episodes, spread over three weeks, against 3 in S0 in the same period. After the leak the load cycles are shifted in time relative to S0, so other normal windows fall into the long tail of point 2; whether this shift alone explains 10 against 3 was not established.
4. **S3: the criterion counted the wrong quantity.** The static threshold is in alarm 89 % of the time, in a few very long episodes; the rolling threshold is in alarm 21.6 % of the time, in many short ones. The rolling threshold does what was intended, but the pre-registered measure (number of episodes) does not show it, and the criterion counts as **failed**. Two lessons: the number of false-alarm episodes must always be read together with the time in alarm; and a weekly update lags behind a steady drift (after each update the scores grow past the new threshold again).

### What the scenarios confirm

- **The sequence model sees a developing leak long before the pressure symptom** (S2: 34 h before LPS) and **a leak that never produces a pressure symptom** (S6), from the load cycle alone. This supports the reading of WP4 finding 3: load-driven alarms without a reported failure may be real small leaks.
- **Data-quality handling works as intended** (S4, S5): frozen segments are found and removed exactly, gaps are never bridged, and neither causes an alarm. Without removal, the frozen segment causes an alarm, as on the real data (WP6, finding 6).
- The pipeline is causal and reproducible (unit tests).

### Consequence for the report

The alarm logic was taken from the literature (Q3 + 3·IQR; Ribeiro et al., 2016) and kept fixed through all work packages. WP5 and WP6 together show that this rule is the weakest part of the method for the Isolation Forest: it worked on MetroPT-3 only within a narrow range. This is reported as a limitation. A threshold defined by a high quantile of the validation scores is the obvious alternative; it is **not** tested here, because choosing it now would be a change made after seeing all results, and is named as future work.

---

## Final consolidated run (15 Nov 2026)

The notebooks of phase 2 had been run one after another with code versions 0.5.0 to 0.9.1. To have all reported numbers from one consistent run, notebooks 02–08 and 10 were executed again in one session with the final code (**version 1.0.0**) by `notebooks/00_run_all.ipynb` (`scripts/run_all_notebooks.py`): Google Colab, Tesla T4 GPU, PyTorch 2.14.1+cu130, shap 0.54.1; 33 unit tests passed before the run; total 105 min (notebook 06: 66.5 min).

| Check | Result |
|---|---|
| Notebooks executed without error | 8 of 8 |
| Key seed-42 results compared with this log (8 values from WP3, WP3b, WP6) | 8 of 8 identical |
| Result tables of WP3, WP3b, WP4 and WP6 compared with the earlier runs, value by value (timing columns excluded) | **29 of 29 files identical** |
| Notebook 02 (WP1–WP2c) | false alarms per observed day 0.641 (36 features), 0.223 (19), 0.181 (24, final), 0.251 (27, with rates), as recorded |

Every number in this log is therefore reproduced by the final code. The executed notebooks and all result files of this run are the ones stored in the repository (`notebooks/`, `results/phase2/`). Notebook 09 (simulated scenarios) is kept as executed on a CPU (WP5). After the run, the first cell of each notebook was set to take the code from GitHub (`CODE_SOURCE = "github"`); nothing else was changed.

New in this run: `notebooks/10_report_figures.ipynb` arranges the stored results in one layout for all configurations (final comparison table and four figures, `results/phase2/report/`); it computes nothing new.

---

## Documentation changes for this milestone (8 Dec 2026)

Nothing in this section changes a method or a result.

| Change | Files |
|---|---|
| Author order on all documents: Mohamed Fares, Fuad Obiedat, Abdennour Djeha (decided by the group) | earlier reports rebuilt from their LaTeX sources (only the title page changed), the one-page proposal, all slide decks |
| PDF copy of every slide deck | next to each `.pptx` in `docs/` |
| Phase-2 slides on WP1–WP4 | `docs/04_Methodology_Phase2/Group6_Methodology_Phase2_Slides.pptx`, `.pdf` |
| Phase-2 report on WP1–WP4 (LaTeX, same format as the phase-1 report), written from this log and `results/phase2/` | `docs/04_Methodology_Phase2/Group6_Methodology_Phase2.pdf`, `source/` |

Next (milestone of 22 December): WP5 validation with unit tests and simulated scenarios, WP6 sensitivity analyses, one final run of all notebooks, and a demo.

---

## Deliverables of this milestone (22 Dec 2026)

Nothing in this section changes a method or a result.

| Change | Files |
|---|---|
| Slides in the numbered template (topic, input data, algorithm and flowchart, results, comparison with reference papers, validation, discussion) | `docs/05_Demo_Experiments/Group6_Demo_Experiments_Slides.pptx`, `.pdf` |
| Silent demo video with captions (4 min 45 s), made from these slides, the executed notebooks 05 and 06, a real run of the unit tests and the final-run log; storyboard with voice-over text | `docs/05_Demo_Experiments/` |
| Installable package (`pip install -e .`) and a usage example in the README | `pyproject.toml`, `README.md` |
| Description of the seven simulated scenarios and their outcomes | `results/phase2/wp5/README.md` |

The 33 unit tests pass (`python -m pytest tests`, 33 passed).

### Results slides revised for the session of 22 December (21 Dec 2026)

Nothing in this section changes a method or a result. The guideline of the 22 December session asks for results, performance evaluation, comparison with expectations, critical discussion, industrial relevance and future improvements, and not for a repetition of the methods. The slides were revised accordingly (24 slides, in the same metro-line design as the phase-2 slides: six stations Recap, Results, Evaluation, Validation, Discussion, Outlook):

| Change | Source of the numbers |
|---|---|
| Method slides 4 and 5 merged into one recap slide | — |
| New slide "Performance evaluation": failures detected, early warnings, alarm precision, event F1, false alarms per day (mean and median), window F1 and ROC-AUC for the configurations of the final comparison | `scripts/event_metrics.py` → `results/phase2/report/event_metrics.csv`, computed from `wp3_runs.csv`, `wp6_runs.csv`, `wp6_random_baseline.csv` and `detector_comparison.csv`; no model was run |
| Computing time on the same slide | training: `fit_seconds` in `wp3_runs.csv` and `B_seconds` in `wp3b_updates.csv` (Tesla T4); scoring of the 18 844 test windows measured once on 21 Dec 2026 on a 4-core CPU with the code of this repository (IF-1 0.11 s, LSTM-AE 0.06 s, LSTM-AE-1min 0.44 s) |
| New slide "Validation against expectations written before the runs": the expectations of WP3, WP3b, WP4 and WP6 in this log against their findings (5 confirmed, 1 in part, 2 not) | this log |
| New slides "Critical discussion", "Industrial relevance", "Future improvements and remaining work"; the last slide answers the research question | this log and `results/phase2/` |

**Alarm precision** is the share of alarm episodes that fall between 2 h before a failure and its end; **event F1** combines it with the event recall. Both are computed per seed and averaged. Accuracy is not reported: 97.4 % of the test windows are normal (`pr_auc_chance` = 0.026), so a detector that never alarms would score 97.4 %. ROC-AUC is about 0.96 for every detector and therefore cannot choose between them; alarm precision ranges from 0.007 (LSTM-AE, static) to 0.154 (IF-1 AND LSTM-AE, rolling). The simple threshold rule remains a strong baseline (0.295 false alarms per day, alarm precision 0.118, one run, phase-1 protocol).
