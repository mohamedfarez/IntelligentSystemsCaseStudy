# WP5: simulated scenarios with known truth

The scenarios test the pipeline on data where the truth is known, because the events are injected by us. The data are produced by a minimal physical simulator of the air production unit (`src/synthetic.py`: reservoir mass balance, two-point control of the compressor, first-order oil temperature) with the 15 MetroPT-3 signals at 10-s sampling, 1 February to 10 April 2020. Training, validation and test periods follow the real split (train 1–21 Feb, validation 22–28 Feb, test from 1 March).

Every scenario and its pass criterion were written into the development log (WP5) **before** the run. Run all scenarios with:

```bash
python -m src.run_scenarios          # about 1 min on a CPU, no data download needed
```

or open `notebooks/09_validation_scenarios.ipynb` (executed, outputs kept).

## Scenarios

| Key | Scenario | What is injected | Pass criterion (fixed in advance) | Outcome |
|---|---|---|---|---|
| S0 | Normal operation | nothing | ≤ 0.1 false-alarm episodes per observed day for every detector | threshold rule and IF pass (0.00); both LSTM-AE variants fail (0.25) |
| S1 | Sudden large leak | step leak, 20 Mar 08:00–14:00 | every detector alarms within 30 min of the onset, with no more false alarms than in S0 | threshold rule passes (30 min); IF does not detect; LSTM-AE alarms after 20 min but with 17 false alarms (S0: 10) |
| S2 | Slowly growing leak | ramp leak, 20 Mar 08:00 – 22 Mar 08:00 | every learned detector alarms before the low-pressure switch (LPS) | LSTM-AE passes: 2,064 min (34 h) before the LPS, 1.3 h after leak start; IF does not detect |
| S3 | Seasonal drift, no failure | air consumption rising gradually to 1.3 times and ambient temperature by 10 °C by the end of the simulated period | LSTM-AE: fewer false-alarm episodes with the rolling than with the static threshold | fails on the episode count (static 35, rolling 251), although the share of windows in alarm falls from 89.0 % to 21.6 % |
| S4 | Frozen logger, no failure | all signals constant, 20 Mar 08:00–20:00 | segment found (± one sample) and removed; no alarm starts inside or within 2 h after it | all pass: segment 08:00:00–19:59:50 found, 0 alarms (without removal the LSTM-AE raises 1) |
| S5 | Recording gap, no failure | no records, 20–22 Mar | no sequence spans the gap; no alarm starts within 2 h after it | all pass |
| S6 | Small compensated leak | 3-day step leak too small to lower the pressure | descriptive only | LSTM-AE alarms 0.8 h after leak start; threshold rule and IF do not alarm |

**14 of 21 criteria passed.** All failed criteria trace back to the threshold rule Q3 + 3·IQR, not to the scores: the Isolation Forest threshold (0.89) lies above its highest test score (0.68) because the normal scores are bimodal (ROC-AUC still 0.87 and 0.95 for S1 and S2), and the long-tailed reconstruction errors of the LSTM autoencoder give 0.25 false alarms per day even in stationary normal operation.

## Files

| File | Content |
|---|---|
| `wp5_criteria.csv` | one row per scenario, detector and criterion: observed outcome and pass / fail |
| `wp5_scenario_results.csv` | per scenario and detector: detection, first alarm, lead time before the LPS, false alarms, threshold and maximum score |
| `figures/wp5_01_normal_operation.png` | simulated normal operation (scenario S0) |
| `figures/wp5_02_S1.png`, `wp5_02_S2.png`, `wp5_02_S6.png` | signals, scores and alarms around the injected leaks |
| `figures/wp5_03_S3_drift.png` | static and rolling threshold under simulated drift |

The simulator tests the method, not the real compressor; its physical parameters were fixed in the development log (WP5) before the run.
