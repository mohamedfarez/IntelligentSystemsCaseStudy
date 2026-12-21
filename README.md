# Early Warning of Air-Leak Failures in Metro Compressors: Explainable Anomaly Detection on the MetroPT-3 Dataset

Case study for the module **MDM2 – Intelligent Systems in Production**, M.Eng. Applied AI for Digital Production Management, Technische Hochschule Deggendorf (winter semester 2026/27).

**Team (Group 6):** Mohamed Fares · Fuad Obiedat · Abdennour Djeha
**Contact:** mohamed.fares@stud.th-deg.de

---

## 1. Problem

The Air Production Unit (APU) of a Metro do Porto train supplies compressed air to pneumatic subsystems such as the secondary suspension. The trains have no backup APU, so an unplanned failure — here, recurring air leaks — takes the vehicle out of service. Maintenance is currently performed at fixed intervals.

**Objective:** build an explainable early-warning model that flags abnormal APU behaviour *before* a failure, supporting a move from fixed-interval to condition-based maintenance. Success is measured with operational, event-level KPIs: failures detected (event recall), warning lead time and false alarms.

## 2. Dataset

**MetroPT-3** — 1,516,948 records of 15 signals (7 analogue, 8 digital) from the APU of one train, February–August 2020, sampled every 10 s. The data is unlabelled; ground truth consists of four maintenance-reported air-leak failures. See [`data/README.md`](data/README.md) for the signal list, failure periods and data-quality results.

> Davari, N., Veloso, B., Ribeiro, R., & Gama, J. (2021). *MetroPT-3 Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R

Licence: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The raw data is **not** redistributed in this repository; it is downloaded with `scripts/download_data.py`.

## 3. Method overview

Everything except the detector is shared by all detectors, so a difference in the results comes from the detector.

1. **Data quality** — recording gaps (17.7 % of the period) are never bridged; 9 frozen logging segments (3.3 % of the records) are removed.
2. **Windows and features** — gap-aware 10-minute windows stamped at their end; 36 window statistics reduced by rules fixed in advance (decided on the training data only) and extended by load-cycle and trend features to the final **24 features**. The low-pressure switch (LPS) is never an input.
3. **Chronological split** — training 1–21 February 2020, validation 22–28 February (thresholds), test March–August. Scaling uses training statistics only.
4. **Detectors** — threshold rule (baseline), Isolation Forest, PCA reconstruction and LSTM autoencoders, arranged as a ladder in which each step changes one property (temporal context → reconstruction → deep model → less aggregated input).
5. **Alarm logic** — threshold Q3 + 3·IQR and an exponential low-pass filter; the threshold is either static (February) or recomputed weekly from the last seven days (rolling).
6. **Event-level evaluation** — detected failures, lead time, false-alarm episodes per observed day, no point adjustment; every result is compared with **random alarms at the same alarm rate** and reported for **five seeds**.
7. **Explanations** — TreeSHAP for the Isolation Forest, reconstruction-error decomposition for the autoencoders, and occlusion for all.
8. **Validation** — 33 unit tests and seven simulated scenarios with known truth.

The design, settings and expected outcome of every experiment were written into the [development log](docs/04_Methodology_Phase2/development_log.md) **before** the experiment was run; decisions taken after seeing results are marked there as post-hoc.

## 4. Results

Test period March–August 2020, four reported failures. Learned detectors: seeds 42–46 on the windows with a complete 2-h history; "rolling" = threshold recomputed weekly.

| Configuration | Detected | Alarm precision | Event F1 | False alarms per day: mean | median (min–max) | Window F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Random alarms (rate of the Isolation Forest) | 1.1 / 4 | 0.03 | 0.05 | 0.44 | – | 0.006 | – |
| Threshold rule | 4 / 4 | 0.12 | 0.21 | 0.30 | – | 0.478 | – |
| Isolation Forest, static threshold | 4 / 4 | 0.14 | 0.23 | 0.92 | 0.22 (0.15–2.84) | 0.551 | 0.96 |
| LSTM autoencoder, static threshold | 4 / 4 | 0.01 | 0.01 | 10.86 | 10.56 (8.41–13.98) | 0.085 | 0.96 |
| LSTM autoencoder, rolling threshold | 4 / 4 | 0.04 | 0.07 | 1.19 | 1.11 (0.92–1.64) | 0.264 | 0.96 |
| LSTM autoencoder on one-minute signals, rolling threshold | 4 / 4 | 0.07 | 0.13 | 0.68 | 0.54 (0.38–1.46) | 0.496 | 0.96 |
| **Isolation Forest AND LSTM autoencoder (rolling)** | **4 / 4** | **0.15** | **0.26** | **0.45** | **0.20** (0.15–1.05) | **0.574** | – |

*Alarm precision* is the share of alarm episodes that fall between 2 h before a failure and its end (how many of the alarms a maintenance team sees are real); *event F1* combines it with the detected failures. Accuracy is not reported: 97.4 % of the test windows are normal, so a detector that never alarms would score 97.4 %. Table: `scripts/event_metrics.py` → [`results/phase2/report/event_metrics.csv`](results/phase2/report/event_metrics.csv). Computing time is small: training takes 0.6 s for the Isolation Forest (CPU) and 24–31 s for the LSTM autoencoders (T4 GPU); scoring the whole six-month test period (18 844 windows) takes under 0.5 s on a 4-core CPU.

![False alarms per day and detected failures](results/phase2/report/report_03_false_alarms.png)

**Main findings**

- **A deep model is not better by itself.** With a model and threshold learned in February, the LSTM autoencoder raises about eleven false alarms per day, because normal summer operation differs from February. Its apparent early warnings are no better than random alarms at the same rate.
- **The detectors rank failure windows equally well** (ROC-AUC 0.95–0.97); the difference lies in the threshold. With a rolling threshold the autoencoder detects all failures for every seed with about one false alarm per day and is less sensitive to the threshold factor and the seed than the Isolation Forest. Retraining the model weekly is worse than adapting the threshold.
- **Requiring both detectors to agree** gives the fewest false alarms without losing a detection.
- **Early warning is supported for one failure only:** the sequence models alarm about 14 hours before the reported start of failure 4; explanations attribute this to uninterrupted compressor load.
- **True and false alarms have the same cause**, the load cycle; the remaining false alarms are a limit of the signals, not of the models.
- **Every detector ranks equally well, but few alarms are real:** about one alarm in seven for the Isolation Forest and for the AND combination, one in 140 for the static LSTM autoencoder.
- **Data quality matters:** if frozen segments are kept, the autoencoder raises a spurious early warning and detects one failure 38 hours late.
- **Limitation:** the threshold rule Q3 + 3·IQR, taken from the literature, is the weakest part of the method; the Isolation Forest works only in a narrow range of it.
- **Validation:** 33 unit tests pass; 14 of 21 pre-set criteria pass on seven simulated scenarios (all failed ones trace back to the threshold rule); the main result holds in 12 of 14 sensitivity settings; all 29 result tables were reproduced value by value in a final run. Of eight expectations written before the runs, five were confirmed, one in part and two not (false alarms are driven by the load cycle, not by the season; the IQR factor matters more than the detector).
- **Reliability:** the direction of the results holds for every seed; their size does not (Isolation Forest 0.15–2.84 false alarms per day across seeds), so ranges are reported.
- **Industrial relevance:** the method needs only the sensors already on the compressor and little computing power, and the explanations name the signal group behind an alarm. With four failures of one train it is decision support for maintenance planning, not an automatic stop signal; false alarms add up over a fleet, the threshold must follow the season, and gaps and frozen loggers need their own monitoring.

![Alarms over the test period](results/phase2/report/report_01_alarm_timeline.png)

Full results: [development log](docs/04_Methodology_Phase2/development_log.md), `results/phase2/`. The final report follows on 12 January 2027.

## 5. Repository structure

```
IntelligentSystemsCaseStudy/
├── README.md
├── requirements.txt                 # pinned dependencies
├── pyproject.toml                   # installable package: pip install -e .
├── data/README.md                   # dataset source, licence, ground truth, data-quality facts
├── scripts/
│   ├── download_data.py             # downloads MetroPT-3 from UCI into data/raw/
│   ├── run_all_notebooks.py         # executes the phase-2 notebooks and checks the reported results
│   └── event_metrics.py             # alarm precision and event F1 from the stored run results
├── src/
│   ├── config.py                    # paths, seed, schema, failure periods, split date
│   ├── data_loading.py              # loading, quality checks, gaps, frozen segments
│   ├── preprocessing.py             # frozen-segment removal, gap-aware windows, split, train-only scaling
│   ├── extra_features.py            # load-cycle, trend and physics-based rate features
│   ├── feature_selection.py         # selection rules decided on training data
│   ├── threshold_baseline.py        # rule-based baseline
│   ├── detectors.py                 # Isolation Forest
│   ├── sequences.py                 # sequences of windows / one-minute signals without gaps
│   ├── temporal_detectors.py        # Isolation Forest and PCA on sequences, LSTM autoencoder
│   ├── alarm_logic.py               # Q3 + 3·IQR threshold and low-pass filter
│   ├── drift.py                     # rolling threshold and weekly retraining
│   ├── evaluation.py                # event-level evaluation, ROC-AUC / PR-AUC
│   ├── random_baseline.py           # random alarms at a given rate
│   ├── explain.py, run_explain.py   # TreeSHAP, error decomposition, occlusion
│   ├── sensitivity.py               # sensitivity variants and the claim check
│   ├── synthetic.py, run_scenarios.py   # simulator and scenarios with known truth
│   └── run_experiment.py, run_temporal.py   # experiment runners
├── tests/                           # 33 unit tests (pytest)
├── notebooks/
│   ├── 00_run_all.ipynb             # final consolidated run of notebooks 02–08 and 10 (Colab, T4 GPU)
│   ├── 01_EDA.ipynb                 # exploratory data analysis, threshold baseline
│   ├── 02_preprocessing_iforest.ipynb   # preprocessing, feature sets, Isolation Forest
│   ├── 03_feature_analysis.ipynb    # feature statistics on the training period
│   ├── 04_failure_profiles.ipynb    # the 48 hours before each failure
│   ├── 05_temporal_detectors.ipynb  # detector ladder with the LSTM autoencoders
│   ├── 06_drift_adaptation.ipynb    # rolling threshold and weekly retraining
│   ├── 07_explanations.ipynb        # explanations of the alarms
│   ├── 08_sensitivity.ipynb         # sensitivity analyses
│   ├── 09_validation_scenarios.ipynb    # simulated scenarios with known truth
│   └── 10_report_figures.ipynb      # final comparison table and figures
├── results/
│   ├── *.csv, figures/              # phase 1 (EDA, baseline, first Isolation Forest)
│   └── phase2/                      # phase 2: one folder per work package, report/ = final table and figures
└── docs/
    ├── 01_Proposal/
    ├── 02_Bibliography_Report/
    ├── 03_Methodology_Phase1/
    ├── 04_Methodology_Phase2/       # report (PDF + LaTeX source), development log (design before results), slides
    ├── 05_Demo_Experiments/         # results session: slides (results, metrics, validation, discussion), demo video, video script
    └── 07_Videos/                   # silent videos with captions: the code running (terminal, notebooks 02 and 05)
```

### Documents

| Milestone | Document |
|---|---|
| Proposal (2026-10-20) | [One-page proposal (PDF)](docs/01_Proposal/MDM2104_Proposal_MetroPT3_Group6.pdf) · Slides ([PPTX](docs/01_Proposal/Group6_Proposal.pptx), [PDF](docs/01_Proposal/Group6_Proposal.pdf)) |
| Bibliography report (2026-11-03) | [Bibliography report (PDF)](docs/02_Bibliography_Report/Group6_Bibliography_Report.pdf) · Slides ([PPTX](docs/02_Bibliography_Report/Group6_Milestone2_Slides.pptx), [PDF](docs/02_Bibliography_Report/Group6_Milestone2_Slides.pdf)) · [LaTeX sources](docs/02_Bibliography_Report/source/) |
| Methodology, phase 1 (2026-11-24) | [Methodology report (PDF)](docs/03_Methodology_Phase1/Group6_Methodology_Phase1.pdf) · Slides ([PPTX](docs/03_Methodology_Phase1/Group6_Methodology_Phase1_Slides.pptx), [PDF](docs/03_Methodology_Phase1/Group6_Methodology_Phase1_Slides.pdf)) · [LaTeX sources](docs/03_Methodology_Phase1/source/) |
| Methodology, phase 2 (2026-12-08) | [Report (PDF)](docs/04_Methodology_Phase2/Group6_Methodology_Phase2.pdf) · [Development log](docs/04_Methodology_Phase2/development_log.md) · Slides ([PPTX](docs/04_Methodology_Phase2/Group6_Methodology_Phase2_Slides.pptx), [PDF](docs/04_Methodology_Phase2/Group6_Methodology_Phase2_Slides.pdf)) |
| Results, evaluation & discussion (2026-12-22) | Slides ([PPTX](docs/05_Demo_Experiments/Group6_Demo_Experiments_Slides.pptx), [PDF](docs/05_Demo_Experiments/Group6_Demo_Experiments_Slides.pdf)) · [Demo video (MP4)](docs/05_Demo_Experiments/Group6_Demo_Video.mp4) · [Video script](docs/05_Demo_Experiments/demo_video_script.md) |
| Final report (2027-01-12) | planned |
| Videos | [Code run in a terminal (MP4)](docs/07_Videos/Group6_Code_Run_Terminal.mp4) · [Notebook 02 running (MP4)](docs/07_Videos/Group6_Notebook02_Run.mp4) · [Notebook 05 running (MP4)](docs/07_Videos/Group6_Notebook05_Run.mp4) · [Overview](docs/07_Videos/README.md) |

## 6. Setup and reproduction

Requires Python ≥ 3.10.

```bash
git clone https://github.com/mohamedfarez/IntelligentSystemsCaseStudy.git
cd IntelligentSystemsCaseStudy

python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # exact versions used for the reported results
pip install -e .                  # makes the package `src` importable from anywhere

# Unit tests (no data needed, about 15 s)
python -m pytest tests

# Simulated scenarios with known truth (no data and no GPU needed, about 1 min)
python -m src.run_scenarios

# Download the dataset (~208 MB) into data/raw/
python scripts/download_data.py

# Threshold baseline and Isolation Forest
python -m src.threshold_baseline
python -m src.run_experiment --detector iforest

# Metrics table of the results slides, from the stored run results (no data needed)
python scripts/event_metrics.py

# All phase-2 notebooks in order, with a check of the reported results (GPU recommended, about 1 h 45 min on a T4)
python scripts/run_all_notebooks.py
```

**Google Colab.** Every notebook runs on Colab: its first cell clones this repository and downloads the data. `notebooks/00_run_all.ipynb` executes notebooks 02–08 and 10 in one session and compares the key results with the values in the development log.

**Reproducibility.** All random operations use fixed seeds (`RANDOM_SEED = 42`; seeds 42–46 for the reported spread) and PyTorch runs in deterministic mode. The reported results were produced on Google Colab with a Tesla T4 GPU, PyTorch 2.14.1 and shap 0.54.1, and were reproduced value by value in a final run with code version 1.0.0. The Isolation Forest and the threshold rule give identical numbers on any machine; the LSTM autoencoders give identical numbers on the same GPU model only (on another GPU they changed by about as much as with another seed, with the same conclusions).

### Using the package

The notebooks only call functions of the package, so the same steps can be run from any Python session. For example, the Isolation Forest with the final 24 features through the whole pipeline:

```python
from src.data_loading import load_metropt3
from src.preprocessing import PreprocessConfig
from src.run_experiment import run

df = load_metropt3()                                  # after: python scripts/download_data.py
out = run(df, "iforest", PreprocessConfig(select_features=True, extra_features=True))
print(out["summary"])                                 # detected failures, lead times, false alarms per day, ROC-AUC, PR-AUC
print(out["events"])                                  # one row per failure: first alarm, lead time
```

Simulated data with known truth need no download:

```python
from src.synthetic import SCENARIOS, simulate
df_sim = simulate(SCENARIOS[2])                       # S2: slowly growing leak, 15 signals at 10 s
```

## 7. Milestones

| Date | Milestone | Deliverables | Status |
|---|---|---|---|
| 2026-10-20 | Proposal | One-page proposal, proposal slides | ✅ Done |
| 2026-11-03 | Literature map & method outline | Bibliography report, data download, EDA, threshold baseline | ✅ Done |
| 2026-11-24 | Methodology, phase 1 | Theoretical framework, system design, preprocessing, Isolation Forest prototype | ✅ Done |
| 2026-12-08 | Methodology, phase 2 | Feature analysis, detector ladder with LSTM autoencoders, drift adaptation, explanations | ✅ Done |
| 2026-12-22 | Results, evaluation & discussion | Validation with unit tests and simulated scenarios, sensitivity analyses, final run, all metrics in one table, critical discussion and industrial relevance, demo video, code-run videos | ✅ Done |
| 2027-01-12 | Final presentation & report | Final report, final presentation, handout | ⏳ Planned |

## 8. Key references

1. Davari, N., Veloso, B., Ribeiro, R., & Gama, J. (2021). *MetroPT-3 Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R
2. Veloso, B., Ribeiro, R. P., Gama, J., & Pereira, P. M. (2022). The MetroPT dataset for predictive maintenance. *Scientific Data, 9*, 764. https://doi.org/10.1038/s41597-022-01877-3
3. Davari, N., Veloso, B., Ribeiro, R. P., & Gama, J. (2024). Detecting and explaining anomalies in the air production unit of a train. In *Proceedings of the 39th ACM/SIGAPP Symposium on Applied Computing* (pp. 358–364). https://doi.org/10.1145/3605098.3635906
4. Silva, M. E. P., Veloso, B., & Gama, J. (2023). Predictive maintenance, adversarial autoencoders and explainability. In *ECML PKDD 2023: Applied Data Science and Demo Track* (pp. 260–275). https://doi.org/10.1007/978-3-031-43430-3_16
5. Jakobs, M., Veloso, B., & Gama, J. (2025). Interpretable rules for online failure prediction: A case study on the Metro do Porto dataset. *arXiv preprint* arXiv:2502.07394. https://arxiv.org/abs/2502.07394
6. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 413–422). https://doi.org/10.1109/ICDM.2008.17
7. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9
8. Kim, S., Choi, K., Choi, H.-S., Lee, B., & Yoon, S. (2022). Towards a rigorous evaluation of time-series anomaly detection. In *Proceedings of the AAAI Conference on Artificial Intelligence, 36*(7), 7194–7201. https://doi.org/10.1609/aaai.v36i7.20680

The complete reference list is in the bibliography report (`docs/02_Bibliography_Report/`).

## Licence

Code in this repository is provided for academic purposes within the MDM2 case study. The MetroPT-3 data remains under its original CC BY 4.0 licence and must be cited as above.
