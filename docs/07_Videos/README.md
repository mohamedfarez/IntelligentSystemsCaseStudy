# 07 Videos

Silent videos with on-screen captions. Every screen shows a real run of this repository on the MetroPT-3 data; nothing is mocked up.

| Video | Length | Content |
|---|---|---|
| [`Group6_Code_Run_Terminal.mp4`](Group6_Code_Run_Terminal.mp4) | 2 min | The pipeline from a terminal: repository and pinned versions, `scripts/download_data.py`, the data-quality report (`python -m src.data_loading`), the threshold-rule baseline, the Isolation Forest (`python -m src.run_experiment --detector iforest`), the 33 unit tests (`python -m pytest tests -v`) and the seven simulated scenarios (`python -m src.run_scenarios`, 14 of 21 criteria passed) |
| [`Group6_Notebook02_Run.mp4`](Group6_Notebook02_Run.mp4) | 2 min 48 s | `notebooks/02_preprocessing_iforest.ipynb` executed cell by cell in JupyterLab: frozen segments, gap-aware windows, chronological split, Isolation Forest, alarm logic, event-level evaluation, feature selection (WP2–WP2c) |
| [`Group6_Notebook05_Run.mp4`](Group6_Notebook05_Run.mp4) | 2 min 38 s | `notebooks/05_temporal_detectors.ipynb` executed cell by cell: sequences, the detector ladder with the LSTM autoencoders over five seeds, results against the random baseline, training curves, scores over the test period |
| [Demo video](../05_Demo_Experiments/Group6_Demo_Video.mp4) | 4 min 45 s | Demo of milestone 5: workflow, results, explanations and validation (in `docs/05_Demo_Experiments/`) |

**How the videos were made.** The commands and notebooks were run on a CPU with the versions in `requirements.txt`. The terminal video replays the recorded terminal output with its real timing. In all videos, a step that computes for a long time is shortened, and a badge on the screen marks it and gives the real duration.

The numbers in the terminal video and in notebook 02 are identical to the reported ones. In notebook 05, the LSTM autoencoders run on a CPU here, while the reported results come from a Tesla T4 GPU (Google Colab). Their values therefore differ slightly, like a different seed (see `docs/04_Methodology_Phase2/development_log.md`, WP6, on GPU type). The reported values are in `results/phase2/wp3/`.
