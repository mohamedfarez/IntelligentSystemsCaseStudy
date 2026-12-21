# 05 Demo, experiments and analysis

| File | Content |
|------|---------|
| `Group6_Demo_Experiments_Slides.pptx`, `.pdf` | Presentation for the results session of 22 December (17 slides with speaker notes) in the numbered template: 1 Topic and overview, 2 Input data, 3 Algorithm and flowchart (one recap slide), 4 Results and performance evaluation (all metrics in one table, with computing time), 5 Comparison with reference papers, 6 Validation and proof, including the expectations written before the runs, 7 Critical discussion, industrial relevance, future improvements and conclusion |
| `Group6_Demo_Video.mp4` | Silent demo video with on-screen captions (4 min 45 s, 1920 × 1080, 30 fps): repository structure, data, workflow, unit tests, executed notebooks 05 and 06, results, explanations, validation and the final reproduction check |
| `demo_video_script.md` | Script and storyboard of the demo video, with voice-over text for a version with sound |

All screens of the video show real outputs of this repository: the executed notebooks in `notebooks/`, the result tables in `results/phase2/`, the slides above and an actual run of `python -m pytest tests -v` (33 passed).

The metrics table of the slides is computed by `scripts/event_metrics.py` from the stored run results (`results/phase2/report/event_metrics.csv`).

The experiments of this milestone are WP5 (unit tests and simulated scenarios, `tests/`, `notebooks/09`, `results/phase2/wp5/`), WP6 (sensitivity analyses, `notebooks/08`, `results/phase2/wp6/`) and the final consolidated run of all notebooks (`notebooks/00`, `scripts/run_all_notebooks.py`, `notebooks/10`, `results/phase2/report/`); see `docs/04_Methodology_Phase2/development_log.md`.

Videos that show the code itself running (a terminal and notebooks 02 and 05 in JupyterLab) are in [`docs/07_Videos/`](../07_Videos/README.md).
