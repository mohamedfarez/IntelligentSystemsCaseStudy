# 05 Demo, experiments and analysis

| File | Content |
|------|---------|
| `Group6_Demo_Experiments_Slides.pptx`, `.pdf` | Presentation for the results session of 22 December (24 slides with speaker notes and animations, metro-line design as in phase 2). Six stations: 1 Recap (method in one slide, data), 2 Results (five results), 3 Evaluation (all metrics in one table, computing time), 4 Validation (tests, simulated scenarios, expectations written before the runs, comparison with reference papers), 5 Discussion (strengths, weaknesses, reliability, industrial relevance), 6 Outlook (future improvements), then the answer to the research question |
| `Group6_Demo_Video.mp4` | Silent demo video with on-screen captions (4 min 45 s, 1920 × 1080, 30 fps): repository structure, data, workflow, unit tests, executed notebooks 05 and 06, results, explanations, validation and the final reproduction check |
| `demo_video_script.md` | Script and storyboard of the demo video, with voice-over text for a version with sound |

All screens of the video show real outputs of this repository: the executed notebooks in `notebooks/`, the result tables in `results/phase2/`, the slides above and an actual run of `python -m pytest tests -v` (33 passed).

The metrics table of the slides is computed by `scripts/event_metrics.py` from the stored run results (`results/phase2/report/event_metrics.csv`).

The experiments of this milestone are WP5 (unit tests and simulated scenarios, `tests/`, `notebooks/09`, `results/phase2/wp5/`), WP6 (sensitivity analyses, `notebooks/08`, `results/phase2/wp6/`) and the final consolidated run of all notebooks (`notebooks/00`, `scripts/run_all_notebooks.py`, `notebooks/10`, `results/phase2/report/`); see `docs/04_Methodology_Phase2/development_log.md`.

Videos that show the code itself running (a terminal and notebooks 02 and 05 in JupyterLab) are in [`docs/07_Videos/`](../07_Videos/README.md).
