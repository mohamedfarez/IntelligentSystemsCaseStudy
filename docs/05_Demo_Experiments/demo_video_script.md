# Demo video: script and storyboard

The silent, captioned version of this video is [`Group6_Demo_Video.mp4`](Group6_Demo_Video.mp4); its captions follow the voice-over text below in shortened form. The table can be used to record a version with voice.

Target length: 4-5 minutes. Screen recording of the repository and the executed notebooks with a voice-over. All numbers below are taken from `results/phase2/` (final consolidated run, seed 42 as main seed, means over seeds 42-46).

| # | Time | On screen | Voice-over |
|---|------|-----------|------------|
| 1 | 0:00-0:25 | Title slide of `Group6_Demo_Experiments_Slides.pptx` | "The air production unit of a metro train has no backup. An air leak takes the train out of service. We ask whether a deep sequence model warns earlier, or with fewer false alarms, than simple detectors, when all are evaluated in exactly the same way." |
| 2 | 0:25-0:55 | GitHub repository: README, then the folder tree (`src/`, `notebooks/`, `tests/`, `results/`, `docs/`) | "Everything is in one repository: a Python package, eleven notebooks, unit tests, all result tables, and a development log in which each experiment was written down before it was run." |
| 3 | 0:55-1:30 | `notebooks/01` and `02`: duty-cycle figure with gaps, frozen segments and the four failures | "MetroPT-3 has 1.5 million records of 15 signals. Almost 18 percent of the period is missing, the logger was frozen in nine segments, and the compressor works about twice as much after February. The pipeline removes frozen segments and never builds a window across a gap." |
| 4 | 1:30-2:00 | Terminal: `pytest -q` (33 passed) | "33 unit tests check the parts where mistakes are easy: no leakage from the future, no sequence across a gap, and the event-level evaluation." |
| 5 | 2:00-2:40 | `notebooks/05` result table, then `notebooks/06` figure of the three variants | "With a threshold learned in February, the LSTM autoencoder is above its threshold in 58 percent of all windows: about eleven false alarms per day. With a threshold recomputed every week, this falls to about one per day, and all four failures are still detected with every seed." |
| 6 | 2:40-3:10 | `notebooks/10`: final comparison figure and table | "The final comparison: every configuration detects four of four failures. Requiring both detectors to agree gives 0.45 false alarms per day. The simple threshold rule, with 0.3, stays a strong baseline." |
| 7 | 3:10-3:45 | `notebooks/07`: explanation of the early alarm before failure 4 | "Only one failure has a real early warning: about 14 hours before failure four. The explanation shows why: 74 percent of the score comes from the share of time under load. The false alarms have the same cause, so they are a limit of the signals." |
| 8 | 3:45-4:15 | `notebooks/09`: simulated slow leak (scenario S2) | "In a simulator where we inject the leak ourselves, the LSTM autoencoder alarms 34 hours before the low-pressure switch. 14 of 21 criteria fixed in advance were passed; the failed ones point to the threshold rule." |
| 9 | 4:15-4:40 | `scripts/run_all_notebooks.py` output and `final_run_reproduction_check.csv`; closing slide | "One script reruns everything; the final run reproduced all 29 result tables. Our conclusion: compare with random alarms, report several seeds, and choose the detector together with its threshold." |

## Recording notes

- Record at 1920 x 1080; zoom the browser to 125 % so tables are readable.
- Use the executed notebooks in the repository; nothing has to be rerun live (the LSTM runs need a GPU and take hours).
- `pytest -q` runs in under a minute on a laptop and can be shown live.
- Split the voice-over between the four group members (for example scenes 1-2, 3-4, 5-6, 7-9).
