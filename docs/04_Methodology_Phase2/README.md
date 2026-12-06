# Methodology Report, Phase 2 (Milestone 4)

Model development, implementation and experimental design for the case study *Early Warning of Air-Leak Failures in Metro Compressors: Explainable Anomaly Detection on the MetroPT-3 Dataset* (Group 6, submitted 08.12.2026).

**[Open the report (PDF)](Group6_Methodology_Phase2.pdf)** · [Presentation (PPTX)](Group6_Methodology_Phase2_Slides.pptx) · [Presentation (PDF)](Group6_Methodology_Phase2_Slides.pdf) · [Development log](development_log.md)

| Section | Content |
|---|---|
| 1 Introduction | Phase-1 summary, objectives of this phase |
| 2 Materials and Methods | Research approach (pre-registration, synthetic verification), workflow, evaluation protocol (WP1), data preparation and feature engineering (WP2–WP2c), detector ladder with LSTM autoencoders (WP3), adaptation to drift (WP3b), explanation module (WP4), implementation and reproducibility |
| 3 Results | Results of WP1–WP4 with a random baseline for every detector |
| 4 Technical Challenges and Limitations | Four failures, seasonal drift, weak precursors, threshold rule, feature selection on normal data, computation |
| 5 Conclusion | Summary and next milestone |

| File | Content |
|------|---------|
| `Group6_Methodology_Phase2.pdf` | Phase-2 report (LaTeX) |
| `Group6_Methodology_Phase2_Slides.pptx`, `.pdf` | Phase-2 presentation (39 slides with speaker notes), drawn as a metro line with six stations (protocol, features, ladder, drift, explain, code); every content slide names the code that implements it, and four slides walk through the code |
| `development_log.md` | Development log: the design of every work package was written down before the run; results, failed expectations, rejected runs and post-hoc decisions are recorded afterwards |
| `source/` | LaTeX sources of the report (`main.tex`, `abstract.tex`, `body.tex`, `references.bib`, `figures/`). Build with `latexmk -pdf main.tex` |

The corresponding code is in `src/` and `notebooks/02`–`07`; the result tables and figures are in `results/phase2/`. All figures of the report are copied from `results/phase2/`.
