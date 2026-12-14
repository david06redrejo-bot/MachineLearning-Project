# Predicting Formula 1 Points Finishes (2010–2024)
### A Temporal Ablation of Qualifying Position, Rolling Constructor Momentum, and Historical Circuit Affinity

* **Course:** Fundamentals of Machine Learning (2026–27) — Autonomous University of Barcelona (UAB)
* **Project Team 05:** Marc Font Hostalet, David Redrejo Pérez, Elias Barreiro Pena
* **Dataset:** Formula 1 World Championship (1950–2024) — Ergast / Kaggle (`rohanrao/formula-1-world-championship-1950-2020`)
* **Workflow:** **Obtain → Scrub → Explore** (**Follow-up #1, Dec 4**) | **Model → iNterpret** (**Follow-up #2, Dec 11**) | **Final Report & Presentation** (**Dec 16 & 18**)

---

## Project Overview & Research Hypothesis

We formulate Formula 1 points-finish prediction (`top10 = (positionOrder <= 10)`) across the modern Top-10 scoring era (**2010–2024**, 305 Grands Prix, **6,436** driver-race entries, **47.39%** balanced positive rate) using **26 strictly pre-race features** partitioned into three disjoint factor groups:

1. **Group A — Qualifying & Grid Context (8 features):** scrubbed starting grid (`grid == 0` pit-lane starts remapped to back of grid), normalized grid percentile, pit-lane indicator, qualifying rank, non-negative `grid_penalty_drop` (pre-Sunday grid-drop proxy that also includes 2021–22 Sprint-weekend grid shifts), Q3 indicator, scale-invariant qualifying gap to pole (%), and qualifying gap vs teammate (%).
2. **Group B — Rolling Constructor & Driver Momentum (11 features):** strictly prior-race rolling team and driver performance, momentum delta (3- vs 10-race pace), mechanical reliability history, current-season pace entering the round, racecraft (positions gained), and career experience—computed over canonicalized **constructor lineages** so team rebrands (e.g. *Sauber ↔ Alfa Romeo ↔ Kick Sauber*, *Toro Rosso → AlphaTauri → RB*, *Force India → Racing Point → Aston Martin*) retain continuity.
3. **Group C — Historical Track & Circuit Characteristics (7 features):** circuit altitude, strictly prior historical grid-to-finish Spearman correlation (overtaking difficulty), historical circuit attrition/DNF rate, P1–P10 retention rate, and **Beta-Binomial posterior-mean ($m$-estimate)** smoothed driver & constructor circuit affinity (extension of Lectures 5–6 using fixed neutral priors).

**Methodological Guardrails:**
* **Zero In-Race Leakage:** All in-race/post-race variables (`lap_times`, `pit_stops`, target-race `status`, race `time`/`laps`/`fastestLap`, post-race standings) are strictly excluded and verified by automated schema checks.
* **Strictly Past-Only Rolling & Circuit Features:** Aggregated to race level and shifted strictly by 1 race (preventing both target leakage and same-race teammate leakage), verified by **7/7 automated schema and adversarial future-mutation / same-race-mutation invariance tests** (`max_abs_diff == 0.0` in `tests/test_pipeline.py`).
* **Strict Season-Based Temporal Split:**
  * **Train:** 2010–2016 (7 seasons, $n = 3{,}057$).
  * **Validation:** 2017–2021 (5 seasons, $n = 2{,}020$).
  * **Held-Out Test:** 2022–2024 Ground-Effect era (3 seasons, $n = 1{,}359$).
* **Strong Domain Baseline & Syllabus Linear Models:** Scrubbed `1 <= grid <= 10` heuristic (`77.12%` Held-Out Test accuracy; continuous `-grid_clean` `0.8316` ROC-AUC) — evaluated against Regularized Logistic Regression (`L2` / `L1`, Lectures 3–4, calibrated probabilities) and Linear SVM (`SVC(kernel="linear")`, Lecture 8 standard hinge loss evaluated via `decision_function`; no Platt scaling or SVM probability/Log-Loss claims).

---

## Repository Structure

```text
.
├── data/
│   ├── raw/                                        <- 14 Ergast/Kaggle CSV tables
│   └── processed/
│       └── f1_modeling_2010_2024.csv               <- Scrubbed 2010–2024 pre-race modeling dataset
├── notebooks/
│   ├── 01_followup1_obtain_scrub_explore.ipynb     <- DELIVERY 1 (Follow-up #1 — Dec 4): Obtain, Scrub, Features, EDA
│   └── 02_followup2_model_interpret.ipynb          <- DELIVERY 2 (Follow-up #2 — Dec 11): Model, Ablation & Interpret
├── reports/
│   ├── final_report.pdf                            <- Final Project Report (6 pages: Cover + 5 content)
│   ├── final_presentation.pdf                      <- Final Presentation Slides (14 slides)
│   └── presentation_guide.md                       <- Team presentation division & oral defense guide
├── src/
│   ├── __init__.py
│   ├── data.py                                     <- Shared domain constants, status taxonomy, lap parser & lineage map
│   ├── features.py                                 <- Feature group schema (A/B/C), production pipeline & adversarial audit
│   └── utils.py                                    <- Shared paths & matplotlib plot styling
├── tests/
│   └── test_pipeline.py                            <- 7 automated schema & adversarial leakage-invariance tests
├── requirements.txt                                <- Reproducible Python dependencies
└── README.md
```

> **Delivery Status:** Follow-up #1 (**Obtain → Scrub → Explore**), Follow-up #2 (**Model → iNterpret**), `reports/final_report.pdf` (6 pages), and `reports/final_presentation.pdf` (14 slides) are complete and verified against executed code. On the held-out Ground-Effect Test seasons (2022–2024, $n = 1{,}359$), **Linear SVM (`SVC(kernel="linear")`, standard hinge loss, `C=0.001`)** achieves **80.13% accuracy / 0.8722 ROC-AUC / 0.8009 F1** (margin-based), **Logistic Regression (`L1`, `C=0.01`)** achieves **79.84% accuracy / 0.8728 ROC-AUC** (`9/26` features on Train tuning, `10/26` on Dev refit, `0/7` Group C), and **Logistic Regression (`L2`, `C=0.005`)** achieves **79.84% accuracy / 0.8719 ROC-AUC** with the **best probability calibration (Log-Loss 0.4533, Brier 0.1437)** — beating the scrubbed `grid <= 10` baseline (**77.12% accuracy**; continuous `-grid_clean` **0.8316 ROC-AUC**) by **+2.72 to +3.02 pp** accuracy (**+0.0403 to +0.0412 ROC-AUC**).

---

## Quick Reproduction Instructions

### 1. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name=ml-f1-project --display-name "Python 3 (.venv F1 ML)"
```

### 2. Run Notebooks & Tests
* Open and run `notebooks/01_followup1_obtain_scrub_explore.ipynb` followed by `notebooks/02_followup2_model_interpret.ipynb` in Jupyter / VS Code.
* Run the test suite:
```powershell
python -m unittest tests/test_pipeline.py -v
```
