# Out-of-Syllabus & Consistency Audit — Pre-Defense Study Brief

- **Audited Project Repository:** `david06redrejo-bot/MachineLearning-Project` (`main` @ `dea6c2c21126d2eddd73aa3d4d885c02c01bfd50`)
- **Course Notes Repository (`david06redrejo-bot/uab-ia-2026-27` @ `d593b22`):** **Inaccessible** from this workspace (GitHub API returned `HTTP 403: Resource not accessible by integration`). All syllabus classifications below rely strictly on the confirmed Campus Virtual L1–L11 syllabus provided in the audit brief, with explicit uncertainty flags wherever a subtopic could appear in practical notebooks or unnamed lecture slides.
- **Defense Date:** Friday, 2026-12-18 (examiners will primarily read `reports/final_report.pdf`, then probe out-of-syllabus techniques and cross-artifact mismatches).
- **Important Terminology Rule:** Below, **"NOT MENTIONED IN CLASS"** means *"not named anywhere in the confirmed Campus Virtual L1–L11 syllabus titles"*—not a claim that an instructor definitely never mentioned it verbally.

---

## 1. Executive Summary — Highest-Risk Traps (Priority Order)

1. **Report Factual Error — "2024's 15-year-low mechanical DNF rate (11.3%)" (`reports/final_report.pdf`, PDF p. 5 / Body p. 4, Sec. 5.1):** `11.3%` (`54/479`) is the **total** DNF/non-finish rate in 2024; the actual **mechanical** DNF rate in `data/processed/f1_modeling_2010_2024.csv` is **`5.0%`** (`24/479`). Slide 12 gets it right (`11.3% low DNF`), so an examiner cross-checking the report can catch this word slip immediately.
2. **Platt Scaling + Hidden Non-Temporal 5-Fold Ensemble + Squared Hinge Loss (`notebooks/02_followup2_model_interpret.ipynb` Cell 5; `reports/final_report.pdf` p. 3–4; Slides 3, 7):** `LinearSVC` is wrapped in `CalibratedClassifierCV(cv=5, method="sigmoid")` (not named in L1–L11). Three traps live inside those 3 lines of code: (a) Platt scaling itself is out-of-syllabus; (b) `cv=5` uses **non-temporal `StratifiedKFold(5)`** across seasons inside Train/Dev and produces an **average of 5 SVMs**, not a single hyperplane; (c) `LinearSVC` defaults to **`loss="squared_hinge"`**, not the L8 standard `hinge` loss claimed in the report/slides.
3. **Exact 3-Player Shapley Attribution & The "Group C = 18–25% vs. ~0%" Paradox (`reports/final_report.pdf` p. 4–5, Fig. 3B, Ref. [3]; Slide 8; NB2 Cell 9):** Shapley values (cooperative game theory) are not in L1–L11. Worse, the report's abstract/conclusion says `A+B` deliver *"virtually 100%"* and `C` adds `≤ 0.0005` AUC, yet Fig. 3B gives Group C **17.3%–19.0%** of Log-Loss Shapley credit (and NB2 Cell 9's printed table gives Group C **25.3%–25.5%** of ROC-AUC Shapley credit!). You must know how to distinguish **marginal gain** ($v(A \cup B \cup C) - v(A \cup B)$) from **Shapley average marginal credit** across coalitions where `A` or `B` are absent.
4. **Unverified "Verified Zero Leakage (0.0000)" Adversarial Test Claim (`README.md` L21; `reports/final_presentation.pdf` Slide 4; `notebooks/01_followup1_obtain_scrub_explore.ipynb` Cell 8):** Slide 4's headline says *"Verified Zero Leakage (0.0000)"* and `README.md` cites *"adversarial future-mutation and same-race-mutation invariance tests (`max_abs_diff == 0.0`)"*, yet **no mutation test exists in `tests/test_pipeline.py` or either notebook**—in fact, NB1 Cell 8 writes `"leakage_audit": {"status": "NOT_RUN", ...}` into `feature_metadata.json`.
5. **Unfair ROC-AUC Comparison vs. `grid <= 10` (`reports/final_report.pdf` Table 2 p. 3 & Fig. 2B p. 4; Slide 7; `README.md` L55; NB2 Cell 7):** Passing hard binary `{0, 1}` predictions (`grid_clean <= 10`) into `roc_auc_score` computes **balanced accuracy (`0.7712`)**, not ranking AUC. Ranking by continuous `-grid_clean` already achieves **`0.8316`** Test ROC-AUC (so true ranking lift is `+0.0412`, not `+0.1016` as `README.md` states).
6. **Negative Learned Weight on `drv_roll5_pos_gained` (`reports/final_report.pdf` Fig. 5A p. 5; Slide 10; NB2 Cell 11):** `drv_roll5_pos_gained` (`grid_clean - positionOrder`, where positive = gained places) has a **negative** coefficient in all 3 models (`-0.151` L2, `-0.041` L1, `-0.050` SVM). Reason: ceiling/floor selection bias—drivers starting P1–P3 cannot gain positions (`mean = -0.576` for Top-10 finishers), while backmarkers gain places via DNFs (`mean = +0.580` for non-Top-10). Calling it "driver racecraft" without explaining its negative sign is a classic examiner ambush.
7. **"Empirical Bayes / MAP Smoothing (Lectures 5–6)" Terminology Trap (`reports/final_presentation.pdf` Slide 6 & 14; `reports/final_report.pdf` p. 3 Sec. 3.2; NB1 Cells 6–8):** Because priors (`p_0 = 0.50, 0.15, 0.10, 0.65, 0.18, 0.75`, `m ∈ {2,3,4}`) are **hard-coded constants** rather than estimated from data, this is **Bayesian MAP / Beta-Binomial m-estimate smoothing** (directly extending L5–L6), **not** strict Empirical Bayes (which estimates prior hyperparameters from marginal likelihood / data).
8. **Independent Per-Driver Predictions Violate the Race-Level "Exactly 10 Points Finishers" Constraint (`notebooks/02_followup2_model_interpret.ipynb` Cell 7):** Predicting each driver independently with $p \ge 0.5$ predicts between **7 and 12** Top-10 finishers per race on Test (exact `10` in only `27/68` races). Also, 2022–2024 `grid_penalty_drop >= 3` (`n = 83`) includes **12 rows from 2022 Sprint weekends** where the Saturday Sprint set Sunday's grid (not FIA penalties).
9. **Chronological Holdout vs. "CV Folds" / Expanding-Window CV Drift (`reports/final_report.pdf` p. 2 Sec. 2.1; NB1 Cells 0, 5, 12, 17; NB2 Cells 2–5):** Report p. 2 says *"median-imputed strictly inside CV folds"* and NB1 promises *"5-fold expanding-window CV"* + *"9 ML algorithms"*, whereas NB2 actually uses a **single chronological train/validation split** (`2010–2016` → `2017–2021`) and only **2 linear model families**.
10. **Bayes Error Ceiling Overclaiming & Boundary `C = 0.0005` (`reports/final_report.pdf` p. 4–6; Slides 12–13; NB2 Cell 5):** Post-hoc DNF counts (`59.1%` of L2 FPs) are an empirical *diagnostic*, not a mathematical proof of the theoretical Bayes error rate (`80–84%`). Separately, `Linear SVM` picks `C = 0.0005`, which sits on the **left boundary** of `C_GRID` (`[0.0005, ..., 10]`)—though verified locally to be a true peak (`C = 0.0002` drops Val AUC to `0.8414`).

---

## 2. Complete Technical Inventory & Syllabus Classification

Classification key:
- **IN SYLLABUS:** Directly named in Campus Virtual L1–L11 titles.
- **ADJACENT:** Standard extension directly bridged from a named L1–L11 lecture.
- **NOT MENTIONED IN CLASS:** Not named in the confirmed L1–L11 syllabus titles.
- **UNCERTAIN:** Standard ML practice not named in L1–L11 titles, but plausibly covered inside lecture slides or practical notebooks.

| # | Technique / Method / Claim | Where It Appears | Classification | Oral Risk |
|---|---|---|---|---|
| 1 | **Logistic Regression (binary cross-entropy / log-loss)** | Report p. 1, 3–5; Slides 1–3, 7–13; NB2 Cells 0–13 | **IN SYLLABUS** (L3 Logistic Regression) | Low (core) |
| 2 | **L2 Regularization (Ridge penalty on Logistic Regression)** | Report p. 1–5; Slides 1, 3, 7–10; NB2 Cells 0, 5, 7 (`l1_ratio=0.0`) | **IN SYLLABUS** (L4 Regularization) | Low–Med |
| 3 | **L1 Regularization (Lasso sparsity / automatic feature selection)** | Report p. 1–5, Fig. 4B; Slides 1, 3, 7–10; NB2 Cells 5, 7, 11 (`l1_ratio=1.0`, `liblinear`) | **IN SYLLABUS** (L4 Regularization) | Medium |
| 4 | **Linear Support Vector Machine (`LinearSVC`)** | Report p. 1–5; Slides 1, 3, 7–12; NB2 Cells 5, 7, 11 | **IN SYLLABUS** (L8 Kernel Methods & SVMs) | Medium |
| 5 | **Squared Hinge Loss (`LinearSVC` default `loss="squared_hinge"`)** | NB2 Cell 5 L188 (implicit default); Report p. 4 & Slide 3 call it "hinge" | **ADJACENT** (L8 SVM uses standard L1 hinge loss) | **High** |
| 6 | **Platt Scaling / Sigmoid Calibration (`CalibratedClassifierCV(cv=5, method="sigmoid")`)** | Report p. 1, 3–4; Slides 3, 7; NB2 Cells 1, 5, 7, 11 | **NOT MENTIONED IN CLASS** (bridges L8 SVM margins + L3 sigmoid) | **Very High** |
| 7 | **Internal 5-Fold `StratifiedKFold` Averaging Inside `CalibratedClassifierCV`** | NB2 Cell 5 L190, Cell 11 L621–624 (not mentioned in Report/Slides) | **ADJACENT / UNCERTAIN** (L4 validation; breaks strict temporal split inside Dev) | **High** |
| 8 | **Standardization / Z-Score Scaling (`StandardScaler`)** | Report p. 3 Sec. 3.3; Slides 3–4; NB2 Cells 1, 5 | **IN SYLLABUS** (L2 Normalization) | Low |
| 9 | **Bias–Variance Trade-off Curve Across `C`** | Report p. 4–5 Fig. 4A; Slide 9; NB2 Cell 5 | **IN SYLLABUS** (L4 Regularization, Bias–Variance, Generalisation) | Low–Med |
| 10 | **Median Missing-Value Imputation (`SimpleImputer(strategy="median")`)** | Report p. 2–3; Slides 3–4, 14; NB2 Cells 1, 5; NB1 Cell 10 | **UNCERTAIN** (standard preprocessing; likely in practicals, not in titles) | Medium |
| 11 | **scikit-learn `Pipeline` (in-fold fit/transform)** | Report p. 3; Slides 3–4, 14; NB2 Cells 1, 5 | **UNCERTAIN** (standard practical notebook engineering) | Low–Med |
| 12 | **Strict Chronological Train / Val / Dev Refit / Held-Out Test Split** | Report p. 1, 3, Table 1; Slides 2–3; NB1 Cell 0, 5, 12; NB2 Cell 2–3; `src/features.py` | **ADJACENT** (extends L4 generalisation/holdout to temporal panel data) | Medium |
| 13 | **Expanding-Window Seasonal CV (claimed in NB1, not run in NB2)** | NB1 Cells 0, 5, 8, 12, 17; Report p. 2 says "CV folds" | **NOT MENTIONED IN CLASS** (time-series CV; and mismatch with NB2!) | **High** |
| 14 | **Exact 3-Player Shapley Value Attribution ($\phi_A, \phi_B, \phi_C$)** | Report p. 4–5 Sec. 4.2, Fig. 3B, Ref. [3]; Slide 8; NB2 Cells 8–9 | **NOT MENTIONED IN CLASS** (cooperative game theory, Shapley 1953) | **Very High** |
| 15 | **7-Subset Factor Group Ablation ($2^3 - 1 = 7$, 21 tuned pipelines)** | Report p. 1, 4–5, Fig. 3A; Slides 1, 8; NB2 Cells 8–9 | **ADJACENT** (experimental feature-subset study extending L4 model selection) | Medium |
| 16 | **Empirical Bayes / MAP Smoothing $(\sum y + m p_0)/(n + m)$** | Report p. 3 Sec. 3.2; Slides 6, 14; NB1 Cells 6–8 | **ADJACENT** (bridges L5 Bayesian Inference / Laplace smoothing & L6 MAP) | **High** |
| 17 | **Brier Score (`brier_score_loss`)** | Report p. 1, Table 2 p. 3, p. 4; NB2 Cells 1, 7 | **NOT MENTIONED IN CLASS** (proper probabilistic calibration metric) | **High** |
| 18 | **Log-Loss (Binary Cross-Entropy as Evaluation Metric)** | Report p. 1, Table 2, Fig. 2C; Slides 7–8, 13; NB2 Cells 1, 5, 7, 9 | **IN SYLLABUS** (L3 Logistic Regression objective; used here as metric) | Medium |
| 19 | **ROC-AUC (`roc_auc_score`, plus Oriented Univariate AUC)** | Report p. 1–5, Tables 1–2, Figs. 2–4; Slides 5–9, 11–13; NB1 Cell 10; NB2 Cells 5, 7, 9, 13 | **UNCERTAIN** (standard binary ranking metric; not named in L1–L11 titles, likely in L3/practicals) | **High** |
| 20 | **Accuracy, Precision, Recall, F1-Score, Confusion Matrix** | Report Table 2, Fig. 6A; Slides 7, 12; NB2 Cells 1, 7, 13 | **UNCERTAIN** (standard classification metrics; likely in L3/practicals) | Low–Med |
| 21 | **Standardized Linear Weights (`coef_`) & Group `\|w\|` Share** | Report p. 4–5 Fig. 5; Slide 10; NB2 Cells 10–11 | **ADJACENT** (direct interpretation of L1–L4 standardized linear weights) | Medium |
| 22 | **Bayes Error Ceiling / Irreducible Error Appraisal (Post-hoc DNF Audit)** | Report p. 1, 4–6, Fig. 6B; Slides 12–13; NB2 Cell 13 | **IN SYLLABUS** (concept from L4 Bias–Variance / L5 Bayes risk; empirical proxy here) | **High** |
| 23 | **Mutual Information (`mutual_info_classif`, k-NN continuous estimator)** | NB1 Cell 1, 9, 10 (EDA only; not in Report/Slides) | **IN SYLLABUS (concept) / NOT MENTIONED (k-NN estimator)** (L9 Information Theory) | Medium |
| 24 | **Variance Inflation Factor (VIF, `statsmodels`)** | NB1 Cell 1, 9, 10 (EDA only; motivates multicollinearity claim in Report/Slides) | **NOT MENTIONED IN CLASS** (regression diagnostics; bridges L2/L4 collinearity) | Medium |
| 25 | **Spearman Rank Correlation (`scipy.stats.spearmanr`)** | Report Table 1; Slide 6; NB1 Cells 1, 8 (`circuit_hist_grid_corr`), 10 | **NOT MENTIONED IN CLASS** (non-parametric rank correlation) | Medium |
| 26 | **Wilson Score 95% Binomial Confidence Interval (`wilson_ci`)** | NB1 Cell 14 (`fig02` error bars only; not in Report/Slides) | **NOT MENTIONED IN CLASS** (binomial CI formula) | Low |
| 27 | **Race-Level Aggregation + `.shift(1)` Rolling/Expanding Windows** | Report p. 2–3 Sec. 3.1; Slides 4, 6, 14; NB1 Cells 6–8 | **NOT MENTIONED IN CLASS** (panel/time-series feature engineering) | Medium |
| 28 | **Canonical Constructor Lineage Mapping (`23 IDs -> 13 lineages`) & Pit-Lane Scrubbing (`grid==0 -> n_entries+1`)** | Report p. 2; Slides 4–5, 14; `src/data.py`; NB1 Cell 5 | **ADJACENT** (domain data scrubbing / preprocessing) | Low |
| 29 | **Non-Negative Penalty Drop `max(0, grid - qualy)` & Feature Clipping (`[0, 12%]`, `[-5, +5%]`) & `log1p`** | Report Table 1; Slides 6, 14; NB1 Cells 7–8 | **ADJACENT** (feature engineering preventing rank deficiency & outliers; bridges L2) | Medium |
| 30 | **Domain Heuristic Baseline (`grid <= 10` scrubbed)** | Report p. 1–6; Slides 1–3, 5, 7, 11–13; NB1 Cells 5, 14; NB2 Cell 7 | **ADJACENT** (standard domain baseline; trap: binary ROC-AUC calculation) | **High** |
| 31 | **Critique of Unrun Syllabus Models (Naive Bayes, k-NN, Trees/Ensembles)** | Report p. 1, 3–4; Slide 3; NB2 Cell 0 | **IN SYLLABUS** (L5 Naive Bayes, L7 CBR/k-NN, L9 Trees, L10 Ensembles) | **High** |
| 32 | **scikit-learn `l1_ratio` API (`LogisticRegression(l1_ratio=0.0/1.0, solver="liblinear")`) & `dual="auto"`** | NB2 Cell 5 L184–188; `requirements.txt` (`scikit-learn>=1.5`) | **UNCERTAIN / LIBRARY** (sklearn 1.8–1.10 API vs 1.5–1.7 compatibility) | Medium |
| 33 | **Parquet Serialization (`pyarrow`) & `unittest` Regression Suite** | NB1 Cell 8; `tests/test_pipeline.py`; Slide 4; `requirements.txt` | **NOT MENTIONED IN CLASS** (software engineering hygiene) | Low |

---

## 3. Deep-Dive Survival Cards for Every Out-of-Syllabus / Adjacent / Uncertain Item

### 3.1 Platt Scaling & `CalibratedClassifierCV(cv=5, method="sigmoid")` *(NOT MENTIONED IN CLASS — Very High Risk)*
- **Plain English from zero:** A Linear SVM outputs a raw signed distance $f(x) = w^\top x + b$ from the separating hyperplane (e.g., `+1.8` or `-0.4`), **not** a probability in $[0, 1]$. Platt scaling fits a 1D logistic regression on top of those raw SVM scores to turn distances into probabilities:
  $$P(y=1 \mid f) = \frac{1}{1 + \exp(A f + B)}$$
- **Why the team used it:** To compute **Log-Loss**, **Brier score**, and interpretable Sunday probabilities (`86.1%`, `17.4%`) for Linear SVM on the same footing as Logistic Regression (`NB2` Cell 5 L189–190).
- **How it works under the hood (what examiners probe):** In `scikit-learn`, `CalibratedClassifierCV(base_svc, cv=5, method="sigmoid")` splits the training data into **5 stratified folds**, fits **5 separate `LinearSVC` models** (each on 80% of the split), fits a sigmoid $(A_k, B_k)$ on each held-out 20% fold to prevent overfitting the calibrator, and at test time **averages the 5 calibrated probabilities**.
- **Key assumptions / limitations:**
  1. Assumes the SVM score distribution is roughly sigmoid-shaped (fails if scores are heavily bimodal/non-monotonic).
  2. `cv=5` uses **`StratifiedKFold(5)`**, which mixes seasons non-chronologically *inside* `Train` (`2010–2016`) and `Dev` (`2010–2021`)—never leaking Test `2022–2024`, but departing slightly from pure temporal ordering inside calibration.
  3. Because 5 fold models are averaged, `Linear SVM` is technically a 5-fold calibrated ensemble; its displayed weights in Fig. 5A are the **mean** of the 5 fold `coef_` vectors (`NB2` Cell 11 L621–624).
- **Likely examiner question:** *"SVMs don't output probabilities—how did you get Log-Loss 0.4500 and Brier 0.1426 for Linear SVM, and did `cv=5` break your temporal split?"*
- **20–30 second defensive answer:**
  > *"Standard SVMs only output signed margins $w^\top x + b$, so we applied Platt scaling via `CalibratedClassifierCV(cv=5, method='sigmoid')`, which fits a two-parameter sigmoid on out-of-fold SVM margins to map them onto $[0,1]$ probabilities. All 5 calibration folds stay strictly inside the training/development window—never touching 2022–2024—though we acknowledge `cv=5` uses stratified rather than chronological internal folds, and an uncalibrated single `LinearSVC` already reaches nearly identical 80.1% accuracy and 0.8722 AUC."*
- **What NOT to claim:** Do NOT claim `Linear SVM` is a single uncalibrated hyperplane or that `CalibratedClassifierCV` used temporal CV folds.

### 3.2 `LinearSVC` Squared Hinge Loss vs. Standard L8 Hinge Loss *(ADJACENT — High Risk)*
- **Plain English from zero:** Standard SVM (L8) minimizes **hinge loss** $\max(0, 1 - y_i f(x_i))$ (linear penalty for margin violations). `scikit-learn`'s `LinearSVC` defaults to **squared hinge loss** $\max(0, 1 - y_i f(x_i))^2$ (quadratic penalty, differentiable everywhere, solved faster via coordinate descent in `liblinear`).
- **Why the team used it:** `LinearSVC` default in `NB2` Cell 5 L188 (`loss="squared_hinge"` is the implicit default).
- **Key limitation:** Squared hinge penalizes large margin outliers quadratically (more sensitive to noisy labels like pole-sitter DNFs than standard L1 hinge), and its dual doesn't have the exact sparse support-vector interpretation of L1 hinge. (Good fact: running `loss="hinge"` actually gives `80.43%` Test Acc and `0.8735` AUC—so the conclusion holds even stronger!)
- **Likely examiner question:** *"Your report says you compared hinge loss vs. log-loss, but `LinearSVC` defaults to squared hinge—which loss did you actually minimize?"*
- **20–30 second defensive answer:**
  > *"Good catch: `LinearSVC` defaults to `loss='squared_hinge'`, which is the smooth quadratic L2-hinge variant of the L8 SVM margin loss rather than L1 hinge. It still optimizes a maximum-margin boundary rather than probabilistic cross-entropy, and both converge to nearly identical test accuracy (~79.9%) and feature weights."*
- **What NOT to claim:** Do NOT insist you used standard L1 hinge loss.

### 3.3 Exact 3-Player Shapley Value Attribution ($\phi_A, \phi_B, \phi_C$) *(NOT MENTIONED IN CLASS — Very High Risk)*
- **Plain English from zero:** Imagine 3 teammates (`A`, `B`, `C`) playing a game together and earning a total score (here, Log-Loss reduction over a coin-flip null model $\ln 2$, or ROC-AUC gain over `0.50`). Because features correlate, the order in which you add groups changes each group's incremental gain. The **Shapley value** averages each group's marginal gain across **all $3! = 6$ possible arrival orders**:
  $$\phi_i = \frac{1}{|N|!} \sum_{\pi \in \Pi(N)} \big[ v(S_\pi(i) \cup \{i\}) - v(S_\pi(i)) \big]$$
- **Why the team used it:** Because Groups `A`, `B`, and `C` are correlated, naive single-group scores don't sum to 100%, and leave-one-out ignores shared signal. With only 3 groups, exact Shapley over all 6 permutations is fast and exact (`NB2` Cell 9 L499–526, citing Shapley 1953 Ref. [3]).
- **How it works & the big trap:** Look at why Group C gets **17.3%–19.0%** Shapley Log-Loss share (and **25.3%–25.5%** Shapley AUC share in NB2 Cell 9) even though `A+B → A+B+C` adds `≤ 0.0005` AUC:
  - In **2 of the 6 permutations** (`C` arrives first: $\emptyset \to \{C\}$), `C` gets huge credit (`0.778 - 0.500 = +0.278` AUC) because historical team circuit rates act as a **lagged proxy for team quality** when `A` and `B` are missing!
  - In the **2 permutations** where `C` arrives last (`A+B → A+B+C`), `C`'s marginal gain is **`~0.000`**.
  - Averaging those 6 permutations gives `C` ~18% (Log-Loss) / ~25% (AUC) even though its **conditional incremental value** given `A+B` is zero!
- **Key assumptions / limitations:**
  1. Evaluated on **Test** metrics (`2022–2024`), using a fixed null baseline (`0.50` AUC, `ln 2 = 0.6931` Log-Loss—valid here because Test Top-10 rate is `50.04%`).
  2. Unlike SHAP for individual predictions, this is **global dataset-level cohort ablation Shapley** (retraining 7 models per family), which gives correlated proxy groups non-zero credit whenever they enter early.
- **Likely examiner question:** *"Explain how you computed Fig. 3B—and if Group C is useless, why does your own Shapley bar give Group C 19% of the credit?"*
- **20–30 second defensive answer:**
  > *"We computed exact 3-player Shapley values by averaging each group's marginal Log-Loss reduction over all $3!=6$ arrival orders of A, B, and C, starting from a 50/50 null model ($\ln 2$). Group C receives 17–19% Shapley credit only because in the two orders where C enters first without A or B, historical constructor circuit rates act as a lagged proxy for persistent team strength (0.778 standalone AUC). Once A and B are already present, C's marginal gain drops to at most 0.0005 AUC—which is why leave-C-out ablation and L1 Lasso both confirm C is redundant."*
- **What NOT to claim:** Do NOT confuse this with TreeSHAP/KernelSHAP per-instance explanations, and do NOT say "Shapley proves Group C has 0% value."

### 3.4 Empirical Bayes / MAP Smoothing $(\sum y + m \cdot p_0)/(n + m)$ *(ADJACENT to L5–L6 — High Risk)*
- **Plain English from zero:** When a driver or circuit has only `0` or `1` prior race, a raw fraction like `1/1 = 100%` or `0/1 = 0%` is wildly noisy (and `0/0` is undefined). Adding $m$ "pseudo-observations" with prior rate $p_0$ pulls tiny samples toward a neutral F1 average (`0.50` Top-10 rate, `0.15` driver DNF, `0.10` mech DNF, `0.65` grid corr, `0.18` attrition, `0.75` retention), while letting real data dominate once $n \gg m$.
- **Bridge to L5–L6:** This is the **posterior mean of a Beta–Binomial model** with prior $\text{Beta}(\alpha = m p_0, \beta = m(1 - p_0))$—the direct generalization of Laplace (+1) smoothing from L5 Naive Bayes and Bayesian parameter estimation in L6!
- **Key assumption / limitation (THE TERMINOLOGY TRAP):** Slide 6 calls it *"Empirical Bayes / MAP Smoothing (Lectures 5–6)"*. Strictly speaking:
  1. True **Empirical Bayes** estimates $(p_0, m)$ from the empirical data distribution (which could risk leakage if done globally). Because you **fixed $(p_0, m)$ manually as domain priors**, it is **Bayesian posterior mean / m-estimate smoothing** (not Empirical Bayes, and note the *MAP* estimate of $\text{Beta}(\alpha,\beta)$ is $\frac{\sum y + \alpha - 1}{n + \alpha + \beta - 2}$, whereas $\frac{\sum y + m p_0}{n + m}$ is the **posterior mean**—equal to MAP only if shifted by $+1$!).
  2. Fixed priors (`m = 2, 3, 4`) were chosen by domain judgment, not tuned via Validation.
- **Likely examiner question:** *"Slide 6 says 'Empirical Bayes / MAP Smoothing (Lectures 5–6)'. What makes it 'Empirical' Bayes if your priors are hard-coded, and isn't $(\sum y + m p_0)/(n+m)$ the posterior mean rather than the MAP?"*
- **20–30 second defensive answer:**
  > *"That's a fair precision point: because we fixed neutral domain priors like $p_0=0.50$ and $m \in \{2,3,4\}$ manually to avoid any target peeking, strictly speaking it is Beta–Binomial posterior-mean (or m-estimate) smoothing—the direct generalization of Laplace smoothing from L5–L6—rather than data-estimated Empirical Bayes. We used fixed priors specifically so zero global target statistics could leak into early rounds or cold-start rookies."*
- **What NOT to claim:** Do NOT claim you estimated hyperparameters via Empirical Bayes marginal likelihood or that the formula is exact Beta MAP without the $-1/-2$ terms.

### 3.5 Brier Score & Probabilistic Calibration (`brier_score_loss`, `log_loss`) *(NOT MENTIONED / IN SYLLABUS L3 — High Risk)*
- **Plain English from zero:**
  - **Log-Loss** $= -\frac{1}{N}\sum [y_i \ln p_i + (1-y_i)\ln(1-p_i)]$ (the exact L3 Logistic Regression loss; punishes confident wrong predictions harshly—e.g., predicting `94%` on a pole-sitter who DNFs costs `-\ln(0.06) = 2.81`).
  - **Brier Score** $= \frac{1}{N}\sum (p_i - y_i)^2$ (mean squared error of predicted probabilities; bounded in $[0, 1]$, `0.25` for a 50/50 coin flip, lower is better, gentler on extreme outliers than Log-Loss).
- **Why the team used it:** Accuracy only checks whether $p \ge 0.5$; Log-Loss and Brier check whether predicted probabilities are actually trustworthy (calibration + sharpness). Both are **strictly proper scoring rules** (minimized in expectation only by the true conditional probability $P(y=1\mid x)$).
- **Key limitation:** Neither Log-Loss nor Brier alone separates *calibration error* (reliability) from *discrimination* (resolution)—a reliability diagram or ECE wasn't included in the final report.
- **Likely examiner question:** *"What is the Brier score in Table 2, what value does a random 50/50 predictor get, and how does it differ from Log-Loss?"*
- **20–30 second defensive answer:**
  > *"Brier score is simply the mean squared error between predicted probabilities and binary outcomes, $\frac{1}{N}\sum (p_i - y_i)^2$, where a 50/50 coin flip gets 0.25 and 0 is perfect. Like Log-Loss from L3, it is a strictly proper scoring rule that rewards well-calibrated probabilities, except Brier penalizes extreme confident misses quadratically rather than logarithmically—which is helpful in F1 where pole-sitter DNFs create unavoidable 90%+ misses."*
- **What NOT to claim:** Do NOT claim you plotted calibration curves / ECE in the final report (those were removed before `1086906`).

### 3.6 ROC-AUC & The `grid <= 10` Binary-AUC Trap *(UNCERTAIN — High Risk)*
- **Plain English from zero:** **ROC-AUC** is the area under the True Positive Rate vs. False Positive Rate curve across all decision thresholds $t \in [0, 1]$. Equivalently, it equals the **probability that the model assigns a higher score to a randomly chosen Top-10 finisher than to a randomly chosen non-Top-10 finisher** (`0.50` = random, `1.00` = perfect ranking).
- **Why the team used it:** Threshold-independent ranking quality—used to select `C` on Validation (`2017–2021`) and compare factor-group subsets cleanly without committing to a single cutoff.
- **Key limitation & THE HUGE TRAP:**
  1. In `NB2` Cell 7 L368, `grid <= 10` passes hard `{0, 1}` predictions into `roc_auc_score`, yielding **`0.7712`** (which is just **balanced accuracy**, a single-point ROC curve). If you rank drivers by continuous `-grid_clean`, the Test ROC-AUC of grid position alone is **`0.8316`**!
  2. ROC-AUC ignores probability calibration (any strictly monotonic rescaling gives the exact same AUC).
- **Likely examiner question:** *"Why is `grid <= 10`'s ROC-AUC equal to its exact accuracy (0.7712), and isn't comparing a binary rule's AUC against continuous model probabilities unfair?"*
- **20–30 second defensive answer:**
  > *"You're right—because `grid <= 10` outputs binary 0/1 decisions rather than continuous scores, its ROC curve has only one interior point, so `roc_auc_score` equals balanced accuracy (0.7712, matching accuracy because Test is 50.0% balanced). For a fair continuous ranking baseline, Group A alone—dominated by grid/qualifying rank—reaches ~0.850 AUC (and `-grid_clean` alone is ~0.832), so adding rolling form still delivers a solid +0.022 to +0.041 true ranking lift."*
- **What NOT to claim:** Do NOT claim your models beat grid position's ranking power by `+0.10` AUC (`README.md` L55 overstates this!).

### 3.7 Chronological Split & Rolling `.shift(1)` Panel Features *(ADJACENT / NOT MENTIONED — Medium–High Risk)*
- **Plain English from zero:** In time-ordered sports data, random train/test splits let future races (e.g., November car upgrades) leak backward into March predictions. We split strictly by season (`2010–2016` Train, `2017–2021` Val, `2022–2024` Test), aggregate team/circuit stats to `(entity, raceId)` so teammates in the same race don't leak into each other, and apply `.shift(1)` so race $t$ only sees races $< t$.
- **Key question examiners love (from `reports/doubts.txt`!):** *"When predicting Round 10 of 2024 (Test), your rolling features look at Rounds 5–9 of 2024—isn't that test-set leakage?"*
- **20–30 second defensive answer:**
  > *"No—because the model weights, imputer medians, and scaler statistics are completely frozen on 2010–2021 and never updated on 2022–2024. Reading Rounds 5–9 of 2024 before Round 10 starts simply simulates real-world pre-race deployment: on Sunday morning before Round 10, Rounds 5–9 are already historical past, while `.shift(1)` guarantees Round 10 never sees its own outcome or any future race."*
- **What NOT to claim:** Do NOT claim you ran 5-fold expanding-window CV in NB2 (NB1 mentioned it, NB2 used a single chronological Train/Val split).

### 3.8 VIF, Mutual Information (`mutual_info_classif`), Spearman $\rho$, Wilson CI *(EDA-Only in NB1 — Medium Risk)*
- **Plain English from zero:**
  - **VIF** (Variance Inflation Factor, `NB1` Cell 10): $\text{VIF}_j = \frac{1}{1 - R_j^2}$, where $R_j^2$ regresses feature $j$ on all other features. `VIF > 10` signals severe multicollinearity (`grid_clean = 139.9`, `qualy_pos = 104.1`, `grid_pct = 53.5`, `const_roll10_avg_pos = 22.2`)—directly justifying L2/L1 regularization!
  - **Mutual Information** (`NB1` Cell 10): From **L9 Information Theory**, $I(X; Y) = H(Y) - H(Y \mid X)$ measures nonlinear statistical dependence in nats (`sklearn`'s `mutual_info_classif` estimates continuous MI using a k-NN entropy estimator, Kraskov et al.).
  - **Spearman $\rho$** (`NB1` Cell 8 & 10): Pearson correlation computed on **ranks** (captures monotonic, not just linear, grid-to-finish ordering at each circuit for `circuit_hist_grid_corr`).
  - **Wilson 95% CI** (`NB1` Cell 14): Better binomial proportion confidence interval than $\hat{p} \pm 1.96\sqrt{\hat{p}(1-\hat{p})/n}$ when $\hat{p}$ is near 0% or 100% or $n$ is small (never goes below 0% or above 100%).
- **Defensive answer if probed on any of these:** State the one-line definition above and note clearly that VIF/MI/Wilson were **EDA diagnostics on Dev (`2010–2021`) in Notebook 1**—only Spearman $\rho$ enters the model as one Group C feature (`circuit_hist_grid_corr`), which L1 Lasso drops to zero anyway.

### 3.9 Critique of Unrun Syllabus Models (Naive Bayes, k-NN, Decision Trees, Ensembles) *(IN SYLLABUS L5, L7, L9, L10 — High Risk)*
- **The Trap:** Report Abstract (`p. 1`), Slide 3 (`Bullet 4`), and NB2 Cell 0 explicitly reject **Naive Bayes**, **k-NN**, and **Trees/Ensembles** *without running them as empirical controls* in the final notebook (even though NB1 Cell 17 promised to benchmark 9 curriculum models!).
- **Likely examiner question:** *"You reject Random Forests, Decision Trees, RBF SVM, and Naive Bayes in text—how do you know a non-linear model wouldn't beat 79.9% without actually testing one?"*
- **20–30 second defensive answer:**
  > *"We chose to stay focused on L2/L1 Logistic Regression and Linear SVM because (1) Fig. 1A already showed a smooth monotonic diagonal transition in `(Grid, Form)` space, (2) our VIF audit showed extreme collinearity up to 140 which breaks Naive Bayes independence and distorts Euclidean k-NN distances, and (3) post-hoc error auditing showed 59.1% of False Positives are unpredictable DNFs, leaving only 3.8% classified pace misses—limiting headroom for non-linear models. We acknowledge that testing a regularized Random Forest or RBF SVM empirically would strengthen H2 further."*
- **What NOT to claim:** Do NOT claim you experimentally proved trees overfit the 2022 regulation shift—you hypothesized and justified it theoretically, you did not run trees in NB2.

### 3.10 Bayes Error Ceiling Claim (`80–84%`) & Post-Hoc DNF Decomposition *(IN SYLLABUS L4/L5 Concept — High Risk)*
- **Plain English from zero:** The **Bayes error rate** (L5) is the theoretical lowest error rate achievable by *any* classifier given the true distribution $P(Y \mid X)$, caused by irreducible noise $\sigma^2$ (L4 Bias–Variance). Here, checking False Positives *after* the race shows `75/127` (`59.1%`) retired or DNS/DSQ, leaving `52/1,359` (`3.8%`) classified pace misses—suggesting pre-race tabular data faces an empirical ceiling around `80–84%`.
- **Key limitation:** Counting DNFs among **False Positives** is an *intuitive lower bound on unavoidable noise*, not the exact theoretical Bayes error (some DNFs might partially correlate with team unreliability `const_roll10_mech_dnf_rate`, and False Negatives `147` are not decomposed into pace vs. chaos cleanly—saying `87.1%` occurred in races with `≥ 2` DNFs is weak because *most* F1 races have `≥ 2` DNFs!).
- **Likely examiner question:** *"Wait—almost EVERY F1 race has at least 2 retirements! Doesn't '87.1% of False Negatives occurred in races with ≥ 2 retirements' just reflect the base rate of F1 races?"*
- **20–30 second defensive answer:**
  > *"That's a very sharp point: with an average ~15% DNF rate across 20 cars (~3 DNFs per race), most races do have at least 2 retirements, so 87.1% alone isn't causal proof—it's descriptive context. The stronger evidence for the noise floor is the False Positive audit: 75 of our 127 False Positives (59.1%) were drivers like pole-sitters Verstappen and Leclerc retiring with mechanical or Lap-1 failures, leaving only 52 classified pace misses (3.8% of all starts)."*
- **What NOT to claim:** Do NOT claim `59.1%` mathematically proves the exact Bayes error rate, or that `87.1%` proves False Negatives are impossible to predict.

---

## 4. Report-First Inconsistency Audit

*(Note on deadline editability: Project Deliverables ZIP closed 2026-12-14 23:59 Europe/Madrid; Project Presentations PDF closes 2026-12-15 23:59 in Moodle. Mark below assumes report is locked after Dec 14 23:59 while presentation PDF is still editable until Dec 15 23:59.)*

| # | Issue & Exact Evidence | Severity | Real Error vs. Underspecified | Safest Oral Correction | Edit Before Deadline? |
|---|---|---|---|---|---|
| 1 | **"2024's 15-year-low mechanical DNF rate (11.3%)"** — `reports/final_report.pdf` p. 5 (Sec. 5.1) calls `11.3%` the *mechanical* DNF rate. In `data/processed/f1_modeling_2010_2024.csv` & NB1 Cell 5, `11.3%` (`54/479`) is **total** `is_dnf`; actual `is_mech_dnf` in 2024 is **`5.0%`** (`24/479`). Slide 12 correctly says `11.3% low DNF`. | **CRITICAL** | **Real factual error** in Report | Say *"11.3% overall DNF rate—the lowest in our 15-year window—with mechanical DNFs down to 5.0%"*. | **Report:** fix if still before Dec 14 23:59; **Slides:** already accurate. |
| 2 | **"Verified Zero Leakage (0.0000)" adversarial mutation test missing from code** — `README.md` L21 claims *"adversarial future-mutation and same-race-mutation invariance tests (`max_abs_diff == 0.0`)"*; Slide 4 title says *"Verified Zero Leakage (0.0000)"*. Yet `tests/test_pipeline.py` has only 5 static CSV checks, and NB1 Cell 8 writes `"leakage_audit": {"status": "NOT_RUN", ...}`! | **CRITICAL** | **Real discrepancy** (stale claim from earlier code) | Do not cite `0.0000` mutation test unless re-run; cite the 5 automated tests in `tests/test_pipeline.py` plus structural race-level `.shift(1)` code inspection. | **Slides:** remove `(0.0000)` from Slide 4 title before Dec 15 23:59 if possible. |
| 3 | **"Hinge Loss" claimed vs. `squared_hinge` + 5-fold `StratifiedKFold` ensemble actually run** — Report p. 4 (Sec. 4.1) & Slide 3 claim hinge-loss margin comparison; NB2 Cell 5 L188–190 runs `LinearSVC` (`loss="squared_hinge"` default) inside `CalibratedClassifierCV(cv=5)`. | **HIGH** | **Underspecified / technical inaccuracy** | Acknowledge `LinearSVC` uses `squared_hinge` and 5-fold Platt scaling inside Train/Dev; note uncalibrated single `LinearSVC` achieves `80.06%` Acc / `0.8722` AUC (and L1 `hinge` achieves `80.43%` / `0.8735`). | Optional (small precision; easy to handle orally). |
| 4 | **`grid <= 10` ROC-AUC = `0.7712` compares binary `{0,1}` output vs. continuous probabilities** — Report Table 2 (p. 3), Fig. 2B (p. 4), Slide 7, NB2 Cell 7 L368, `README.md` L55 (`+0.1007 to +0.1016 ROC-AUC`). Continuous `-grid_clean` already gets **`0.8316`** Test AUC. | **HIGH** | **Methodological overstatement** | Clarify `0.7712` is the hard binary rule's balanced accuracy; vs. continuous grid ranking (`0.8316`), true AUC gain is `+0.041` (and vs. full Group A `0.850`, Form adds `+0.022–0.024`). | **Slides:** do not verbally boast "+0.10 AUC"; keep Table 2 numbers consistent with report. |
| 5 | **Unexplained negative coefficient on `drv_roll5_pos_gained` (`-0.151` L2, `-0.041` L1, `-0.050` SVM)** — Report Fig. 5A (p. 5), Slide 10, NB2 Cell 11 L699. Positive `positions_gained` = gained places, yet weight is negative! | **HIGH** | **Underspecified (sign paradox)** | Explain ceiling/floor effect: front-runners starting P1–P3 cannot gain many spots (`corr = -0.215` with `top10`, `+0.310` with `grid_clean`), so positive historical positions gained proxies for starting further back. | No edit needed; prepare crisp oral answer. |
| 6 | **2022 Sprint weekends contaminate `grid_penalty_drop` (`12/83` Test penalty drops)** — Slide 14 Card 5 claims *"Sprint Weekends (18 GPs, 360 rows): Features use Sunday GP qualifying & grid cleanly"*. In 2021–2022, Saturday Sprints set Sunday's grid (`102/120` rows have `grid_clean != qualy_pos`, including `12` of the `83` Test `grid_penalty_drop >= 3` rows!). | **HIGH** | **Real semantic mismatch** (not target leakage, since Sprint is Saturday) | Clarify that in 2021–2022 Sprints, `grid_penalty_drop` captures Saturday Sprint losses as well as penalties—still strictly pre-Sunday-race (zero leakage), though imperfect naming. | **Slides:** optional wording tweak on Slide 14 Card 5 before Dec 15 23:59. |
| 7 | **"Unmapped constructors (e.g., Haas 2016) get isolated `team_<ref>` slugs"** — Report p. 3 (Sec. 3.2) & Slide 14 Card 2. In `src/data.py` L94, Haas (`ID 210`) IS explicitly mapped (`kannapolis_haas`), and **0** constructors in 2010–2024 hit the `team_<ref>` fallback! | **MEDIUM** | **Real minor inaccuracy** | Say *"Haas 2016 has its own isolated canonical lineage (`kannapolis_haas`), and any future/unmapped team defaults to `team_<constructorRef>`"*. | Low priority (optional tweak on Slide 14). |
| 8 | **"CV folds" / "5-fold expanding-window CV" / "9 ML algorithms" drift between NB1, Report p. 2, and NB2** — Report p. 2 Sec. 2.1 says *"inside CV folds"*; NB1 Cells 0, 5, 8, 12, 17 describe 5-fold expanding-window CV & 9 models & 3 baselines; NB2 Cell 2 mentions `(and optional probability threshold)`. NB2 actually runs a **single chronological Train/Val split** (`2010–16` / `2017–21`), 2 linear families, 1 baseline, default `0.50` threshold. | **MEDIUM** | **Evolution drift (Follow-up 1 → Follow-up 2)** | Explain openly: *"Follow-up #1 proposed a broad 9-model / expanding-CV roadmap, and after EDA revealed clean diagonal linear separability we deliberately narrowed Follow-up #2 to a disciplined 2-family linear comparison on a fixed Train/Val/Test split."* | No edit needed; own the intentional scope refinement. |
| 9 | **Fig. 1B plots 2010–2024 (including Test years 2022–2024) under "EDA (Dev 2010–2021 Only)"** — Report p. 2 Sec. 2.2 & Fig. 1B (p. 3), Slide 5 title, NB1 Cell 16 L947 (`mod_df`). | **MEDIUM** | **Underspecified / title mismatch** | Point out Panel B plots only *pre-race feature continuity* (constructor rolling pace across rebrands, zero target `top10` values), whereas all feature-target EDA (Panel A, Table 1) is strictly 2010–2021. | Low priority; clarify orally on Slide 5. |
| 10 | **Warm-start window `"1995–2009"` vs. `1950+` used for `drv_career_starts_log`** — Report p. 2 Sec. 2.1 & Slide 3 say `1995–2009`; NB1 Cell 7 L457–465 pulls `drv_career_starts_log` from full `1950+` `tables["results"]` (adding 52 pre-1995 starts for M. Schumacher & 32 for R. Barrichello). | **LOW–MED** | **Minor code-vs-text mismatch** | If asked, acknowledge career starts used full `1950+` history (strictly more accurate for veterans like Schumacher/Barrichello), while rolling/circuit stats used `1995–2009`. | No edit needed. |
| 11 | **Shapley AUC (`C = 25.3%–25.5%`) omitted from Report; Report claims "nearly 100% of predictable Top-10 variance"** — Report Abstract (p. 1) & Sec. 5.2 (p. 5) vs. NB2 Cell 9 output (`share_C_pct = 25.4%` AUC, `19.0%` Log-Loss). Also AUC is ranking, not "variance explained" ($R^2$). | **MEDIUM** | **Overstatement in prose** | Replace "100% of variance" verbally with *"nearly 100% of achievable pre-race ROC-AUC and Log-Loss reduction"*; explain proxy credit in Shapley vs. `≤ 0.0005` marginal gain. | No edit needed; use careful phrasing orally. |
| 12 | **No statistical significance test in Report/NB2 + within-race correlation caveat** — Report & NB2 show `+2.72 to +2.80 pp` lift without `p`-values or CIs. (Verified locally: exact McNemar vs. `grid <= 10` gives `p = 0.0042` SVM, `p = 0.0073` L2, `p = 0.0087` L1—note standard McNemar assumes independent rows, ignoring 20-car same-race correlation!) | **MEDIUM** | **Underspecified** | Cite the exact McNemar `p < 0.01` as supporting evidence if asked, while honestly noting drivers within the same race are not fully independent. | No edit needed. |
| 13 | **Independent per-driver predictions violate exact 10-finishers-per-race constraint** — NB2 Cell 7 predicts `7` to `12` Top-10 finishers per race (`exact 10` in only `27/68` Test races). | **MEDIUM** | **Design limitation (unmentioned)** | Acknowledge binary per-driver classification doesn't enforce $\sum_{i=1}^{20} \hat{y}_i = 10$; ranking Top-10 probabilities per race is a clean, natural extension (future work). | No edit needed. |
| 14 | **Fig. 6C plots `All Test`, `Penalty`, `Midfield`, `2022` and omits `2023` & `2024` (where 2024 lift is `-0.84 pp` L2 / `-0.21 pp` SVM)** — Report Fig. 6C (p. 6), Slide 12, NB2 Cell 13 L833 (`slice_df.iloc[:4]`). | **LOW–MED** | **Visual selectivity (mitigated in text)** | Proactively point to the 2024 callout box on Slide 12 and Report Sec. 5.1 (`0.914` AUC, `83.5%` SVM vs `83.7%` rule) to show full transparency. | No edit needed. |
| 15 | **Linear SVM `C = 0.0005` hits the left boundary of `C_GRID`** — NB2 Cell 5 L178 (`C_GRID = [0.0005, ..., 10]`). Verified locally: smaller `C` (`0.0002`, `0.0001`) lowers Val AUC (`0.8414`, `0.8409`), so `0.0005` is genuinely optimal. | **LOW–MED** | **Underspecified** | State that testing below `0.0005` confirmed Validation AUC declines (`0.8414` at `2e-4`), so `0.0005` is a true peak, not an unsearched boundary. | No edit needed. |
| 16 | **`scikit-learn>=1.5` in `requirements.txt` vs. `l1_ratio` API in NB2 Cell 5** — `NB2` uses `LogisticRegression(l1_ratio=0.0)` and `(l1_ratio=1.0, solver="liblinear")` (sklearn 1.8–1.10 API; emits `FutureWarning` on 1.10 for `C` and `liblinear`, and behaves differently on sklearn 1.5–1.7 where `penalty='l2'` was default!). | **LOW–MED** | **Library version sensitivity** | If asked about reproducibility, note NB2 was executed on modern scikit-learn (`1.8+` / `1.10`) where `l1_ratio=0.0/1.0` replaces `penalty='l2'/'l1'`. | No edit needed unless re-zipping. |
| 17 | **Minor Metadata & Naming Nits** — `README.md` L7, 42–43 list Dec 16 & 18 instead of Dec 14/15 Campus deadlines; `9` of `85` `grid==0` rows are DNS/Withdrew (`38` total `dns_dnq_dsq` rows including DSQs of Hamilton/Leclerc/Russell in Test); Report Table 1 abbreviates column names (`const_season_pts` vs `const_season_pts_per_race`). | **LOW** | **Minor / cosmetic** | Only clarify if asked (e.g., DSQs like COTA '23 and Spa '24 are unpredictable post-race events, so they properly sit in the `DNS/DSQ` irreducible FP bar of Fig. 6B). | No edit needed. |

---

## 5. Focused Q&A Drill — Top 20 Most Likely Examiner Questions

*(Ordered by `Probability × Damage`)*

1. **Q1:** *"Explain Platt scaling. How did you turn Linear SVM margins into probabilities, and what does `cv=5` inside `CalibratedClassifierCV` actually do?"*
   - **Trap:** Out-of-syllabus calibration + hidden 5-fold non-temporal ensemble.
   - **Model Answer:** *"Platt scaling fits a 1D logistic curve $1/(1+\exp(Af+B))$ on out-of-fold SVM margins $f=w^\top x+b$. Using `cv=5` inside Train/Dev fits 5 stratified fold SVMs and averages their calibrated probabilities—never touching Test 2022–2024—and an uncalibrated single `LinearSVC` gives almost identical 80.1% accuracy and 0.8722 AUC."*

2. **Q2:** *"How are your Shapley values in Fig. 3B computed, and why does Group C get 19% credit if you claim C is redundant?"*
   - **Trap:** Out-of-syllabus game theory + apparent contradiction between `19%` Shapley and `0.0005` marginal AUC.
   - **Model Answer:** *"We averaged each group's marginal Log-Loss reduction across all $3!=6$ arrival orders of A, B, C starting from a 50/50 null model ($\ln 2$). Group C earns 17–19% credit only in the orders where it enters before A and B, acting as a lagged proxy for team strength (0.778 standalone AUC). Conditioned on A+B, C's marginal gain is $\le 0.0005$ AUC."*

3. **Q3:** *"When predicting a 2024 Test race, your rolling features use earlier 2024 races—isn't that test-set leakage?"*
   - **Trap:** Confusing frozen-parameter temporal inference with training leakage.
   - **Model Answer:** *"No: all model weights, imputer medians, and scaler parameters are frozen on 2010–2021. Reading Rounds 5–9 of 2024 before Round 10 starts simply mirrors real-world pre-race availability; `.shift(1)` strictly prevents Round 10 from seeing itself or any future round."*

4. **Q4:** *"You claim `Logistic Regression` and `Linear SVM` beat non-linear models like Random Forests and RBF SVM—but you never ran them. How do you defend H2?"*
   - **Trap:** Unverified empirical claim against syllabus models (L8/L9/L10).
   - **Model Answer:** *"We restricted scope intentionally based on three pieces of evidence: Fig. 1A shows a smooth monotonic diagonal boundary in `(Grid, Form)` space, extreme VIF multicollinearity up to 140 favors shrinkage over Naive Bayes/k-NN, and only 3.8% of starts are classified pace misses (59.1% of FPs are DNFs). We agree running a regularized tree ensemble or RBF SVM as an empirical check is a fair next step."*

5. **Q5:** *"Look at Fig. 5A: why does `drv_roll5_pos_gained` have a NEGATIVE weight in all three models? Shouldn't gaining more positions help you score points?"*
   - **Trap:** Domain sign paradox caused by ceiling/floor selection bias.
   - **Model Answer:** *"Because of a grid ceiling effect: front-runners starting P1–P3 cannot gain positions (average `-0.58` for Top-10 finishers), whereas backmarkers starting P17–P20 gain spots whenever cars ahead retire (`+0.58` for non-Top-10). So after controlling for current grid, high historical positions gained partly proxies for drivers who routinely qualify at the back."*

6. **Q6:** *"Why does `grid <= 10` have an ROC-AUC of 0.7712—identical to its accuracy? Isn't that an unfair comparison against continuous probabilities?"*
   - **Trap:** Calling `roc_auc_score` on binary `{0,1}` predictions.
   - **Model Answer:** *"Yes—evaluating ROC-AUC on a hard binary rule yields balanced accuracy (0.7712). Compared against continuous grid ranking (`-grid_clean`, 0.8316 Test AUC) or full Group A (0.850), adding Rolling Form still produces a genuine +0.022 to +0.041 ranking lift."*

7. **Q7:** *"Slide 6 calls your smoothing 'Empirical Bayes / MAP (Lectures 5–6)'. If $p_0$ and $m$ are fixed constants, why call it Empirical Bayes?"*
   - **Trap:** Confusing fixed-prior Beta–Binomial posterior mean with Empirical Bayes.
   - **Model Answer:** *"Precisely speaking, with fixed neutral domain priors like $p_0=0.50, m=2$, it is Beta–Binomial posterior-mean (m-estimate) smoothing—generalizing L5 Laplace smoothing—rather than data-estimated Empirical Bayes. Fixing priors manually guaranteed zero target-statistic leakage."*

8. **Q8:** *"Your report says 2024 had a 15-year-low mechanical DNF rate of 11.3%. Is 11.3% mechanical DNFs or all DNFs?"*
   - **Trap:** Direct factual slip on Report p. 5 Sec. 5.1.
   - **Model Answer:** *"Good catch—11.3% (54/479) is 2024's **total** non-finish/DNF rate (our Slide 12 states 'low DNF'). Mechanical DNFs alone were 5.0% (24/479), also a 15-year low—both reflect high 2024 reliability that reduced upsets."*

9. **Q9:** *"Slide 4 claims 'Verified Zero Leakage (0.0000)' and README mentions adversarial mutation tests. Where is that test in your code?"*
   - **Trap:** Claimed test was stripped before final delivery (`leakage_audit: "NOT_RUN"` in NB1).
   - **Model Answer:** *"The 5 automated tests currently in `tests/test_pipeline.py` verify schema disjointness, zero forbidden in-race columns, pit-lane scrubbing, and temporal split boundaries (`2021 < 2022`). The mutation test was run during early development and is not inside the cleaned notebook—we rely on structural race-level `.shift(1)` verification in NB1 Cells 7–8."*

10. **Q10:** *"Does `LinearSVC` minimize the L8 hinge loss, or squared hinge loss? Does it matter?"*
    - **Trap:** Default `loss="squared_hinge"` in `LinearSVC`.
    - **Model Answer:** *"It uses `LinearSVC`'s default `squared_hinge`, which squares margin violations and is smooth for fast coordinate descent. It penalizes extreme outliers (like pole-sitter DNFs) slightly more than L1 hinge, though standard `loss='hinge'` achieves virtually identical—slightly higher—test performance (~80.4% Acc, 0.8735 AUC)."*

11. **Q11:** *"Why did you only use L2 and L1 Logistic Regression? What is the exact geometric difference between L1 and L2, and why did L1 keep 9 features on Train vs. 10 on Dev?"*
    - **Trap:** Core L4 theory + apparent 9 vs. 10 mismatch in Fig. 4B vs. Sec. 4.3.
    - **Model Answer:** *"L2 adds $\frac{1}{2}\|w\|_2^2$ (circular constraint, shrinks collinear weights smoothly without zeroing them); L1 adds $\|w\|_1$ (diamond constraint with corners on the axes, driving weak weights to exact zero). With `C = 0.01` locked on Validation, L1 kept 9/26 on Train (`n=3,057`, Fig. 4B) and 10/26 on the larger Dev refit (`n=5,077`, adding 1 Group A feature while still keeping 0/7 Group C)."*

12. **Q12:** *"Your model predicts each driver independently. In a real F1 race, exactly 10 drivers score points—how many does your model predict per race?"*
    - **Trap:** Per-row binary classification ignores race-level cardinality constraint.
    - **Model Answer:** *"Because we threshold independent per-driver probabilities at 0.50, L2 Logistic predicts between 7 and 12 Top-10 finishers per race (exactly 10 in 27 of 68 Test races). Selecting the top-10 ranked probabilities per race is a clean structured-output extension for future work."*

13. **Q13:** *"Why did Linear SVM pick `C = 0.0005`, the very lowest value in your grid? How do you know the optimum isn't even smaller?"*
    - **Trap:** Hyperparameter hitting grid boundary.
    - **Model Answer:** *"Checking smaller values below `0.0005` shows Validation AUC declines (`0.8414` at `2e-4`, `0.8409` at `1e-4`), so `0.0005` is genuinely an interior peak—heavy regularization is needed because of strong multicollinearity across the 26 features."*

14. **Q14:** *"Is +2.80 percentage points on n = 1,359 statistically meaningful, or could it just be noise?"*
    - **Trap:** No significance test in report + non-independence within races.
    - **Model Answer:** *"An exact paired McNemar test on the 1,359 test rows yields $p = 0.0042$ for Linear SVM (103 wins vs. 65 losses against `grid <= 10`) and $p = 0.0073$ for L2 Logistic. We softened 'significantly' to 'consistently' in the report both because we kept the final notebook compact and because 20 drivers within the same race are correlated rather than strictly i.i.d."*

15. **Q15:** *"Report p. 2 says 'imputed strictly inside CV folds' and Notebook 1 mentions 5-fold expanding-window CV, yet Notebook 2 uses one fixed Train/Val split. Which one did you actually do?"*
    - **Trap:** Follow-up #1 → Follow-up #2 methodology drift.
    - **Model Answer:** *"In Follow-up #2 we used a single strict chronological Train (`2010–2016`) / Validation (`2017–2021`) split to tune `C`, then refit on Dev (`2010–2021`) for Test (`2022–2024`). Inside every split, `SimpleImputer(median)` and `StandardScaler` fit strictly inside the scikit-learn `Pipeline`, never globally."*

16. **Q16:** *"Why did you plot 2022 in Fig. 6C and leave out 2024, where your L2 model actually lost to `grid <= 10` by -0.84 pp?"*
    - **Trap:** Perceived cherry-picking in Fig. 6C.
    - **Model Answer:** *"Fig. 6C kept 4 bars for legibility, and we explicitly highlighted 2024 in both Section 5.1 of the report and the bottom-right callout on Slide 12: in 2024 our models still reached 0.914 ROC-AUC, while the unusually low 11.3% total DNF rate meant starting order held unusually well (83.7% rule vs. 83.5% SVM)."*

17. **Q17:** *"Wait—on 2022 Sprint weekends, didn't the Saturday Sprint set Sunday's grid? So isn't `grid_penalty_drop` counting Sprint overtakes/crashes as grid penalties?"*
    - **Trap:** F1 domain rules for 2021–2022 vs. 2023–2024 Sprint weekends.
    - **Model Answer:** *"Yes, in 2021–2022 (12 of our 83 test `grid_penalty_drop >= 3` rows), `grid_clean - qualy_pos` captures Sprint position losses as well as FIA penalties. Because the Sprint finishes on Saturday before Sunday lights out, there is zero Sunday leakage, though naming it `grid_vs_qualy_drop` would be more exact."*

18. **Q18:** *"You say 87.1% of False Negatives occurred in races with ≥ 2 retirements—doesn't almost every F1 race have at least 2 retirements?"*
    - **Trap:** Missing base-rate comparison.
    - **Model Answer:** *"Yes—with ~3 DNFs per race on average, that statistic is descriptive context rather than a causal proof. Our core noise-floor evidence is the False Positive audit, where 59.1% (75/127) of misses were actual retirements or DNS/DSQ of predicted points finishers."*

19. **Q19:** *"Why didn't you normalize `C` differently across L1, L2, and SVM, and why are the SVM coefficients in Fig. 5A much smaller in magnitude than L1/L2?"*
    - **Trap:** Scale of standardized weights across different loss functions and `C` values.
    - **Model Answer:** *"Because `Linear SVM` uses `C = 0.0005` (10×–20× stronger regularization than L2's `0.005` and L1's `0.01`) and minimizes squared hinge loss rather than log-loss, its raw weight magnitudes are smaller (~0.07 vs ~0.23). That's why Fig. 5B compares **relative shares** of total $\|w\|_1$ per group, where all three models agree (96–100% on A+B)."*

20. **Q20:** *"How does your pipeline handle a brand-new rookie, a brand-new team like Haas 2016, or a new track like Las Vegas 2023 without crashing or leaking?"*
    - **Trap:** Cold-start edge cases & `Haas 2016` mapping detail.
    - **Model Answer:** *"No driver IDs enter the model. Rookies (55 debuts) get neutral Beta–Binomial rates (`0.50` Top-10, `0.15` DNF, $m=2$), zero prior starts, and in-fold median imputation for `drv_roll5_avg_pos`. New teams (8 Race-1 debuts, including Haas in its isolated `kannapolis_haas` lineage) use the same neutral priors and fold-imputed rolling averages until Race 2; new circuits fall back to neutral F1 averages (`0.65` grid corr, `0.18` attrition, `0.75` retention) with zero NaNs."*

---

## 6. One-Page Whiteboard Cheat Sheet (Out-of-Syllabus Formulas & Rules)

1. **Regularized Logistic Regression (L2 & L1, L3–L4):**
   $$\min_{w, b} \; \frac{1}{2}\text{Penalty}(w) + C \sum_{i=1}^{N} \ln\!\Big(1 + \exp\big(-y_i (w^\top x_i + b)\big)\Big), \quad y_i \in \{-1, +1\}$$
   - **L2 (Ridge):** $\text{Penalty}(w) = \|w\|_2^2$ (shrinks collinear weights smoothly). **L1 (Lasso):** $\text{Penalty}(w) = 2\|w\|_1$ (zeros irrelevant features).
   - **Smaller $C$ = stronger regularization** ($C \propto 1/\lambda$).
2. **Linear SVM (`LinearSVC`, L8 + squared hinge):**
   $$\min_{w, b} \; \frac{1}{2}\|w\|_2^2 + C \sum_{i=1}^{N} \max\!\big(0,\; 1 - y_i(w^\top x_i + b)\big)^2$$
   *(Standard L8 SVM uses power `1` instead of `2`; `LinearSVC` defaults to `loss="squared_hinge"`.)*
3. **Platt Scaling (Sigmoid Calibration for SVM):**
   $$P(y=1 \mid f) = \frac{1}{1 + \exp(A f + B)}, \quad f = w^\top x + b$$
   - Fit $(A, B)$ by maximum likelihood (binary cross-entropy) on **out-of-fold** margins (`cv=5` inside Train/Dev).
4. **Log-Loss vs. Brier Score (Proper Probabilistic Scoring Rules):**
   $$\text{Log-Loss} = -\frac{1}{N}\sum_{i=1}^N \big[y_i \ln p_i + (1-y_i)\ln(1-p_i)\big] \quad (\text{50/50 null} = \ln 2 \approx 0.693)$$
   $$\text{Brier} = \frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2 \quad (\text{50/50 null} = 0.25)$$
5. **ROC-AUC (Mann–Whitney / Ranking Interpretation):**
   $$\text{AUC} = P\!\big(s(x^+) > s(x^-)\big) + \tfrac{1}{2}P\!\big(s(x^+) = s(x^-)\big)$$
   - On hard `{0,1}` predictions (like `grid <= 10`), $\text{AUC} = \frac{\text{TPR} + \text{TNR}}{2}$ (**balanced accuracy**).
6. **Exact 3-Player Shapley Value (Shapley, 1953):**
   $$\phi_i = \frac{1}{6}\sum_{\pi \in S_3} \big[v(S_\pi(i) \cup \{i\}) - v(S_\pi(i))\big], \quad \sum_{i \in \{A,B,C\}} \phi_i = v(\{A,B,C\}) - v(\emptyset)$$
   - Here $v(\emptyset) = 0.50$ (AUC) or $\ln 2$ (Log-Loss reduction, sign flipped); $\phi_i$ averages marginal gains across all 6 orders, so correlated proxy `C` gets credit when entering early even though $v(A \cup B \cup C) - v(A \cup B) \approx 0$.
7. **Beta–Binomial Posterior-Mean (m-Estimate) Smoothing:**
   $$\hat{p}_{\text{smooth}} = \frac{\sum y + m \cdot p_0}{n + m}$$
   - Prior $\text{Beta}(m p_0,\, m(1-p_0))$; when $n=0 \Rightarrow \hat{p}=p_0$; as $n \to \infty \Rightarrow \hat{p} \to \bar{y}$.
8. **Variance Inflation Factor (VIF, NB1 EDA):**
   $$\text{VIF}_j = \frac{1}{1 - R_j^2} \quad (\text{VIF} > 10 \Rightarrow \text{strong multicollinearity; } \text{grid\_clean} = 139.9)$$
9. **Race-Level Shift Rule (Zero Teammate Leakage):**
   - Aggregate constructor/circuit stats to `(entity, raceId)` **first**, sort by `(year, round, raceId)`, then `.shift(1)` before `.rolling(W)` / `.expanding()`.
10. **Exact Paired McNemar Test (Supporting Stat for Q&A):**
    - Count discordant pairs $(b, c)$ where Model is right & Rule is wrong ($b$) vs. vice versa ($c$); exact two-sided test uses $\text{Binomial}(b+c, 0.5)$: SVM $(103, 65) \Rightarrow p = 0.0042$; L2 $(109, 72) \Rightarrow p = 0.0073$ (caveat: rows within a GP are clustered).

---

## 7. Explicit Uncertainty & Verification Boundaries

1. **Inaccessible Notes Repository:** `david06redrejo-bot/uab-ia-2026-27` (`d593b223ca54dfdbba47a6c5f7a934463ec8fd1e`) returned `HTTP 403 (Resource not accessible by integration)` because this conversation's GitHub integration is scoped solely to `MachineLearning-Project`. None of the seven note files under `02-machine-learning-fundamentals-mo86464/notes/` could be read; zero content was assumed or invented from them.
2. **Campus Syllabus Title Granularity:** Because L1–L6 notes were absent and L7–L11 notes were inaccessible, classifications rely strictly on the confirmed Campus Virtual lecture titles (`L1`–`L11`). Specifically, the following items are marked **UNCERTAIN** because they commonly appear in lecture slides or practical notebooks even when absent from lecture titles:
   - Classification metrics (`ROC-AUC`, `F1`, `Precision`, `Recall`, `Confusion Matrix`) — plausibly taught in L3 or practical notebooks.
   - `Brier Score` — not named in titles, unlikely to be core L3, treated as out-of-syllabus for safety.
   - `SimpleImputer` and `sklearn.pipeline.Pipeline` — standard scikit-learn practical utilities.
   - `L6 Parameter Estimation` had no visible subtopics in Campus — MLE and MAP (including Beta–Binomial conjugate priors) are standard L6 content, so smoothing is classified **ADJACENT** rather than strictly absent.
   - `L8 Kernel Methods & SVMs` — standard soft-margin hinge loss is definitely in scope, whereas `LinearSVC`'s `squared_hinge` default and Platt scaling (`CalibratedClassifierCV`) are almost certainly outside L8 lecture slides unless briefly shown in a practical notebook.
3. **PDF Text Extraction Fidelity:** Both `reports/final_report.pdf` (6 pages) and `reports/final_presentation.pdf` (14 slides) extracted cleanly via PyMuPDF (`pymupdf`) with zero unreadable regions; embedded figures (Figs. 1–6) were cross-checked directly against `notebooks/01_followup1_obtain_scrub_explore.ipynb` and `notebooks/02_followup2_model_interpret.ipynb` source code and execution outputs.
4. **No Files Modified:** Per instructions, `reports/final_report.pdf`, `reports/final_presentation.pdf`, both notebooks, `src/`, `tests/`, `README.md`, and `.gitignore` were left untouched; only this audit file was created and committed.

---

## 8. Corrections Applied (Post-Audit Execution)

All 10 items from this audit were executed cleanly across `src/`, `tests/`, both notebooks, `reports/final_report.pdf` (6 pages), `reports/final_presentation.pdf` (14 slides), `reports/presentation_guide.md`, `README.md`, and `Team05_F1_Points_Prediction_Deliverables.zip`:

| # | Audit Finding | Implemented Correction & Executed Result |
|---|---|---|
| 1 | **2024 DNF Error** | Fixed wording everywhere: `11.3%` (`54/479`) is **total** 2024 DNF rate; **mechanical** DNF is **`5.0%`** (`24/479`, incident `5.4%`). |
| 2 | **Out-of-Syllabus Calibration & Squared Hinge** | Removed `CalibratedClassifierCV` / Platt scaling / hidden 5-fold non-temporal ensemble and `squared_hinge`. Replaced with textbook Lecture 8 **`SVC(kernel="linear", C=0.001)`** (standard hinge loss, exact LIBSVM SMO, zero convergence warnings) evaluated via `.decision_function()` for AUC and `.predict()` for accuracy/F1. Zero SVM probabilities or SVM Log-Loss claimed anywhere; L2 Logistic (`C=0.005`) is #1 probability calibration (`Log-Loss 0.4533`, `Brier 0.1437`). Headline Hinge SVM Test: **`80.13%`** Acc (`+3.02 pp`), **`0.8722`** AUC, **`0.8009`** F1 (beats `grid <= 10` in all 3 Test seasons: `+3.4 / +4.1 / +1.7 pp`). |
| 3 | **Shapley Removed** | Replaced 3-player Shapley with transparent 7-subset + **Leave-One-Group-Out (LOGO)** marginal ΔTest AUC (`fig08_ablation_7subsets_and_logo.png`). Dropping A costs `0.035–0.040`, B costs `0.014–0.022`, C costs **`≤ 0.0006`** (`A → A+B`: `+0.0226` to `+0.0323`; `A+B → A+B+C`: `+0.0000` to `+0.0006`). Replaced Report Ref. [3] with Cortes & Vapnik (1995). |
| 4 | **Real Adversarial Leakage Mutation Tests** | Refactored production feature engineering into `src/data.py` + `src/features.py` (`build_base_table`, `build_modeling_dataset`, `run_adversarial_leakage_audit`) and added `test_adversarial_future_mutation_invariance` + `test_adversarial_same_race_mutation_invariance` to `tests/test_pipeline.py`. All **7/7 tests PASS** with exact **`max_abs_diff == 0.0`**; NB1 writes `"status": "PASS"` into `feature_metadata.json`. |
| 5 | **Baseline ROC-AUC Fixed** | Replaced binary `{0,1}` baseline AUC (`0.7712`) with continuous **`-grid_clean`** ranking score (**`0.8187`** Val / **`0.8316`** Test). Honest Test ROC-AUC lift is **`+0.0403` to `+0.0412`** (`+0.102`-style claims removed everywhere). |
| 6 | **Negative `drv_roll5_pos_gained` Weight** | Diagnosed and documented **front-runner ceiling confounding** in NB2, Report Sec. 4.3 / Fig. 5, Slide 10, and guide (`L2 w = -0.151`; Dev `r = -0.215` with `top10`, `+0.310` with `grid_clean`; P1–P5 starters average `-0.96` vs. `+1.11` for P16+). |
| 7 | **Smoothing Relabeled** | Renamed `"Empirical Bayes / MAP Smoothing"` → **Beta-Binomial posterior-mean ($m$-estimate) smoothing** with fixed neutral domain priors (explicit extension of Lectures 5–6). |
| 8 | **Per-Race Top-10 Constraint & Sprint Proxy** | Reported executed per-race predicted Top-10 counts (`L2: 7–12`, exact 10 in `27/68`; `L1: 8–13`, `24/68`; `Hinge SVM: 8–12`, `31/68`; independent per-driver scoring with no exact-10 constraint) and explicitly disclosed `grid_penalty_drop` as a pre-Sunday proxy including `12/83` 2022 Sprint shifts (`71` non-2022-Sprint drops: L2 `81.69%` / `+25.35 pp`, SVM `77.46%` / `+21.13 pp`). |
| 9 | **Methodology Drift Removed** | Removed all unimplemented promises (`5-fold expanding-window CV`, `9 ML algorithms`, `3 baselines`, `optional threshold tuning`) across NB1, NB2, Report, and Slides. Fixed Haas 2016 (`kannapolis_haas`) and `1950+` career-start warm-start wording. |
| 10 | **Bayes-Error Softened & SVM `C` Grid Expanded** | Reframed `"Bayes error ceiling"` → empirical post-hoc DNF residual diagnostic + added Test race base-rate comparison (`87.1%` / `128/147` FNs in `≥2`-DNF races vs. **`79.4%` / `54/68`** Test base rate, `+7.7 pp`). Expanded `C_GRID` to 16 log-spaced values (`1e-5` to `10`): **Hinge SVM peaks cleanly in the interior at `C = 0.001`** (`Val AUC = 0.8399`, no boundary artefact). |
