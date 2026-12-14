# Final Presentation Division & Defense Guide (Slides 1–14)

**Project:** Predicting Formula 1 Points Finishes (2010–2024) — Project Team 05  
**Deck:** [final_presentation.pdf](final_presentation.pdf) (14 slides: 13 main + Slide 14 Q&A Backup)  
**Supporting Report:** [final_report.pdf](final_report.pdf) (Cover + 5 content pages)

---

## Balanced Role Division (Max 2 Consecutive Slides per Person)

To keep the defense dynamic and avoid anyone speaking for 5 slides straight, the deck is split into **coherent 2-slide micro-blocks** (plus the 1-slide closing):

| Member | Slides | Micro-Blocks Owned | Main Slides | Est. Time |
|---|---|---|---|---|
| **Person 1** | **1–2, 7–8, 13** | Intro & Hypotheses (1–2) → Benchmark & LOGO Ablation (7–8) → Final Synthesis (13) | 5 *(incl. quick Title & Closing)* | ~4.5 min |
| **Person 2** | **3–4, 9–10** *(+ 14 Q&A)* | Protocol, Fig 1A & Scrubbing (3–4) → L1 Pruning & Weights (9–10) → Edge Cases Backup (14) | 4 *(+ Q&A Backup)* | ~4.5 min |
| **Person 3** | **5–6, 11–12** | EDA & 26 Features (5–6) → Real GP Cases & DNF Residual Audit (11–12) | 4 | ~4.5 min |

### Slide 6 & Feature Q&A Expert Ownership
Because **Slide 6** displays the three disjoint feature groups side-by-side in three columns, each team member owns deep expertise on one group (both for the **3-voice micro-handoff on Slide 6** and for **Q&A defense**):
- **Marc — Group A Expert (`Qualifying & Grid`, 8 features):** `grid_clean`, `grid_pct`, `is_pit_lane_start`, `qualy_pos`, `grid_penalty_drop` *(explicitly a pre-Sunday grid-drop proxy that also includes 2021–22 Sprint-weekend shifts)*, `reached_q3`, `qualy_gap_to_pole_pct`, `qualy_delta_teammate_pct` (plus pit-lane `grid==0` scrubbing, `[0, 12%]` / `[-5, +5%]` clipping, and single-car `0.0` delta).
- **David — Group B Expert (`Rolling Momentum`, 11 features):** 6 constructor + 5 driver race-shifted rolling features (`const_roll5_*`, `const_roll10_*`, `const_momentum_delta`, `const_season_pts_per_race`, `drv_roll5_*`, `drv_roll10_dnf_rate`, `drv_career_starts_log`), race-level `.shift(1)` teammate isolation, `25-18-...-1` modern points scale, `13` canonical team lineages, and why `drv_roll5_pos_gained` has a negative weight (front-runner ceiling confounding).
- **Elias — Group C Expert (`Circuit History`, 7 features):** `circuit_alt_log`, 3 prior track dynamics (`circuit_hist_grid_corr`, `circuit_hist_attrition_rate`, `circuit_hist_top10_retention`), 3 smoothed track affinities (`drv_circuit_hist_top10_rate`, `drv_circuit_prior_starts`, `const_circuit_hist_top10_rate`), **Beta-Binomial posterior-mean ($m$-estimate)** smoothing (`m in {2, 3, 4}`, fixed neutral priors, extension of Lectures 5–6), new circuits (Miami '22, Vegas '23), and why Group C is a lagged team-quality proxy pruned `0/7` by L1 Lasso.

> **Note on Slide 6 Delivery:** Person 3 introduces Slide 6 (or hands the 3 columns directly to **Marc → David → Elias** for ~20–25s each), then **Person 1** takes over seamlessly at Slide 7—preserving the **max 2 consecutive slides** rule in all cases.

---

## What ALL Members MUST Know (Shared Core Knowledge)

Regardless of your assigned slides, **every member** must be able to answer these core points during Q&A:

1. **The Core Problem & Why Naive F1 Models Cheat:**
   - We predict a binary pre-race target: **Will a driver finish in the Top 10 (score points)?** across the unified modern scoring era (**2010–2024**, `305` Grands Prix, `6,436` driver-race entries, `47.39%` positive rate, `0` discrepancies vs. `points > 0`).
   - Typical public F1 notebooks fail in 3 ways: (i) mixing pre-2010 scoring rules (Top 5/6/8), (ii) leaking in-race telemetry (`lap_times`, `pit_stops`, target-race `status`, post-race standings), and (iii) using random train/test splits that leak future car upgrades backward in time.
2. **Strict Chronological Split (Zero Test Peeking):**
   - **Train (`2010–2016`, `n = 3,057`)** → fit pipelines & candidate `C` values.
   - **Validation (`2017–2021`, `n = 2,020`)** → select best `C` by ROC-AUC across 16 log-spaced values (`1e-5` to `10`).
   - **Development Refit (`2010–2021`, `n = 5,077`)** → refit locked hyperparameters once.
   - **Held-Out Test (`2022–2024`, `n = 1,359`)** → Ground-Effect regulation era, evaluated once.
   - *Key Q&A clarification:* When predicting **Round 10 of 2024**, rolling features read **Rounds 5–9 of 2024** (and circuit features read past years at that circuit). This is **not** leakage because the model's weights/scaler/imputer are **frozen from 2010–2021**—it is simply reading past scoreboard data available on Sunday morning before lights out.
3. **Why Only Two Syllabus Linear Families (L2/L1 Logistic Regression & Hinge Linear SVM):**
   - EDA (`Report Fig. 1A`) showed a **smooth diagonal gradient** in `(Grid, Constructor Form)` space—meaning a **tilted linear hyperplane** directly fixes why the vertical `grid <= 10` baseline fails.
   - Regularization controls collinearity across Group A/B (`L2` Ridge stabilizes weights with calibrated probabilities; `L1` Lasso automatically tests whether Group C can be pruned to zero — Lectures 3–4).
   - Comparing Logistic Regression (log-loss, calibrated probabilities) against **standard soft-margin Hinge Linear SVM** (`SVC(kernel="linear")`, Lecture 8, evaluated strictly via signed margin `decision_function` — **no Platt scaling, no SVM probabilities or Log-Loss**) confirms both syllabus linear families converge cleanly without overfitting across the 2022 regulation reset.
4. **The Headline Numbers (Memorize These):**
   - **Baseline (`grid <= 10` scrubbed):** `77.12%` Test Acc (`0.7708` F1); continuous `-grid_clean` score achieves **`0.8316`** Test ROC-AUC (`0.8187` Val AUC).
   - **Linear SVM (`SVC(kernel="linear")`, standard hinge, `C = 0.001`):** **`80.13%`** Test Acc (**`+3.02 pp`**), `0.8722` Test AUC (`+0.0406` vs. `-grid_clean`), `0.8009` F1 — margin-based (`w·x + b >= 0`), **no probabilities / no Log-Loss**. Beats `grid <= 10` in **all 3 Test seasons** (`2022: +3.4 pp`, `2023: +4.1 pp`, `2024: +1.7 pp`).
   - **L1 Logistic (`C = 0.01`):** Best Val AUC (`0.8446`) and **Test AUC (`0.8728`, `+0.0412` vs. `-grid_clean`)**, `79.84%` Test Acc (`+2.72 pp`); retains **9/26** features on Train tuning and **10/26** on Dev refit (**0/7 Group C**).
   - **L2 Logistic (`C = 0.005`):** `79.84%` Test Acc (`+2.72 pp`), `0.8719` Test AUC (`+0.0403`), **best probability calibration** (**Log-Loss `0.4533`**, **Brier `0.1437`**).
   - **Ablation & LOGO (`A + B >> C`):** `A → A+B` adds **`+0.0226` to `+0.0323`** AUC; `A+B → A+B+C` adds **`+0.0000` to `+0.0006`** AUC. **Leave-One-Group-Out (LOGO)** ΔTest AUC: dropping A costs `0.035–0.040`, dropping B costs `0.014–0.022`, dropping C costs **`≤ 0.0006`**.
   - **Hard Slices, Limitations & DNF Audit:** **`+24.1 pp`** on Grid Drop Proxy (`55.4% → 79.5%` L2; `81.7%` on `71` non-2022-Sprint drops; `75.9%` SVM), **`+7.4 pp`** in P8–P13 Midfield (`61.2% → 68.6%` Hinge SVM; `67.2%` L2), **`59.1%` (`75/127`)** of L2 False Positives are unpredictable race-day DNFs/DNS (`3.8%` classified pace misses), **2024 total DNF is `11.3%` (`54/479`) and mechanical DNF is `5.0%` (`24/479`)**, and independent per-driver scoring outputs **`7–12` (L2) / `8–12` (SVM)** Top-10s/race (no exact-10 constraint; exact 10 in `27–31/68` races).
5. **Cold-Start Edge Cases (Rookies, New Teams, New Circuits):**
   - No driver IDs enter the model—only 26 numerical features.
   - Sparse rates use **Beta-Binomial posterior-mean ($m$-estimate) smoothing** $(\sum y + m \cdot p_0)/(n + m)$ with fixed neutral domain priors (e.g., `p₀ = 0.50`, `m in {2, 3, 4}`; extension of Lectures 5–6).
   - Remaining `NaN`s (e.g., rookie `drv_roll5_avg_pos` or missing Q1 lap gap) are median-imputed strictly inside each training split's `SimpleImputer`.

---

## Slide-by-Slide Division & Speaking Guide

### Slide 1 — Title & Executive Snapshot
![Slide 1](slides/slide_01.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Introduce the team, the core research question (predicting F1 Top-10 points finishes strictly pre-race across 2010–2024), and preview the 4 headline KPIs at the bottom (`6,436` entries, `26` zero-leakage features, `+3.02 pp` test lift over `grid <= 10` at `80.13%` Hinge SVM / `0.873` L1 AUC, and `+24.1 pp` on grid-drop recoveries). Keep it brisk (~20–30 seconds).
- **Example Script:**
  > *"Good morning everyone. We are Team 05, and our project predicts Formula 1 Top-10 points finishes strictly before Sunday lights out across 15 seasons, from 2010 to 2024. Using 26 zero-leakage pre-race features and two interpretable syllabus linear models—Logistic Regression and standard Hinge Linear SVM—we beat the strong `grid <= 10` baseline by +3.02 percentage points overall and by +24.1 percentage points whenever fast cars drop down the starting grid."*
- **Report Basis:** **Cover Page (Page 1)** — Title, Authors, and Abstract.

---

### Slide 2 — Problem Framing & Three Research Hypotheses
![Slide 2](slides/slide_02.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Frame why a simple rule (`grid <= 10`) already gets `77.1%` accuracy, expose the 3 fatal flaws in typical Kaggle/public F1 notebooks (moving scoring regimes, in-race/teammate leakage, random splits), and state the 3 falsifiable hypotheses (**H1**: `A + B >> C`; **H2**: regularized Logistic Regression for calibrated probabilities & standard Hinge Linear SVM for margin control fit the diagonal geometry cleanly; **H3**: multi-group linear models beat `grid <= 10`, especially on grid drops and midfield).
- **Example Script:**
  > *"Why is this problem harder than it looks? Simply predicting that anyone starting in the top 10 finishes in the top 10 already scores 77.1%. Most public F1 notebooks claim higher numbers only because they commit three fatal errors: mixing pre-2010 scoring rules, leaking in-race telemetry like pit stops or lap times, or shuffling seasons randomly. To test this honestly, we framed three falsifiable hypotheses: H1 tests whether Qualifying and Rolling Form dominate Circuit History; H2 tests whether our two syllabus linear families—L2/L1 Logistic Regression and standard Hinge Linear SVM—capture the diagonal boundary cleanly; and H3 tests whether we consistently beat `grid <= 10`, especially on grid drops and the P8–P13 midfield. Person 2 will now explain how our protocol and data scrubbing enforce zero leakage."*
- **Report Basis:** **Section 1 (*Introduction & Objectives*, Body p. 1 / PDF p. 2)** — Flaws (i)–(iii) and Hypotheses H1–H3.

---

### Slide 3 — Core Engineering & Model-Choice Justifications
![Slide 3](slides/slide_03.png)

- **Assigned Member:** **Person 2**
- **What to Explain:** Walk down the 3 left cards then point directly to **Fig 1A** embedded on the right: (1) restricting targets to `2010–2024` (`47.39%` Top-10, `0` discrepancies vs. `points > 0`) while using `1995–2009` (`1950+` for career starts) strictly for warm-starting counts (`6,436` entries, `305` GPs, `13` lineages); (2) strict chronological Train (`2010–16`, `n = 3,057`) / Val (`2017–21`, `n = 2,020`) / Dev Refit (`n = 5,077`) → Test (`2022–24`, `n = 1,359`) across the 2022 Ground-Effect reset; (3) in-split `SimpleImputer(median)` + `StandardScaler` hygiene and benchmarking against scrubbed `grid <= 10` (`77.12%` Acc; continuous `-grid_clean` `0.8316` AUC) with `7/7` automated unit tests; and (4) choosing **L2/L1 Logistic Regression** (L3–L4, calibrated probabilities) and **Hinge Linear SVM** (L8, `decision_function`, no Platt scaling), pointing straight at **Fig 1A** (`88%` top-right → `2%` bottom-left; `Q5` at `P16+` = `66%` vs `Q1` at `P6–10` = `43%`) as visual proof that a tilted linear hyperplane beats vertical `grid <= 10`.
- **Example Script:**
  > *"Every design choice in our pipeline has a domain and syllabus justification. On the left, first, we restrict targets to 2010–2024 so the Top-10 rule is 100% uniform, using earlier seasons strictly to warm-start prior counts. Second, we split strictly chronologically—training on 2010–2016, tuning C on 2017–2021, and holding out 2022–2024 completely across the Ground-Effect reset. Third, all imputation and scaling fit strictly inside each split, benchmarked honestly against scrubbed `grid <= 10` at 77.12% accuracy and continuous `-grid_clean` at 0.8316 ROC-AUC. On the right, we stick to taught linear models—L2/L1 Logistic Regression for probabilities and standard Hinge Linear SVM via `decision_function` without out-of-syllabus Platt calibration—because Figure 1A directly reveals a smooth diagonal gradient from 88% in the top-right to 2% in the bottom-left."*
- **Report Basis:** **Section 2.1 (*Period Restriction*, Body p. 1 / PDF p. 2)**, **Figure 1A (Body p. 2 / PDF p. 3)**, and **Section 3.3 (*Temporal Split & Justification of Chosen Models*, Body p. 2–3 / PDF p. 3–4)**.

---

### Slide 4 — Domain Scrubbing & Adversarial Leakage Verification
![Slide 4](slides/slide_04.png)

- **Assigned Member:** **Person 2**
- **What to Explain:** Highlight the three hidden data traps discovered in Follow-up #1: (1) `85` pit-lane/DNS starts coded as `grid == 0` (remapping to `n_entries + 1` lifts the baseline by `+0.89 pp` to `76.91%`); (2) constructor rebrands—especially Kick Sauber reverting to ID `15` in 2024 after 5 years as Alfa Romeo ID `51`—fixed via `23 → 13` canonical lineages; and (3) same-race teammate leakage prevented by aggregating to `(entity, raceId)` before `.shift(1)`. Emphasize the **real adversarial mutation tests** now implemented in `tests/test_pipeline.py` (**`7/7 PASS`**): mutating future races (`2022–2024`) and mutating target-race post-qualifying results both leave pre-race features **bit-for-bit identical (`max_abs_diff = 0.0000`)**. Hand off to Person 3.
- **Example Script:**
  > *"Before modeling, domain auditing uncovered three subtle traps in the raw Ergast tables. First, 85 pit-lane starts are coded as grid zero, so a naive `grid <= 10` rule treats them as pole position; remapping them behind the field immediately lifts baseline accuracy by 0.89 percentage points. Second, team rebrands break rolling form—most dramatically, Kick Sauber reverted to its 2018 ID in 2024 after five years as Alfa Romeo, which would have fed 2018 stats into 2024 Round 1; mapping 23 IDs into 13 canonical lineages fixes this. Third, because two cars share a team in the same race, a naive row shift leaks Car 1's finish into Car 2, so we aggregate to `(entity, raceId)` before shifting. Finally, we didn't just assume zero leakage—we verified it with 7 automated tests in `test_pipeline.py`, including real adversarial future-mutation and same-race-mutation tests that both confirm an exact `0.0000` maximum difference. Now Person 3 will show our EDA findings and introduce the 26 features."*
- **Report Basis:** **Section 2.1 (*Domain Scrubbing*, Body p. 1 / PDF p. 2)** and **Section 3.1 (*Leakage-Free Feature Engineering & Schema Guards*, Body p. 1–2 / PDF p. 2–3)**.

---

### Slide 5 — Exploratory Data Analysis (Dev 2010–2021 Only)
![Slide 5](slides/slide_05.png)

- **Assigned Member:** **Person 3**
- **What to Explain:** Zoom into **Panel A** (Report Fig. 1A, Dev `n = 5,077`) in full detail and connect it to **Panel B** (pre-race lineage traces `2010–2024`): contrast Q5 top teams from P16+ (`66%` Top-10!) vs. Q1 backmarkers from P6–P10 (`43%`—below a coin flip!), note that `grid <= 10` collapses to `59.6%` inside the P8–P13 midfield (27.9% of the grid vs. `83.5%` outside), and point to **Panel B** showing continuous rolling form preserved across team rebrands (`Force India → Racing Point → Aston Martin`, `Sauber ↔ Alfa Romeo ↔ Kick Sauber`, `Toro Rosso → AlphaTauri → RB`).
- **Example Script:**
  > *"All EDA was strictly confined to 2010–2021 so we never peeked at the test set. Zooming into Panel A, we quantify why `grid <= 10` breaks down: inside the P8–P13 midfield—27.9% of the grid—baseline accuracy collapses to 59.6% vs. 83.5% outside it, because a Q5 top team starting P16+ recovers 66% of the time while a Q1 backmarker starting P6–P10 drops to 43%. Panel B confirms our canonical lineages keep rolling constructor pace continuous across every team rebrand—and now we break down the 26 features by each group expert: Marc on Group A, David on Group B, and Elias on Group C."*
- **Report Basis:** **Section 2.2 (*Exploratory Data Analysis*, Body p. 1 / PDF p. 2)** and **Figure 1A–B (Body p. 2 / PDF p. 3)**.

---

### Slide 6 — Feature Engineering Architecture (26 Features in 3 Groups)
![Slide 6](slides/slide_06.png)

- **Assigned Member:** **Person 3 (Lead) — Group Expert Split: Marc (Group A) · David (Group B) · Elias (Group C)**
- **What to Explain (3-Expert Micro-Handoff or Person 3 Solo + Expert Q&A):**
  - **Group A — Marc (`8` Qualifying & Grid features, Mean AUC `0.7088`, Max `0.8419`):** `grid_clean`, field-normalized `grid_pct`, `is_pit_lane_start`, `qualy_pos` (raw Saturday rank that sees through penalties), non-negative `grid_penalty_drop = max(0, grid_clean - qualy_pos)` *(explicitly a pre-Sunday grid-drop proxy that also includes 2021–22 Sprint-weekend shifts)*, `reached_q3`, `qualy_gap_to_pole_pct` (clipped `[0, 12%]`), and `qualy_delta_teammate_pct` (clipped `[-5, +5%]`, `0.0` for single-car entries).
  - **Group B — David (`11` Rolling Momentum features, Mean AUC `0.7277`, Max `0.8346`):** 6 constructor + 5 driver race-shifted features (`3/5/10`-race windows, `const_momentum_delta`, `const_roll10_mech_dnf_rate`, `const_season_pts_per_race` inheriting `const_roll5` at Round 1, driver racecraft `drv_roll5_pos_gained`, and `drv_career_starts_log` warm-started from `1950+`); computed on the unified `25-18-...-1` points scale with `(constructor_lineage, raceId)` aggregation before `.shift(1)` so teammates never leak into each other.
  - **Group C — Elias (`7` Circuit History features, Mean AUC `0.5765`, Max `0.7044` + Beta-Binomial $m$-Estimate Bar):** `circuit_alt_log`, 3 prior track dynamics (`circuit_hist_grid_corr`, `circuit_hist_attrition_rate`, `circuit_hist_top10_retention`), and 3 smoothed affinities (`drv_circuit_hist_top10_rate`, `drv_circuit_prior_starts`, `const_circuit_hist_top10_rate`); explain **Beta-Binomial posterior-mean ($m$-estimate) smoothing** $(\sum y + m \cdot p_0)/(n+m)$ (`p₀ = 0.50`, `m in {2, 3, 4}`, fixed neutral domain priors — direct extension of Lectures 5–6 with zero target peeking)—and preview `A & B >> C`, handing off to **Person 1** for Slide 7.
- **Example Script (3-Voice Micro-Handoff, ~25s each):**
  > **Marc (Group A):** *"For Group A—Qualifying and Grid—I engineered 8 strictly pre-Sunday features. Beyond scrubbed `grid_clean` and normalized `grid_pct`, the key is separating qualifying speed from starting grid using `qualy_pos`, `qualy_gap_to_pole_pct`, and `grid_penalty_drop`—which we explicitly note is a pre-Sunday grid-drop proxy that also captures 2021–22 Sprint grid shifts. Group A holds the highest single-feature AUC at 0.8419."*  
  > **David (Group B):** *"For Group B—Rolling Momentum—we track 6 constructor and 5 driver features over 3-, 5-, and 10-race windows on a unified 25-to-1 points scale across our 13 canonical lineages. Crucially, constructor stats aggregate to the `(lineage, raceId)` level before shifting by 1 race so Car 1 never leaks into Car 2. Group B leads in mean univariate AUC at 0.7277."*  
  > **Elias (Group C + m-Estimate Bar):** *"Finally, Group C adds 7 historical circuit features—altitude, track overtaking correlation, attrition, retention, and driver/team affinity. For sparse debuts like rookies or new tracks, we apply Beta-Binomial posterior-mean m-estimate smoothing `(Σy + m·p₀)/(n + m)` with fixed neutral priors—an extension of Lectures 5 and 6 with zero target peeking—and univariately Group C already lags far behind at 0.5765 AUC. Person 1 will now present the held-out benchmark and ablation results."*
  *(If Person 3 delivers Slide 6 solo during a strict single-speaker-per-slide run, Person 3 summarizes all three bullets using the combined script above, and Marc, David, and Elias answer any Group A/B/C technical questions in Q&A.)*
- **Report Basis:** **Table 1 (Body p. 2 / PDF p. 3)**, **Section 3.1 (Body p. 1–2 / PDF p. 2–3)**, and **Section 3.2 (*Cold-Start Edge Cases*, Body p. 2 / PDF p. 3)**.

---

### Slide 7 — Held-Out Test Benchmark (`2022–2024`, `n = 1,359`)
![Slide 7](slides/slide_07.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Present the main held-out test results across Accuracy (A), ROC-AUC (B), and Logistic Log-Loss (C). Emphasize that **all three syllabus linear models beat `grid <= 10` (`77.12%` Acc; continuous `-grid_clean` `0.8316` AUC)**: **Hinge Linear SVM (`C = 0.001`)** achieves the highest accuracy (**`80.13%`**, **`+3.02 pp`**, `0.8722` AUC, `0.8009` F1) using its exact Lecture 8 decision margin (we deliberately do not claim SVM probabilities or Log-Loss); **L1 Logistic (`C = 0.01`)** leads Validation (`0.8446`) and **Test ROC-AUC (`0.8728`, `+0.0412` vs. `-grid_clean`)** at `79.84%` accuracy; **L2 Logistic (`C = 0.005`)** matches `79.84%` (`0.8719` AUC) with the **best probability calibration (Log-Loss `0.4533`, Brier `0.1437`)**. Point out how closely log-loss and hinge-loss families converge—confirming **H2** and **H3**.
- **Example Script:**
  > *"Evaluating once on the held-out 2022–2024 Ground-Effect seasons, every syllabus linear model beats the scrubbed `grid <= 10` baseline across Accuracy, ROC-AUC, and F1. Note we compare ROC-AUC fairly against the continuous `-grid_clean` ranking score at 0.8316—not a binary step function. Standard Hinge Linear SVM at C = 0.001 leads accuracy at 80.13%—a +3.02 percentage point lift—with 0.8722 AUC and 0.8009 F1 directly from its decision margin, without claiming out-of-syllabus SVM probabilities. Meanwhile, L1 Logistic wins both Validation and Test ROC-AUC at 0.8728 (+0.041 over `-grid_clean`) at 79.84% accuracy, and L2 Logistic delivers the best probability calibration at 0.4533 Log-Loss and 0.1437 Brier score. The tight agreement between log-loss and hinge-loss boundaries confirms H2 and H3."*
- **Report Basis:** **Table 2 (Body p. 2 / PDF p. 3)**, **Figure 2 & Section 4.1 (Body p. 3 / PDF p. 4)**.

---

### Slide 8 — Centerpiece: 7-Subset Factor Group Ablation & LOGO Analysis
![Slide 8](slides/slide_08.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Walk through **Panel A** (21 tuned pipelines across all 7 non-empty subsets of `A, B, C`): adding **Form (B)** to **Qualifying (A)** gives a universal **`+0.023` to `+0.032`** Test AUC jump (`L2: 0.8491 → 0.8717`, `L1: 0.8491 → 0.8728`, `Hinge SVM: 0.8394 → 0.8717`), whereas adding **Circuit History (C)** on top of `A+B` adds only **`+0.0000` to `+0.0006`** AUC. Explain the subtle insight: why does standalone `C` still get `0.764–0.778` AUC? Only as a **lagged proxy for persistent team quality** (strong teams have good past circuit rates)—once current rolling form `B` is observed, `C` is subsumed. **Panel B** shows transparent **Leave-One-Group-Out (LOGO)** marginal ΔTest AUC: dropping A loses `0.035–0.040`, dropping B loses `0.014–0.022`, and dropping C loses **`≤ 0.0006`**. Hand off cleanly to Person 2.
- **Example Script:**
  > *"This slide is our centerpiece test of Hypothesis H1. We retuned all 7 non-empty subsets of Groups A, B, and C across all three linear models—21 tuned pipelines in total. In Panel A, adding Rolling Form B onto Qualifying A delivers a universal +0.023 to +0.032 jump in Test ROC-AUC across every model. By contrast, adding Circuit History C onto A+B moves AUC by at most +0.0006—essentially zero. Why does standalone C still reach 0.76–0.78 AUC? Only because historical team circuit rates act as a lagged proxy for persistent team quality; once current rolling form is known, circuit history adds nothing new. Panel B confirms this directly via Leave-One-Group-Out ablation: dropping A costs 0.035 to 0.040 AUC, dropping B costs 0.014 to 0.022, and dropping C costs at most 0.0006. Person 2 will now show how L1 regularization independently confirms this and what weights the models learned."*
- **Report Basis:** **Section 4.2 (Body p. 3 / PDF p. 4)** and **Figure 3A–B (Body p. 4 / PDF p. 5)**.

---

### Slide 9 — Regularization Tuning & L1 Automatic Feature Pruning
![Slide 9](slides/slide_09.png)

- **Assigned Member:** **Person 2**
- **What to Explain:** Explain **Panel A** (Train vs. Validation bias–variance curve across our expanded 16-point grid `C` from `1e-5` to `10`): **every model peaks cleanly in the interior** with strong shrinkage (`L1: 0.01`, `L2: 0.005`, `Hinge SVM: 0.001` at `Val AUC 0.8399`—zero boundary artefact!), while L1 underfits to constant predictions at `C <= 0.001`. Explain **Panel B** (L1 sparsity path): at Validation-optimal `C = 0.01`, L1 independently zeroes **7 out of 7 Group C features** twice—retaining **9/26 (`3A+6B+0C`)** on Train tuning and **10/26 (`4A+6B+0C`)** on the Development refit—and reaches `79.84%` accuracy / `0.8728` AUC at the default `p >= 0.50` cutoff (`margin >= 0` for Hinge SVM at `80.13%`), with zero post-hoc threshold tuning.
- **Example Script:**
  > *"Slide 9 gives an independent proof of H1 through L1 regularization. In Panel A, we swept inverse regularization C across an expanded 16-point grid from 1e-5 to 10 on Validation. Every model peaks cleanly in the interior—no boundary artefacts—at C = 0.01 for L1, 0.005 for L2, and 0.001 for Hinge Linear SVM. In Panel B, tracking active non-zero features in L1 Lasso shows that at optimal C = 0.01, Lasso automatically zeroes all seven Circuit History features—keeping 9 of 26 on Train tuning and 10 of 26 on the Development refit, listed in the pills at bottom-left—achieving 79.84% accuracy and 0.8728 AUC using default cutoffs with zero threshold tuning."*
- **Report Basis:** **Section 4.3 item 1 (Body p. 3 / PDF p. 4)** and **Figure 4A–B (Body p. 4 / PDF p. 5)**.

---

### Slide 10 — Simple Model Interpretability (Standardized Weights)
![Slide 10](slides/slide_10.png)

- **Assigned Member:** **Person 2**
- **What to Explain:** Show **Panel A** (Top-12 standardized coefficients): both Logistic Regression and Hinge Linear SVM agree on the exact same top drivers—`const_roll10_avg_pos`, `qualy_pos`, `grid_clean`, `const_roll5_top10_rate`, and `grid_pct` (negative weights on position numbers mean lower/better position → higher Top-10 probability). **Proactively highlight the middle-right callout card (`drv_roll5_pos_gained` Sign Diagnosis):** its negative weight (`-0.151` in L2) does **not** mean overtaking hurts points—it reflects **front-runner ceiling confounding**, because P1–P5 starters have almost nowhere to move up (Dev mean `-0.96` vs. `+1.11` for P16+; Dev `r = -0.215` with `top10`, `+0.310` with `grid_clean`). Show **Panel B**: Group A + Group B account for **94–97%** of total $|w|$ in L2/Hinge SVM (`A: 42–53%`, `B: 41–55%`, `C: 3–6%`) and **100% (`50% A / 50% B / 0% C`)** in L1 Lasso. Hand off cleanly to Person 3.
- **Example Script:**
  > *"Because we chose regularized linear models, we can inspect the exact standardized weights directly. In Panel A, all three models rank the exact same top predictors: 10-race constructor average finish, Saturday qualifying rank, scrubbed grid position, 5-race constructor Top-10 rate, and grid percentile. Notice one subtle sign that we explicitly diagnosed: `drv_roll5_pos_gained` has a negative weight of -0.151. That does not mean gaining places is bad—it reflects front-runner ceiling confounding: P1 to P5 starters cannot climb many spots and average -0.96 places gained, whereas P16+ backmarkers average +1.11, giving a negative correlation with Top-10 (-0.215). In Panel B, Groups A and B capture 94 to 97% of L2 and SVM weight, and 100% of L1 Lasso weight, leaving Circuit History at just 0 to 6%. Now Person 3 will show real Grand Prix proof and our post-hoc error audit."*
- **Report Basis:** **Section 4.3 item 2 (Body p. 3 / PDF p. 4)** and **Figure 5A–B (Body p. 4 / PDF p. 5)**.

---

### Slide 11 — Hard-Slice Triumphs & Real Grand Prix Case Studies
![Slide 11](slides/slide_11.png)

- **Assigned Member:** **Person 3**
- **What to Explain:** Show **where** the `+3.02 pp` overall lift comes from: **`+24.1 pp`** on Grid Drop Proxy (`55.4% → 79.5%` L2, `75.9%` SVM, `n = 83`—explicitly noting `12/83` are 2022 Sprint grid shifts, and on the `71` pure non-2022-Sprint drops L2 reaches **`81.7%`** / `+25.4 pp`), **`+7.4 pp`** in the P8–P13 Midfield (`61.2% → 68.6%` Hinge SVM; `67.2%` L2, `n = 405`), and **Hinge SVM beats `grid <= 10` in all 3 Test seasons (`+3.4 / +4.1 / +1.7 pp`)**. Highlight 2–3 concrete case studies from the table, distinguishing **L2 probability vs. Hinge SVM signed margin `w·x + b`**: upgrading penalized front-runners (**Verstappen Spa 2024 P11/Q1 → P4**, `85.9%` L2 / `+1.20` margin; **Verstappen Singapore 2023 P11/Q11 → P5**, `80.7%` / `+0.57`) and downgrading promoted backmarkers (**Latifi Monza 2022 P10/Q16 → P15**, `18.6%` / `-1.00`; **Sargeant Zandvoort 2023 P10 → DNF**, `17.9%` / `-0.53`).
- **Example Script:**
  > *"Where does our +3.02 percentage point lift actually happen on Sunday? In the hardest slices where `grid <= 10` breaks down. On our Grid Drop Proxy of 3 or more places—83 test starts, which we disclose includes 12 pre-Sunday 2022 Sprint grid shifts—L2 jumps +24.1 points from 55.4% to 79.5%, and reaches 81.7% on the 71 pure non-Sprint penalty drops. In the P8–P13 midfield, Hinge SVM gains +7.4 points to 68.6%, and Hinge SVM beats the grid rule in every single Test season: +3.4 in 2022, +4.1 in 2023, and +1.7 in 2024. The table shows real Grands Prix where L2 probabilities and Hinge SVM signed margins overturned the naive rule before lights out—backing Verstappen's Spa and Singapore comebacks above 80% and +0.57 margin, while downgrading Latifi at Monza and Sargeant at Zandvoort below 19% and strongly negative margins."*
- **Report Basis:** **Section 5.1 (*Hard-Slice Gains & Sprint Proxy Disclosure*, Body p. 3 / PDF p. 4)**, **Table 3 (Body p. 5 / PDF p. 6)**, and **Notebook 02 Cells 13–14**.

---

### Slide 12 — Critical Error Appraisal & Empirical DNF Residual Audit
![Slide 12](slides/slide_12.png)

- **Assigned Member:** **Person 3**
- **What to Explain:** Audit all `127` False Positives of L2 Logistic (**Panel A & B**): **`59.1%` (`75/127`)** are completely unpredictable race-day retirements/DNS (`39` mechanical DNFs, `32` crashes/incidents, `4` DNS/DSQ)—like pole-sitters Verstappen (Australia '24 brakes, `94.0% / +1.79`), Leclerc (Baku '22 power unit, `91.4% / +1.57`), and Sainz (COTA '22 Turn-1 crash, `91.3% / +1.56`). Only **`52/1,359` (`3.8%`)** were true classified P11+ pace misses! Note the **honest base-rate check** on False Negatives: `87.1%` (`128/147`) of L2 FNs occur in races with `≥ 2` retirements vs. a **`79.4%` (`54/68`)** Test race base rate (`+7.7 pp` over-representation—an **empirical residual diagnostic, not a formal Bayes-error proof**). Also call out two honest points from the right KPI cards: (1) **independent per-driver scoring** predicts `7–12` (L2) / `8–12` (SVM) Top-10s per race with no exact-10 race constraint (exact 10 in `27–31/68` races); and (2) **2024** had a 15-year-low **`11.3%` total DNF rate** (`54/479`; **`5.0%` mechanical DNF**, `24/479`), where Hinge SVM still reaches **`85.4%` (`+1.7 pp`, `0.917` AUC)** while L2 scores `82.9%` (`0.914` AUC). Hand off to Person 1 for the final synthesis.
- **Example Script:**
  > *"To audit our remaining errors honestly, Panel B breaks down all 127 False Positives of L2 Logistic: 59.1%—75 out of 127—were unpredictable race-day retirements or DNS: 39 mechanical failures, 32 crashes, and 4 DNS or DSQ, leaving only 52 classified pace misses across 1,359 starts—just 3.8%. Likewise, 87.1% of False Negatives occurred in races with two or more retirements, compared to a 79.4% Test race base rate—a +7.7 percentage point over-representation that serves as an empirical residual diagnostic rather than a formal Bayes-error proof. We also highlight two transparent limitations: first, because each driver is scored independently, our models predict 7 to 12 Top-10s per race rather than enforcing exactly 10; second, 2024 had a 15-year-low 11.3% total DNF rate—5.0% mechanical—yet Hinge SVM still beats `grid <= 10` at 85.4% vs. 83.7% with a 0.917 AUC. Person 1 will now wrap up with our final takeaways."*
- **Report Basis:** **Section 5.1 (*Empirical Post-Hoc DNF Residual Diagnostic* & *Honest 2024 Regime Appraisal*, Body p. 3–4 / PDF p. 4–5)**, **Figure 6A–C**, and **Table 3 (Body p. 5 / PDF p. 6)**.

---

### Slide 13 — Final Synthesis & Scientific Takeaway
![Slide 13](slides/slide_13.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Deliver a crisp closing recap confirming all three hypotheses (**H1**: `A + B` capture `~0.872` AUC, `C` adds `≤ 0.0006` via LOGO and is zeroed `7/7` by L1; **H2**: syllabus L2/L1 Logistic & Hinge Linear SVM agree closely at `79.8–80.1%` Acc / `~0.872` AUC, with L2 leading calibration at `0.4533` Log-Loss; **H3**: `+3.02 / +2.72 pp` overall, `+0.041` AUC vs. `-grid_clean`, `+7.4 pp` Midfield, `+24.1 pp` Grid Drops), stating the **honest limitations** (empirical `~80–85%` residual plateau from race-day DNFs & independent per-driver scoring yielding `7–12` Top-10s/race), and naming the two concrete leak-free future signals (**FastF1 Friday FP2 long-run pace** and **pre-race weather + FIA tyre nominations**). Invite questions.
- **Example Script:**
  > *"To wrap up: all three hypotheses are confirmed using strictly taught syllabus methods. H1—Qualifying and Rolling Form capture virtually all achievable pre-race AUC around 0.872, while Circuit History adds at most 0.0006 under Leave-One-Group-Out ablation and is zeroed 7 out of 7 by L1 Lasso. H2—Regularized Logistic Regression and standard Hinge Linear SVM agree closely at 79.8 to 80.1% accuracy and 0.872 AUC, with L2 leading probability calibration at 0.4533 Log-Loss. H3—we beat `grid <= 10` by +3.02 percentage points overall, +0.041 AUC over `-grid_clean`, +7.4 points in the midfield, and +24.1 points on grid drops. Recognizing our empirical 80–85% DNF plateau and independent per-driver scoring, the best leak-free next steps are Friday FP2 long-run telemetry and pre-race weather and FIA tyre nominations. Thank you—we are happy to take your questions."*
- **Report Basis:** **Section 5.2 (*Conclusion & Future Work*, Body p. 4–5 / PDF p. 5–6)**.

---

### Slide 14 (Q&A Backup) — Cold-Start Edge Cases & Domain Safeguards
![Slide 14](slides/slide_14.png)

- **Assigned Member:** **Person 2 (Lead) — With Group Q&A Support (Marc: A, David: B, Elias: C)**
- **What to Explain (Only if asked during Q&A):** Jump to Slide 14 for any edge-case, leakage, or Sprint-proxy question across the 6 cards:
  1. **Rookie Drivers (`55` debuts):** Beta-Binomial $m$-estimate rates (`0.50` / `0.15`, `m=2`, ext. L5–L6), `0.0` career starts & positions gained, `drv_roll5_avg_pos = NaN` imputed inside training `Pipeline` (window fills across Races 2–5).
  2. **Brand-New Teams (`8` debuts: 2010 R1 + Haas 2016):** Isolated `kannapolis_haas` lineage for Haas 2016 and `team_<ref>` fallback for unmapped future teams (never merge), $m$-estimate rates (`0.50` / `0.10`, `delta=0.0`), rolling pts/pos stay `NaN` until Race 2 via in-split `SimpleImputer(median)`.
  3. **2024 Test Rolling Lookups & Rebrands:** Frozen `2010–21` weights/scalers mean Round `t` of `2024` only reads Rounds `< t` via `.shift(1)` (zero leakage); Kick Sauber `ID 15` reversion fixed via `23 → 13` lineage map; `1995–2009` (`1950+` career starts) warm-start seeds counts only.
  4. **Brand-New Circuits (Miami 2022, Las Vegas 2023):** Neutral track priors (`0.65` grid corr, `0.18` attrition, `0.75` retention, `m=2`) + smoothed affinity (`0.50`, `m=3,4`), zero `NaN`s, and L1 zeroes `7/7` Group C anyway.
  5. **Sprint Weekends, Outlier Clipping & Teammate Isolation:** `18` Sprint weekends (`360` rows) use pre-Sunday grid/qualy (zero leakage; in 2021–22 Sprints, `grid_penalty_drop` is a proxy incl. `12/83` Test Sprint grid shifts); `qualy_gap_to_pole_pct` clipped `[0, 12%]` & teammate delta `[-5, +5%]`; `(entity, raceId)` aggregation before `.shift(1)` prevents same-race Car #1 → Car #2 leakage.
  6. **Race-Day Edge Cases & `6,436`-Row NaN Audit:** Round 1 (`316` rows) inherits prior `const_roll5`, single-car entries (`2` rows) set teammate delta = `0.0`, pit-lane/missing qualy (`85`/`24` rows) handled cleanly, and only `5` columns across all `6,436` rows have `NaN`s (`86` Q1 gaps, `55` rookie `drv_roll5_avg_pos`, `3×8` debut team rolls) → `0` pipeline crashes.
- **Example Script (if asked):**
  > *"Great question—we prepared Slide 14 to cover every cold-start and boundary edge case across six cards. No driver IDs enter the model, so rookies (`55` debuts), brand-new teams (`8` debuts, with Haas 2016 isolated under `kannapolis_haas` and any unmapped future team defaulting to `team_<ref>`), and new tracks like Miami or Las Vegas fall back cleanly to Beta-Binomial m-estimate neutral priors and in-split median imputation. For 2024 test races, our weights and scalers stay completely frozen on 2010–2021—each race only reads earlier rounds via `shift(1)`, and our canonical lineage map prevents Kick Sauber's 2024 ID reversion from pulling 2018 stats. We also explicitly disclose that `grid_penalty_drop` acts as a pre-Sunday proxy including 12 Sprint-weekend shifts in 2022, guard against Q1 outlier spikes via clipping, isolate teammates at the `(entity, raceId)` level, and verify that across all 6,436 rows only 5 columns ever contain `NaN`s—producing zero pipeline crashes."*
- **Report Basis:** **Section 2.1 (*Domain Scrubbing*, Body p. 1 / PDF p. 2)**, **Section 3.1 (*Race-Level Shifting*, Body p. 1–2 / PDF p. 2–3)**, and **Section 3.2 (*Cold-Start Edge Cases & Domain Safeguards*, Body p. 2 / PDF p. 3)**.
