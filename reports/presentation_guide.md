# Final Presentation Division & Defense Guide (Slides 1–14)

**Project:** Predicting Formula 1 Points Finishes (2010–2024) — Project Team 05  
**Deck:** [final_presentation.pdf](final_presentation.pdf) (14 slides: 13 main + Slide 14 Q&A Backup)  
**Supporting Report:** [final_report.pdf](final_report.pdf) (Cover + 5 content pages)

---

## Balanced Role Division (Max 2 Consecutive Slides per Person)

To keep the defense dynamic and avoid anyone speaking for 5 slides straight, the deck is split into **coherent 2-slide micro-blocks** (plus the 1-slide closing):

| Member | Slides | Micro-Blocks Owned | Main Slides | Est. Time |
|---|---|---|---|---|
| **Person 1** | **1–2, 7–8, 13** | Intro & Hypotheses (1–2) → Benchmark & Ablation (7–8) → Final Synthesis (13) | 5 *(incl. quick Title & Closing)* | ~4.5 min |
| **Person 2** | **3–4, 9–10** *(+ 14 Q&A)* | Protocol & Scrubbing (3–4) → L1 Pruning & Weights (9–10) → Cold-Start Backup (14) | 4 *(+ Q&A Backup)* | ~4.5 min |
| **Person 3** | **5–6, 11–12** | EDA & 26 Features (5–6) → Real GP Cases & Error Floor (11–12) | 4 | ~4.5 min |

---

## What ALL Members MUST Know (Shared Core Knowledge)

Regardless of your assigned slides, **every member** must be able to answer these core points during Q&A:

1. **The Core Problem & Why Naive F1 Models Cheat:**
   - We predict a binary pre-race target: **Will a driver finish in the Top 10 (score points)?** across the unified modern scoring era (**2010–2024**, `305` Grands Prix, `6,436` driver-race entries, `47.39%` positive rate, `0` discrepancies vs. `points > 0`).
   - Typical public F1 notebooks fail in 3 ways: (i) mixing pre-2010 scoring rules (Top 5/6/8), (ii) leaking in-race telemetry (`lap_times`, `pit_stops`, target-race `status`, post-race standings), and (iii) using random train/test splits that leak future car upgrades backward in time.
2. **Strict Chronological Split (Zero Test Peeking):**
   - **Train (`2010–2016`, `n = 3,057`)** → fit pipelines & candidate `C` values.
   - **Validation (`2017–2021`, `n = 2,020`)** → select best `C` by ROC-AUC.
   - **Development Refit (`2010–2021`, `n = 5,077`)** → refit locked hyperparameters.
   - **Held-Out Test (`2022–2024`, `n = 1,359`)** → Ground-Effect regulation era, evaluated once.
   - *Key Q&A clarification:* When predicting **Round 10 of 2024**, rolling features read **Rounds 5–9 of 2024** (and circuit features read past years at that circuit). This is **not** leakage because the model's weights/scaler/imputer are **frozen from 2010–2021**—it is simply reading past scoreboard data available on Sunday morning before lights out.
3. **Why Only Two Linear Model Families (Logistic Regression L2/L1 & Linear SVM):**
   - EDA (`Report Fig. 1A`) showed a **smooth diagonal gradient** in `(Grid, Constructor Form)` space—meaning a **tilted linear hyperplane** directly fixes why the vertical `grid <= 10` baseline fails.
   - Regularization controls collinearity across Group A/B (`L2` stabilizes weights; `L1` automatically tests whether Group C can be pruned to zero).
   - Comparing Logistic (log-loss) vs. Linear SVM (hinge loss + Platt calibration) confirms both converge to nearly identical accuracy, AUC, and feature weights without overfitting across the 2022 regulation reset.
4. **The Headline Numbers (Memorize These):**
   - **Baseline (`grid <= 10` scrubbed):** `77.12%` Test Acc, `0.7712` Test AUC.
   - **Linear SVM (`C = 0.0005`, Platt):** **`79.91%`** Test Acc (`+2.80 pp`), `0.8724` AUC, best calibration (**Log-Loss `0.4500`**, **Brier `0.1426`**).
   - **L1 Logistic (`C = 0.01`):** Best Val AUC (`0.8446`) and **Test AUC (`0.8728`)**, `79.84%` Test Acc (`+2.72 pp`); retains **9/26** features on Train tuning and **10/26** on Dev refit (**0/7 Group C**).
   - **L2 Logistic (`C = 0.005`):** `79.84%` Test Acc (`+2.72 pp`), `0.8719` Test AUC, Log-Loss `0.4533`.
   - **Ablation (`A + B >> C`):** `A → A+B` adds **`+0.0215` to `+0.0237`** AUC; `A+B → A+B+C` adds **`≤ +0.0005`** AUC.
   - **Hard Slices & Error Floor:** **`+24.1 pp`** on Grid Penalty Drops (`55.4% → 79.5%`), **`+6.2 pp`** in P8–P13 Midfield (`61.2% → 67.4%`), and **`59.1%` (`75/127`)** of False Positives are unpredictable race-day DNFs/DNS—leaving only **`3.8%`** (`52/1,359`) classified pace misses.
5. **Cold-Start Edge Cases (Rookies, New Teams, New Circuits):**
   - No driver IDs enter the model—only 26 numerical features.
   - Sparse rates use **Empirical Bayes / MAP smoothing** $(\sum y + m \cdot p_0)/(n + m)$ with fixed neutral priors (e.g., `p₀ = 0.50`, `m = 2`).
   - Remaining `NaN`s (e.g., rookie `drv_roll5_avg_pos` or missing Q1 lap gap) are median-imputed strictly inside each training fold's `SimpleImputer`.

---

## Slide-by-Slide Division & Speaking Guide

### Slide 1 — Title & Executive Snapshot
![Slide 1](slides/slide_01.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Introduce the team, the core research question (predicting F1 Top-10 points finishes strictly pre-race across 2010–2024), and preview the 4 headline KPIs at the bottom (`6,436` entries, `26` zero-leakage features, `+2.80 pp` test lift over `grid <= 10`, and `+24.1 pp` on grid-penalty recoveries). Keep it brisk (~20–30 seconds).
- **Example Script:**
  > *"Good morning everyone. We are Team 05, and our project predicts Formula 1 Top-10 points finishes strictly before Sunday lights out across 15 seasons, from 2010 to 2024. Using 26 zero-leakage pre-race features and two interpretable linear models—Logistic Regression and Linear SVM—we beat the strong `grid <= 10` baseline by +2.8 percentage points overall and by +24.1 percentage points whenever fast cars take grid penalties."*
- **Report Basis:** **Cover Page (Page 1)** — Title, Authors, and Abstract.

---

### Slide 2 — Problem Framing & Three Research Hypotheses
![Slide 2](slides/slide_02.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Frame why a simple rule (`grid <= 10`) already gets `77.1%` accuracy, expose the 3 fatal flaws in typical Kaggle/public F1 notebooks (moving scoring regimes, in-race/teammate leakage, random splits), and state the 3 falsifiable hypotheses (**H1**: `A + B >> C`; **H2**: linear models fit the diagonal geometry cleanly; **H3**: multi-group linear models beat `grid <= 10`, especially on penalties and midfield).
- **Example Script:**
  > *"Why is this problem harder than it looks? Simply predicting that anyone starting in the top 10 finishes in the top 10 already scores 77.1%. Most public F1 notebooks claim higher numbers only because they commit three fatal errors: mixing pre-2010 scoring rules, leaking in-race telemetry like pit stops or lap times, or shuffling seasons randomly. To do this honestly, we framed three falsifiable hypotheses: H1 tests whether Qualifying and Rolling Form dominate Circuit History; H2 tests whether regularized linear models capture the decision boundary cleanly; and H3 tests whether we consistently beat `grid <= 10`, especially on grid-penalty drops and the P8–P13 midfield. Person 2 will now explain how our protocol and data scrubbing enforce zero leakage."*
- **Report Basis:** **Section 1 (*Introduction & Objectives*, Body p. 1 / PDF p. 2)** — Flaws (i)–(iii) and Hypotheses H1–H3.

---

### Slide 3 — Core Engineering & Model-Choice Justifications
![Slide 3](slides/slide_03.png)

- **Assigned Member:** **Person 2**
- **What to Explain:** Justify the three foundational design choices: (1) restricting targets to `2010–2024` while using `1995–2009` strictly for warm-starting counts; (2) strict chronological Train (`2010–16`) / Val (`2017–21`) / Test (`2022–24`) across the 2022 Ground-Effect reset; and (3) choosing only **L2/L1 Logistic Regression** and **Linear SVM** (geometry verified in EDA, multicollinearity control, hinge vs. log-loss comparison, no black-box era overfitting).
- **Example Script:**
  > *"Every design choice in our pipeline has a domain justification. First, we restrict targets to 2010–2024 so the Top-10 rule is 100% uniform, using 1995–2009 only to warm-start career and circuit counts. Second, we split strictly by season—training on 2010–2016, tuning C on 2017–2021, and holding out 2022–2024 completely to test generalization across the 2022 Ground-Effect regulation change. Finally, we deliberately restrict ourselves to L2/L1 Logistic Regression and Linear SVM: EDA revealed a smooth diagonal boundary, regularization handles collinearity between qualifying and form, L1 automatically tests whether Circuit History can be pruned, and we avoid black-box overfitting."*
- **Report Basis:** **Section 2.1 (*Period Restriction*, Body p. 1 / PDF p. 2)** and **Section 3.3 (*Temporal Split & Justification of Chosen Models*, Body p. 2–3 / PDF p. 3–4)**.

---

### Slide 4 — Domain Scrubbing & Adversarial Leakage Verification
![Slide 4](slides/slide_04.png)

- **Assigned Member:** **Person 2**
- **What to Explain:** Highlight the three hidden data traps discovered in Follow-up #1: (1) `85` pit-lane/DNS starts coded as `grid == 0` (remapping to `n_entries + 1` lifts the baseline by `+0.89 pp` to `76.91%`); (2) constructor rebrands—especially Kick Sauber reverting to ID `15` in 2024 after 5 years as Alfa Romeo ID `51`—fixed via 13 canonical lineages; and (3) same-race teammate leakage prevented by aggregating to `(entity, raceId)` before `.shift(1)`. Point to the `5/5 PASS` automated test suite and pipeline-only imputation/scaling, then hand off to Person 3.
- **Example Script:**
  > *"Before modeling, domain auditing uncovered three subtle traps in the raw Ergast tables. First, 85 pit-lane starts are coded as grid zero, so a naive `grid <= 10` rule treats them as pole position; remapping them behind the field immediately lifts baseline accuracy by 0.89 percentage points. Second, team rebrands break rolling form—most dramatically, Kick Sauber reverted to its 2018 ID in 2024 after five years as Alfa Romeo, which would have fed 2018 stats into 2024 Round 1; mapping 23 IDs into 13 canonical lineages fixes this. Third, because two cars share a team in the same race, a naive row shift leaks Car 1's finish into Car 2, so we aggregate at the race level before shifting. All five automated hygiene tests in `test_pipeline.py` pass. Now Person 3 will show what EDA revealed and how we built our 26 features."*
- **Report Basis:** **Section 2.1 (*Domain Scrubbing*, Body p. 1 / PDF p. 2)** and **Section 3.1 (*Leakage-Free Feature Engineering & Schema Guards*, Body p. 1–2 / PDF p. 2–3)**.

---

### Slide 5 — Exploratory Data Analysis (Dev 2010–2021 Only)
![Slide 5](slides/slide_05.png)

- **Assigned Member:** **Person 3**
- **What to Explain:** Walk through **Panel A** (Grid Band × Constructor Form heatmap): show the **smooth diagonal color gradient** from top-right (`88%`) to bottom-left (`2%`). Contrast Q5 top teams from P16+ (`66%` Top-10!) vs. Q1 backmarkers from P6–P10 (`43%`—below a coin flip!), and note that `grid <= 10` collapses to `59.6%` inside P8–P13. Briefly point to **Panel B** showing continuous rolling form preserved across team rebrands.
- **Example Script:**
  > *"All EDA was strictly confined to 2010–2021 so we never peeked at the test set. Panel A is the single most important plot for our model choice: notice the smooth diagonal gradient from dark blue in the top-right to yellow in the bottom-left. A vertical `grid <= 10` cutoff ignores team form completely—so it fails when a top-quintile Q5 car starts P16+ and still scores points 66% of the time, or when a weak Q1 car starts P6–P10 and drops to 43%. Inside the P8–P13 midfield, the baseline collapses to 59.6%. Panel B confirms our canonical lineages keep rolling team pace continuous across rebrands."*
- **Report Basis:** **Section 2.2 (*Exploratory Data Analysis*, Body p. 1 / PDF p. 2)** and **Figure 1A–B (Body p. 2 / PDF p. 3)**.

---

### Slide 6 — Feature Engineering Architecture (26 Features in 3 Groups)
![Slide 6](slides/slide_06.png)

- **Assigned Member:** **Person 3**
- **What to Explain:** Present the 3 disjoint feature groups: **Group A (8 Qualifying & Grid)** including `qualy_pos` (sees through penalties) and non-negative `grid_penalty_drop`; **Group B (11 Rolling Momentum)** split into 6 constructor + 5 driver race-shifted features on a unified modern points scale; and **Group C (7 Circuit History)** with altitude, overtaking correlation, attrition, and EB-shrunk affinity. Explain the bottom bar: **Empirical Bayes / MAP smoothing** $(\sum y + m \cdot p_0)/(n+m)$ stabilizes sparse rookie/new-circuit rates without target peeking, and univariate AUCs already foreshadow `A & B >> C` (`0.7088 / 0.7277` vs. `0.5765`). Hand off cleanly to Person 1.
- **Example Script:**
  > *"To test H1 cleanly, we partitioned 26 strictly pre-race features into three disjoint groups. Group A has 8 qualifying and grid features, including raw Saturday qualifying rank and non-negative penalty drop so the model can see through engine penalties. Group B has 11 race-shifted rolling momentum features for both constructor and driver on a unified modern points scale. Group C captures 7 historical circuit features like overtaking difficulty and prior track affinity. For sparse histories—like rookies or brand-new circuits—we apply Empirical Bayes smoothing with fixed neutral priors, avoiding noisy 0% or 100% rates without leaking target statistics. Even univariately, Groups A and B average above 0.70 AUC while Group C lags at 0.5765. Now Person 1 will present our benchmark and ablation results."*
- **Report Basis:** **Table 1 (Body p. 2 / PDF p. 3)**, **Section 3.1 (Body p. 1–2 / PDF p. 2–3)**, and **Section 3.2 (*Cold-Start Edge Cases*, Body p. 2 / PDF p. 3)**.

---

### Slide 7 — Held-Out Test Benchmark (`2022–2024`, `n = 1,359`)
![Slide 7](slides/slide_07.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Present the main held-out test results across Accuracy (A), ROC-AUC (B), and Log-Loss (C). Emphasize that **all three linear models beat `grid <= 10` (`77.12%`)**: **Linear SVM (`C=0.0005`, Platt)** achieves highest accuracy (`79.91%`, `+2.80 pp`) and best probability calibration (Log-Loss `0.4500`, Brier `0.1426`); **L1 Logistic (`C=0.01`)** leads Validation (`0.8446`) and Test ROC-AUC (`0.8728`) at `79.84%` accuracy; **L2 Logistic (`C=0.005`)** matches `79.84%` (`0.8719` AUC). Point out how closely log-loss and hinge-loss families converge—confirming **H2** and **H3**.
- **Example Script:**
  > *"Evaluating once on the held-out 2022–2024 Ground-Effect seasons, every linear model beats the scrubbed `grid <= 10` rule across every metric. Linear SVM with Platt calibration reaches 79.91% accuracy—a +2.80 percentage point lift—and achieves the best probability calibration with a Log-Loss of 0.4500 and Brier score of 0.1426. L1 Logistic wins both Validation and Test ROC-AUC at 0.8728 with 79.84% accuracy, and L2 Logistic matches it closely at 79.84% and 0.8719 AUC. The tight agreement between log-loss and hinge-loss boundaries confirms H2 and H3 without needing opaque ensembles."*
- **Report Basis:** **Table 2 (Body p. 2 / PDF p. 3)**, **Figure 2 & Section 4.1 (Body p. 3 / PDF p. 4)**.

---

### Slide 8 — Centerpiece: 7-Subset Ablation & Exact Shapley Attribution
![Slide 8](slides/slide_08.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Walk through **Panel A** (21 tuned pipelines across all 7 non-empty subsets of `A, B, C`): adding **Form (B)** to **Qualifying (A)** gives a universal **`+0.022` to `+0.024`** AUC jump (`0.850 → 0.872`), whereas adding **Circuit History (C)** on top of `A+B` adds **`+0.0000` to `+0.0005`** AUC. Explain the subtle insight: why does standalone `C` get `0.778` AUC? Only as a **lagged proxy for persistent team quality** (good teams have good past circuit rates)—once current form `B` is observed, `C` is subsumed. **Panel B** confirms exact 3-player Shapley values give `A+B` **81–83%** of Log-Loss reduction. Hand off cleanly to Person 2.
- **Example Script:**
  > *"This slide is our centerpiece test of Hypothesis H1. We retuned all 7 non-empty subsets of Groups A, B, and C across all three models—21 tuned pipelines in total. Adding Rolling Form B onto Qualifying A delivers a universal +0.022 to +0.024 jump in Test ROC-AUC across every model. By contrast, adding Circuit History C onto A+B moves AUC by at most 0.0005—virtually zero. Why does standalone C still reach 0.778 AUC? Simply because historical team circuit rates act as a lagged proxy for persistent team quality; once you observe current rolling form, circuit affinity adds nothing new. Exact 3-player Shapley attribution in Panel B confirms A and B capture 81 to 83% of Log-Loss reduction. Person 2 will now show how L1 regularization independently confirms this and what weights the models learned."*
- **Report Basis:** **Section 4.2 (Body p. 3 / PDF p. 4)** and **Figure 3A–B (Body p. 4 / PDF p. 5)**.

---

### Slide 9 — Regularization Tuning & L1 Automatic Feature Pruning
![Slide 9](slides/slide_09.png)

- **Assigned Member:** **Person 2**
- **What to Explain:** Explain **Panel A** (Train vs. Validation bias–variance curve across $C \in [5\times 10^{-4}, 10]$): strong shrinkage is optimal (`L1: 0.01`, `L2: 0.005`, `SVM: 0.0005`), while L1 underfits below `C = 0.002`. Explain **Panel B** (L1 sparsity path): at Validation-optimal `C = 0.01`, L1 independently zeroes **7 out of 7 Group C features** twice—retaining **9/26 (`3A+6B+0C`)** on Train tuning and **10/26 (`4A+6B+0C`)** on the Development refit—and reaches `79.84%` accuracy / `0.8728` AUC / `0.7964` F1 at the default `0.50` cutoff with no post-hoc threshold tuning.
- **Example Script:**
  > *"Slide 9 gives an independent proof of H1 through L1 regularization. In Panel A, sweeping inverse regularization C on Validation shows that strong shrinkage prevents overfitting across eras, peaking at C = 0.01 for L1, 0.005 for L2, and 0.0005 for Linear SVM. In Panel B, tracking active non-zero features in L1 Lasso shows that at optimal C = 0.01, Lasso automatically zeroes all seven Circuit History features—keeping 9 of 26 on Train tuning and 10 of 26 on the Development refit, listed in the pills at bottom-left—while achieving 79.84% accuracy and 0.8728 AUC using the standard 0.50 cutoff."*
- **Report Basis:** **Section 4.3 item 1 (Body p. 3 / PDF p. 4)** and **Figure 4A–B (Body p. 4 / PDF p. 5)**.

---

### Slide 10 — Simple Model Interpretability (Standardized Weights)
![Slide 10](slides/slide_10.png)

- **Assigned Member:** **Person 2**
- **What to Explain:** Show **Panel A** (Top-12 standardized coefficients): both Logistic Regression and Linear SVM agree on the exact same top drivers—`const_roll10_avg_pos`, `qualy_pos`, `grid_clean`, `const_roll5_top10_rate`, and `grid_pct` (note negative weights for position features mean lower/better position → higher Top-10 probability!). Show **Panel B**: Group A + Group B account for **96–97%** of total $|w|$ in L2/SVM and **100% (`50% A / 50% B / 0% C`)** in L1 Lasso. Hand off cleanly to Person 3.
- **Example Script:**
  > *"Because we chose regularized linear models, we can inspect the exact standardized weights directly—no black-box approximations needed. In Panel A, all three models rank the exact same top predictors: 10-race constructor average finish, Saturday qualifying rank, scrubbed grid position, 5-race constructor Top-10 rate, and grid percentile. Notice the signs make complete physical sense: lower position numbers have negative weights because starting closer to P1 increases points probability. In Panel B, summing total absolute weight by group shows A and B account for 96 to 97% of L2 and SVM weight, and 100% of L1 Lasso weight—leaving Circuit History at 0 to 4%. Now Person 3 will show how these weights translate into real Grand Prix wins and where our remaining errors come from."*
- **Report Basis:** **Section 4.3 item 2 (Body p. 3 / PDF p. 4)** and **Figure 5A–B (Body p. 4 / PDF p. 5)**.

---

### Slide 11 — Hard-Slice Triumphs & Real Grand Prix Case Studies
![Slide 11](slides/slide_11.png)

- **Assigned Member:** **Person 3**
- **What to Explain:** Show **where** the `+2.80 pp` overall lift comes from: **`+24.1 pp`** on Grid Penalty Drops (`55.4% → 79.5%`, `n = 83`) and **`+6.2 pp`** in the P8–P13 Midfield (`61.2% → 67.4%`, `n = 405`), plus `+3.9 pp` (2022) and `+5.5 pp` (2023). Highlight 2–3 concrete case studies from the table: upgrading penalized front-runners (**Verstappen Spa 2024 P11/Q1 → P4**, `85.9%`/`86.1%`; **Verstappen Singapore 2023 P11/Q11 → P5**, `80.7%`/`79.7%`) and downgrading promoted backmarkers (**Latifi Monza 2022 P10/Q16 → P15**, `18.6%`/`17.4%`; **Sargeant Zandvoort 2023 P10 → DNF**, `17.9%`/`21.0%`).
- **Example Script:**
  > *"Where does our improvement actually happen on Sunday? In the hardest slices where `grid <= 10` breaks down. On Grid Penalty Drops of 3 or more places, accuracy jumps +24.1 percentage points—from 55.4% to 79.5%—and in the P8–P13 midfield it jumps +6.2 points. The table shows real 2022–2024 Grands Prix where both models overturned the naive rule before lights out: they confidently backed Verstappen's Spa penalty recoveries and Singapore 2023 comeback with over 80% probability, while correctly downgrading Latifi at Monza and Sargeant at Zandvoort to under 21% despite Top-10 starts."*
- **Report Basis:** **Section 5.1 (*Hard-Slice Triumphs*, Body p. 3 / PDF p. 4)**, **Table 3 (Body p. 5 / PDF p. 6)**, and **Notebook 02 Cell 13**.

---

### Slide 12 — Critical Error Appraisal & Irreducible Bayes Floor
![Slide 12](slides/slide_12.png)

- **Assigned Member:** **Person 3**
- **What to Explain:** Audit all `127` False Positives of L2 Logistic (**Panel A & B**): **`59.1%` (`75/127`)** are completely unpredictable race-day retirements (`39` mechanical DNFs, `32` crashes/incidents, `4` DNS/DSQ)—like pole-sitters Verstappen (Australia '24 brakes), Leclerc (Baku '22 power unit), and Sainz (COTA '22 Turn-1 crash) with `>91%` predicted probability. Only **`52/1,359` (`3.8%`)** were true classified P11+ pace misses! Likewise, **`87.1%` (`128/147`)** of False Negatives occurred in chaotic races with `≥ 2` retirements. Also mention the honest 2024 nuance: `0.914` AUC, while `11.3%` low DNF rate lets `grid <= 10` (`83.7%`) roughly match SVM (`83.5%`). Hand off to Person 1 for the final synthesis.
- **Example Script:**
  > *"To be honest about our remaining errors, we audited every single False Positive on 2022–2024. Panel B reveals that 59.1%—75 out of 127 False Positives—were unpredictable race-day retirements or DNS: 39 mechanical failures, 32 crashes, and 4 DNS/DSQ, including pole-sitters like Verstappen's brake failure in Australia 2024. That leaves only 52 classified pace misses across 1,359 starts—just 3.8%. Similarly, 87.1% of False Negatives occurred in chaotic races with two or more retirements. We also report 2024 honestly: despite a 0.914 ROC-AUC, 2024 had a 15-year-low 11.3% DNF rate, so the simple grid rule nearly matched SVM at 83.7% vs. 83.5%. Person 1 will now wrap up with our final takeaways."*
- **Report Basis:** **Section 5.1 (*Quantifying the Irreducible Bayes Error Ceiling* & *Honest 2024 Regime Appraisal*, Body p. 3–4 / PDF p. 4–5)**, **Figure 6A–C**, and **Table 3 (Body p. 5 / PDF p. 6)**.

---

### Slide 13 — Final Synthesis & Scientific Takeaway
![Slide 13](slides/slide_13.png)

- **Assigned Member:** **Person 1**
- **What to Explain:** Deliver a crisp closing recap confirming all three hypotheses (**H1**, **H2**, **H3**), stating the honest pre-race accuracy ceiling (**`80–84%`** due to `~12–15%` irreducible race-day chaos), and naming the two concrete leak-free future signals (**FastF1 Friday FP2 long-run pace** and **pre-race weather + FIA tyre nominations**). Invite questions.
- **Example Script:**
  > *"To wrap up: all three hypotheses are confirmed. H1—Qualifying and Rolling Form deliver virtually 100% of predictable pre-race signal, while Circuit History adds at most 0.0005 AUC and is zeroed 7 out of 7 by L1 Lasso. H2—Regularized Logistic Regression and Linear SVM agree closely around 80% accuracy and 0.872–0.873 AUC with top calibration. H3—we beat `grid <= 10` by +2.80 points overall, +6.2 in the midfield, and +24.1 on grid-penalty drops. Because crashes and mechanical failures cap strictly pre-race tabular accuracy near 80–84%, the best leak-free next steps are Friday FP2 long-run telemetry and pre-race weather and tyre nominations. Thank you—we are happy to take your questions."*
- **Report Basis:** **Section 5.2 (*Conclusion & Future Work*, Body p. 4–5 / PDF p. 5–6)**.

---

### Slide 14 (Q&A Backup) — Cold-Start Edge Cases & Domain Safeguards
![Slide 14](slides/slide_14.png)

- **Assigned Member:** **Person 2 (Lead) — All Members Ready**
- **What to Explain (Only if asked during Q&A):** Jump to Slide 14 if a professor asks *"What happens for rookies, brand-new teams like Haas 2016, new tracks like Miami/Las Vegas, or Round 1?"*. Point directly to the four boxes: (1) Rookies (`55` debut rows) use EB priors (`0.50` / `0.15`, `m=2`), `0.0` starts/positions gained, and fold-level median imputation for `drv_roll5_avg_pos`; (2) New Teams (`8` debuts) get isolated `team_<ref>` slugs so they never merge into unrelated lineages; (3) New Circuits fall back smoothly to neutral F1 priors (`0.65` grid corr, `0.18` attrition, `0.75` retention, `0.50` affinity) with zero `NaN`s; (4) Round 1 inherits prior-season `const_roll5_pts_per_car`, single-car teams set teammate delta to `0.0`, and missing Q1 lap gaps are imputed inside each training fold.
- **Example Script (if asked):**
  > *"Great question—we prepared a backup slide specifically for cold-start edge cases. Because no driver IDs enter the model, rookies, new teams, and new tracks never break the pipeline: sparse rates use fixed Empirical Bayes priors, unmapped new teams like Haas 2016 get isolated slugs, Round 1 inherits prior-season 5-race team form, and any remaining `NaN`s—like a rookie's first-race average finish or missing Q1 lap gap—are median-imputed strictly inside the training pipeline's `SimpleImputer`."*
- **Report Basis:** **Section 3.2 (*Cold-Start Edge Cases & Domain Safeguards*, Body p. 2 / PDF p. 3)**.
