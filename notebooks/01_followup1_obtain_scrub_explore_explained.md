# Delivery 1 — Follow-up #1: Obtain, Scrub & Explore (Detailed Line-by-Line Explained Copy)

> **Source Notebook:** [`01_followup1_obtain_scrub_explore.ipynb`](01_followup1_obtain_scrub_explore.ipynb)  
> **Purpose of This Document:** Complete, faithful copy of the entire notebook preserving every Markdown section, every code cell, and every observed output, enriched with **detailed `#` comments inside every Python code block** and **step-by-step explanations** of the pandas mechanics, domain F1 logic, mathematical formulas, and machine learning methodology.

---

## Cell 0 (Markdown) — Title, Research Objective, Hypothesis & Methodological Guardrails

# Delivery 1 — Follow-up #1: Obtain, Scrub & Explore
### Predicting Formula 1 Points Finishes (2010–2024): A Temporal Study of Qualifying Position, Rolling Constructor Momentum, and Historical Circuit Affinity

* **Course:** Fundamentals of Machine Learning (2026–27) — Autonomous University of Barcelona (UAB)
* **Project Team 05:** Marc Font Hostalet, David Redrejo Pérez, Elias Barreiro Pena
* **Workflow Scope (OSEMN — Follow-up #1, Dec 4):** **Obtain** $\rightarrow$ **Scrub** $\rightarrow$ **Temporal Feature Engineering** $\rightarrow$ **Explore (EDA)**
* **Dataset:** Formula 1 World Championship (1950–2024), Ergast / Kaggle relational tables (`rohanrao/formula-1-world-championship-1950-2020`)

---

### 1. Research Objective, Hypothesis & Methodological Guardrails

**Objective:** Predict whether a driver finishes in the points (**Top-10**, binary classification) in the modern Formula 1 points-scoring era (**2010–2024**) using strictly **pre-race** information organized into three disjoint factor groups:
1. **Group A (`A_qualifying`, 8 features):** Starting grid & Saturday qualifying pace/context.
2. **Group B (`B_form`, 11 features):** Strictly prior-race rolling constructor and driver momentum & reliability.
3. **Group C (`C_track`, 7 features):** Circuit structural properties and strictly prior historical driver/constructor circuit affinity.

**Research Hypothesis:** Qualifying rank and recent constructor/driver rolling momentum carry substantially greater predictive weight than historical circuit affinity, enabling interpretable regularized linear models (Regularized Logistic Regression & Linear SVM) to match or exceed non-linear tree ensembles while outperforming the strong `grid <= 10` heuristic baseline (~77% accuracy).

#### Explicit Alignment with Instructor Feedback
| Instructor Requirement | Implemented Engineering Guardrail |
| :--- | :--- |
| **Restrict period (scoring rules changed)** | Target modeling rows strictly restricted to **2010–2024** (unified Top-10 points regime, **47.4%** positive rate). Pre-2010 data (1995–2009) used *only* for warm-starting strictly past historical counts/averages. |
| **Never use in-race variables as features** | Zero columns from `lap_times`, `pit_stops`, target-race `status`, race `laps`/`time`/`milliseconds`, `fastestLap`, or post-race standings enter the feature matrix. |
| **Compute rolling features strictly from prior races** | All rolling & historical statistics are aggregated to race level and shifted strictly by 1 race (`shift(1)`), preventing both same-race target leakage and same-race teammate leakage. |
| **Split strictly by season** | **Development:** 2010–2021 (12 seasons, $n=5{,}077$, 5-fold expanding-window CV on 2017–2021). **Held-out Test:** 2022–2024 Ground-Effect era (3 seasons, $n=1{,}359$). All exploratory feature-target analyses are restricted to 2010–2021. |
| **Establish `grid <= 10` (~77%) baseline** | Evaluated both raw (`76.03%`) and scrubbed (`76.91%`, fixing `grid == 0` pit-lane starts) across all seasons and in the high-uncertainty midfield zone (P8–P13). |
| **Prepare 3-group ablation study** | Features cleanly partitioned into disjoint Groups A, B, and C for the full $2^3 - 1 = 7$-subset ablation matrix in Follow-up #2. |

> **Detailed Context — Why These Guardrails Matter:**  
> Public Formula 1 ML notebooks commonly achieve artificially inflated accuracy (often >90%) by accidentally leaking post-race or in-race signals: using fastest lap / pit-stop / race-time columns, using post-race championship standings, aggregating constructor averages across both teammates *including* the current race, or applying random train/test splits (which leak end-of-season car upgrades backward to predict early-season races). Every design decision below prevents those leaks while keeping the code transparent and reproducible.

---

## Cell 1 (Code) — Standard Imports, Project Paths & Shared Domain Constants

> **Detailed Explanation:**  
> This cell resolves the project root folder cleanly regardless of whether Jupyter starts inside `project/` or `project/notebooks/`, registers `project/` on `sys.path`, loads the scientific stack (`numpy`, `pandas`, `matplotlib`, `scipy`, `scikit-learn`, `statsmodels`), and imports **only static configuration constants, lookup dictionaries, and plot styling** from `src/` so that all actual data processing, feature engineering, and plotting logic stays directly visible inside the notebook.
>
> **What is imported from `src/`:**
> - `REQUIRED_TABLES` (`src/data.py`): Tuple of the 12 non-telemetry CSV filenames (`circuits.csv`, `constructors.csv`, `constructor_results.csv`, `constructor_standings.csv`, `drivers.csv`, `driver_standings.csv`, `qualifying.csv`, `races.csv`, `results.csv`, `seasons.csv`, `sprint_results.csv`, `status.csv`). Notice `lap_times.csv` and `pit_stops.csv` are excluded.
> - `CONSTRUCTOR_LINEAGE_MAP` (`src/data.py`): Dictionary mapping 25 Ergast `constructorId` integers across rebrands (e.g., Force India `10` $\rightarrow$ Racing Point `211` $\rightarrow$ Aston Martin `117` $\rightarrow$ `"silverstone_aston"`; BMW Sauber `2` / Sauber `15` / Alfa Romeo `51` $\rightarrow$ `"hinwil_sauber"`; Toro Rosso `5` / AlphaTauri `213` / RB `215` $\rightarrow$ `"faenza_rb"`).
> - `MODERN_POINTS_MAP` (`src/data.py`): Unified FIA Top-10 points scale `{1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0, 6: 8.0, 7: 6.0, 8: 4.0, 9: 2.0, 10: 1.0}`.
> - `INCIDENT_STATUSES` & `DNS_DNQ_DSQ_STATUSES` (`src/data.py`): Exact sets of Ergast status strings used to separate crash/collision retirements (`"Accident"`, `"Collision"`, `"Spun off"`, etc.) and non-starts/disqualifications (`"Disqualified"`, `"Withdrew"`, `"107% Rule"`, etc.) from mechanical failures.
> - `FEATURE_GROUPS`, `ALL_FEATURES`, `FEATURE_LABELS`, `METADATA_COLUMNS`, `TRAIN_END_YEAR` (`2021`), `TEST_START_YEAR` (`2022`) (`src/features.py`): Exact feature partition (`8 + 11 + 7 = 26`) and temporal split boundary.
> - `DATA_RAW_DIR`, `DATA_PROCESSED_DIR`, `FIGURES_F1_DIR`, `REPORTS_DIR`, `PALETTE` (Okabe-Ito colorblind-safe hex dict), `RANDOM_STATE` (`42`), `configure_plot_style()` (`src/utils.py`): Shared paths, deterministic seed, and matplotlib publication theme (`dpi=120`, `savefig.dpi=300`, clean spines, dashed grid).

```python
# Standard library imports for JSON serialization, Python module path handling, and filesystem paths
import json
import sys
from pathlib import Path

# Resolve the current working directory to an absolute Path object
PROJECT_ROOT = Path.cwd().resolve()
# If the notebook kernel started inside the `notebooks/` subfolder, move one directory up to `project/`
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
# Prepend `project/` to Python's import search path so `from src...` works cleanly from anywhere
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Core scientific computing, visualization, and statistical libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr                              # Non-parametric rank correlation (Spearman rho)
from sklearn.feature_selection import mutual_info_classif    # Non-linear mutual information estimator (in nats)
from sklearn.metrics import roc_auc_score                    # Univariate ROC-AUC discriminative ranking
from statsmodels.stats.outliers_influence import variance_inflation_factor  # Multicollinearity diagnostic (VIF)

# Import static domain dictionaries and table lists from src/data.py (no opaque pipeline wrappers)
from src.data import (
    CONSTRUCTOR_LINEAGE_MAP,   # Maps raw Ergast constructorId -> canonical longitudinal team lineage slug
    DNS_DNQ_DSQ_STATUSES,      # Set of status strings representing DNS/DNQ/DSQ exclusions
    INCIDENT_STATUSES,         # Set of status strings representing crashes, collisions, and spins
    MODERN_POINTS_MAP,         # Dictionary mapping finishing position 1..10 -> FIA 25-18-15-...-1 points
    REQUIRED_TABLES,           # Tuple of the 12 core Ergast CSV filenames (excludes lap_times & pit_stops)
)

# Import feature group schema, display names, and temporal cutoff years from src/features.py
from src.features import (
    ALL_FEATURES,              # Ordered list of all 26 pre-race feature names (Group A + Group B + Group C)
    FEATURE_GROUPS,            # Dict partitioning the 26 features into A_qualifying (8), B_form (11), C_track (7)
    FEATURE_LABELS,            # Dict mapping internal column names -> readable axis/table descriptions
    METADATA_COLUMNS,          # List of identifiers & post-race outcome columns kept for traceability/evaluation
    TEST_START_YEAR,           # 2022: first season of the Ground-Effect Held-Out Test set (2022-2024)
    TRAIN_END_YEAR,            # 2021: final season of the Development set (2010-2021)
)

# Import standardized directory paths, Okabe-Ito color palette, seed, and matplotlib rcParams config
from src.utils import (
    DATA_PROCESSED_DIR,        # project/data/processed
    DATA_RAW_DIR,              # project/data/raw
    FIGURES_F1_DIR,            # project/reports/figures/followup1
    PALETTE,                   # Colorblind-safe Okabe-Ito palette dict ("blue", "orange", "vermillion", "green", etc.)
    RANDOM_STATE,              # Global seed = 42 for reproducible Mutual Information estimation
    REPORTS_DIR,               # project/reports
    configure_plot_style,      # Applies uniform matplotlib/seaborn publication styling (300 DPI, clean axes)
)

# Ensure output folders exist before saving processed data, univariate metrics CSVs, or figures
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_F1_DIR.mkdir(parents=True, exist_ok=True)
(REPORTS_DIR / "metrics").mkdir(parents=True, exist_ok=True)
configure_plot_style()

# Configure pandas console/HTML printing width so tables do not truncate awkwardly
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 120)
print(f"Project root: {PROJECT_ROOT}")
```

**Observed Output (Cell 1):**
```text
Project root: C:\Users\david\Desktop\AI UAB\MACHINE LEARNING\project
```

---

## Cell 2 (Markdown) — Section 2: Obtain

---
### 2. Obtain — Relational Schema Audit & Scoring Era Selection

The Ergast / Kaggle Formula 1 dataset is a **normalized relational database** spanning 14 CSV tables linked via foreign keys (`raceId`, `driverId`, `constructorId`, `circuitId`, `statusId`). Below we load the 12 core pre-race/result tables (explicitly excluding in-race `lap_times.csv` and `pit_stops.csv`), audit row counts and missingness (`\N` decoded as `NaN`), and empirically motivate restricting our modeling target to **2010–2024**.

---

## Cell 3 (Code) — Load Raw CSV Tables, Audit Shapes & Compare Scoring Eras

> **Detailed Explanation:**  
> 1. **Null Token Decoding (`na_values=["\\N", ""]`):** In raw Ergast CSV exports, missing entries (such as unrecorded `q2`/`q3` times or historical lap speeds) are stored literally as the two-character string `\N` rather than blank cells. Passing `na_values=["\\N", ""]` to `pd.read_csv` ensures pandas immediately parses every `\N` as `NaN` rather than polluting numeric columns with object strings.
> 2. **Relational Table Audit:** Loops over the 12 loaded DataFrames to count rows, columns, and total missing cells per table so we know exactly where missingness originates before joining.
> 3. **Historical Scoring Era Comparison:** Joins `results` with `races` (`year`) across the full `1950–2024` span and aggregates four distinct FIA points rules (`Top 5`, `Top 6`, `Top 8`, `Top 10`), computing both the *actual points-scoring rate* (`points > 0`) and *Top-10 finish rate* (`positionOrder <= 10`) alongside average grid size.

```python
# 1) Load the 12 core relational CSV tables directly from data/raw/
#    - fname.replace(".csv", "") strips the extension to use clean keys like "results", "races", "qualifying"
#    - na_values=["\\N", ""] converts Ergast's literal '\N' null markers and empty strings into proper NaN values
tables = {
    fname.replace(".csv", ""): pd.read_csv(DATA_RAW_DIR / fname, na_values=["\\N", ""])
    for fname in REQUIRED_TABLES
}

# Summarize row count, column count, and total missing cells across all 12 loaded relational tables
table_audit_df = (
    pd.DataFrame([
        {
            "table_name": name,
            "rows": len(df),
            "cols": df.shape[1],
            "missing_cells": int(df.isna().sum().sum()),  # Double .sum() totals NaNs across all columns and rows
        }
        for name, df in tables.items()
    ])
    .sort_values("rows", ascending=False)  # Show largest tables first (driver_standings, results, etc.)
    .reset_index(drop=True)
)
display(table_audit_df)

# 2) Compare historical FIA scoring regimes across the full 1950-2024 dataset
#    Join `results` (one row per driver-race entry) with `races` to attach the season `year`
all_results = tables["results"].merge(tables["races"][["raceId", "year"]], on="raceId", how="inner")

# Define the four major FIA points-scoring eras in F1 World Championship history
scoring_eras = [
    ("1950-1959 (Top 5)", 1950, 1959),    # Only top 5 finishers scored championship points
    ("1960-2002 (Top 6)", 1960, 2002),    # Top 6 scored points (with minor variations in 1960)
    ("2003-2009 (Top 8)", 2003, 2009),    # Expanded to top 8 (10-8-6-5-4-3-2-1)
    ("2010-2024 (Top 10)", 2010, 2024),   # Modern unified Top-10 points system (25-18-15-12-10-8-6-4-2-1)
]

# Compute summary statistics for each historical scoring era
eras_rows = []
for label, y0, y1 in scoring_eras:
    # Filter driver-race entries falling within [y0, y1] inclusive
    sub = all_results[all_results["year"].between(y0, y1)]
    eras_rows.append({
        "era": label,
        "rows": len(sub),
        "races": int(sub["raceId"].nunique()),
        # Share of starters who actually scored championship points under that era's FIA rule (%)
        "points_scoring_rate": round(float((sub["points"] > 0).mean() * 100), 2),
        # Share of starters who finished inside the Top 10 regardless of points rules (%)
        "top10_rate": round(float((sub["positionOrder"] <= 10).mean() * 100), 2),
        # Average number of cars entered per Grand Prix in that era
        "mean_field_size": round(float(sub.groupby("raceId")["resultId"].count().mean()), 1),
    })

eras_df = pd.DataFrame(eras_rows)
print("\nHistorical FIA Scoring Regimes (Justifying 2010-2024 Period Restriction):")
display(eras_df)
```

**Observed Outputs (Cell 3):**

| table_name | rows | cols | missing_cells |
| :--- | ---: | ---: | ---: |
| `driver_standings` | 34,863 | 7 | 0 |
| `results` | 26,759 | 18 | 122,887 |
| `constructor_standings` | 13,391 | 7 | 0 |
| `constructor_results` | 12,625 | 5 | 12,608 |
| `qualifying` | 10,494 | 9 | 11,668 |
| `races` | 1,125 | 18 | 11,349 |
| `drivers` | 861 | 9 | 1,559 |
| `sprint_results` | 360 | 16 | 73 |
| `constructors` | 212 | 5 | 0 |
| `status` | 139 | 2 | 0 |
| `circuits` | 77 | 9 | 0 |
| `seasons` | 75 | 2 | 0 |

*Historical FIA Scoring Regimes (Justifying 2010-2024 Period Restriction):*

| era | rows | races | points_scoring_rate | top10_rate | mean_field_size |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1950-1959 (Top 5)` | 2,007 | 84 | 23.62 | 45.34 | 23.9 |
| `1960-2002 (Top 6)` | 15,782 | 613 | 23.22 | 38.85 | 25.7 |
| `2003-2009 (Top 8)` | 2,534 | 123 | 38.75 | 48.54 | 20.6 |
| `2010-2024 (Top 10)` | 6,436 | 305 | 47.39 | 47.39 | 21.1 |

---

## Cell 4 (Markdown) — Key Obtain Findings & Section 3: Scrub

**Key Obtain Findings:**
* Prior to 2010, FIA points were awarded only to the Top 5 (1950–59), Top 6 (1960–2002), or Top 8 (2003–09), creating severe target imbalance (23%–39% points rate) and shifting team strategic incentives.
* Since **2010**, FIA awards championship points to the **Top 10** finishers (`25-18-15-12-10-8-6-4-2-1`). Across **2010–2024** (**305 Grands Prix**, **6,436 driver-race entries**), `positionOrder <= 10` and `points > 0` agree with **0 discrepancies**, yielding a nearly balanced **47.39%** positive target rate.

---
### 3. Scrub — Real-World Formula 1 Data Anomalies & Domain Fixes

Raw motorsport telemetry and archival tables contain subtle data-quality traps that silently corrupt naive pipelines. Below we assemble the relational base table (`1995–2024`, using 1995–2009 *only* to warm-start past career and circuit counts) and apply four domain fixes directly:

1. **Ergast Null Tokens (`\N`):** Decoded as `NaN` across all tables at ingestion time.
2. **Pit-Lane Starts Encoded as `grid == 0` (85 entries in 2010–2024):** In Ergast, drivers starting from the pit lane (or failing to take the grid) are stored with `grid = 0`. A naive `grid <= 10` rule falsely treats pit-lane starters as **pole position** (`0 <= 10`), depressing baseline accuracy to `76.03%`. Mapping `grid == 0` to back-of-grid (`n_entries + 1`) plus an explicit pre-race flag `is_pit_lane_start` lifts the baseline by **+0.89 percentage points** to **76.91%**.
3. **Constructor Rebrands Breaking Longitudinal Form Continuity:** Ergast assigns new `constructorId`s across team rebrands—and even **reverted Kick Sauber in 2024 back to ID 15 (2018 Sauber)** after 5 seasons as Alfa Romeo (ID 51)! Without lineage canonicalization (`CONSTRUCTOR_LINEAGE_MAP`), 2024 Round 1 Sauber rolling form would jump back to 2018 data, and AlphaTauri $\rightarrow$ RB or Force India $\rightarrow$ Racing Point $\rightarrow$ Aston Martin would reset to cold-start histories.
4. **Missing Qualifying Records (24 rows) & Missing Q1 Times (86 rows):** Occur when a driver crashes in practice or is excluded from qualifying and starts at the back. `qualy_pos` falls back to scrubbed `grid_clean`, while missing `qualy_gap_to_pole_pct` remains `NaN` for **strictly within-fold median imputation** inside scikit-learn pipelines (zero global imputation leakage).

---

## Cell 5 (Code) — Relational Join, Domain Scrubbing & Season-by-Season Audit

> **Step-by-Step Explanation (Simple Version):**
> 1. **Two tiny helper functions:**
>    - `parse_lap_time_to_ms(value)`: Turns text lap times like `"1:26.572"` into numbers (milliseconds) so we can measure how fast a driver qualified.
>    - `classify_status(status_text)`: Groups race outcomes into 4 simple buckets (`"finished"`, `"incident_dnf"` for crashes, `"dns_dnq_dsq"` for non-starts/disqualifications, and `"mechanical_dnf"` for car breakdowns).
> 2. **Clean up each table before joining:**
>    - Picks only the useful columns from `races`, `circuits`, `drivers`, `constructors`, and `qualifying`.
>    - In `qualifying`, removes any duplicate `(raceId, driverId)` rows, converts `q1`/`q2`/`q3` to milliseconds, finds each driver's fastest lap (`best_q_ms`), and marks whether they reached Q3 (`reached_q3`).
> 3. **Merge everything into one table (`base_df`):**
>    - Starts from `results` (one row per driver per race) and attaches race info, circuit info, driver info, constructor info, finish status, and qualifying results.
>    - Keeps races from **1995 onward** (so 2010 has past history to warm-start rolling averages) and sorts everything in strict chronological order.
> 4. **Fix F1 data bugs:**
>    - **Team rebrands (`constructor_lineage`):** Links renamed teams together (e.g., *Sauber ↔ Alfa Romeo ↔ Kick Sauber*) so their past form doesn't reset to zero.
>    - **Pit-lane starts (`grid == 0`):** Moves `grid == 0` to the back of the grid (`n_entries + 1`) in `grid_clean` and flags it with `is_pit_lane_start`, so the model doesn't mistake pit-lane starters for pole position.
>    - **Target & outcome columns:** Creates `top10` (`1` if `positionOrder <= 10`, else `0`), `modern_points_equiv` (unified 25-18-...-1 points), `positions_gained`, and DNF flags (used only from *past* races, never the current race).
> 5. **Check the 2010–2024 numbers:**
>    - Filters to `year >= 2010` (`mod_base`), prints how fixing `grid == 0` lifts `grid <= 10` baseline accuracy from **76.03% to 76.91% (+0.89 pp)**, and displays the season-by-season summary table (`season_df`).

```python
# Small, readable domain parsing helpers
def parse_lap_time_to_ms(value):
    """Convert an Ergast qualifying lap string ('1:26.572' or '58.312') into milliseconds."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    # Guard against empty strings or unparsed '\N' tokens
    if not text or text == "\\N":
        return np.nan
    # Standard 'minutes:seconds.ms' format (most circuits)
    if ":" in text:
        mins, secs = text.split(":", maxsplit=1)
        return (int(mins) * 60.0 + float(secs)) * 1000.0
    # Sub-minute lap format (e.g., Sakhir Outer / Austria short laps)
    return float(text) * 1000.0


def classify_status(status_text):
    """Group Ergast finish status into finished / incident_dnf / dns_dnq_dsq / mechanical_dnf.

    Note: NEVER used as a target-race feature; used only for shifted historical reliability
    (Group B / Group C) and post-hoc error decomposition in Follow-up #2.
    """
    if pd.isna(status_text):
        return "other"
    s = str(status_text).strip()
    # Classified finishers include cars completing the race on the lead lap or lapped (+N Laps)
    if s == "Finished" or (s.startswith("+") and (s.endswith("Lap") or s.endswith("Laps"))):
        return "finished"
    if s in INCIDENT_STATUSES:
        return "incident_dnf"
    if s in DNS_DNQ_DSQ_STATUSES:
        return "dns_dnq_dsq"
    # Remaining retirements (Engine, Gearbox, Brakes, Hydraulics, Electrical, etc.)
    return "mechanical_dnf"


# 1) Prepare clean lookup tables and deduplicated qualifying data
races = tables["races"][["raceId", "year", "round", "circuitId", "name", "date"]].rename(
    columns={"name": "race_name"}  # Avoid column name collision with circuit/driver/constructor `name`
)
races["date"] = pd.to_datetime(races["date"])

circuits = tables["circuits"][
    ["circuitId", "circuitRef", "name", "location", "country", "lat", "lng", "alt"]
].rename(columns={"name": "circuit_name"})

drivers = tables["drivers"][
    ["driverId", "driverRef", "code", "forename", "surname", "dob", "nationality"]
].rename(columns={"nationality": "driver_nationality"})
drivers["driver_name"] = drivers["forename"] + " " + drivers["surname"]

constructors = tables["constructors"][
    ["constructorId", "constructorRef", "name", "nationality"]
].rename(columns={"name": "constructor_name", "nationality": "constructor_nationality"})

# Extract Saturday qualifying ranks and lap times; deduplicate any rare duplicate (raceId, driverId) entries
quali = tables["qualifying"][["raceId", "driverId", "position", "q1", "q2", "q3"]].rename(
    columns={"position": "qualy_pos_raw"}
)
quali = quali.sort_values("qualy_pos_raw").drop_duplicates(subset=["raceId", "driverId"], keep="first")
for col in ("q1", "q2", "q3"):
    quali[f"{col}_ms"] = quali[col].map(parse_lap_time_to_ms)
# Driver's fastest overall qualifying lap across Q1/Q2/Q3 (NaN if no qualifying time set)
quali["best_q_ms"] = quali[["q1_ms", "q2_ms", "q3_ms"]].min(axis=1)
# Binary flag indicating whether the driver set a time in the Q3 top-10 shootout
quali["reached_q3"] = quali["q3_ms"].notna().astype(int)

# 2) Relational join starting from results (retain 1995+ strictly to warm-start past history for 2010)
base_df = (
    tables["results"][
        ["resultId", "raceId", "driverId", "constructorId", "grid",
         "position", "positionText", "positionOrder", "points", "laps", "statusId"]
    ]
    .merge(races, on="raceId", how="inner")
    .merge(circuits, on="circuitId", how="left")
    .merge(drivers, on="driverId", how="left")
    .merge(constructors, on="constructorId", how="left")
    .merge(tables["status"][["statusId", "status"]], on="statusId", how="left")
    .merge(quali[["raceId", "driverId", "qualy_pos_raw", "best_q_ms", "reached_q3"]],
           on=["raceId", "driverId"], how="left")
)
# Sort strictly chronologically so all subsequent rolling and cumulative features move forward in time
base_df = (
    base_df[base_df["year"] >= 1995]
    .sort_values(["year", "round", "date", "raceId", "positionOrder", "resultId"])
    .reset_index(drop=True)
)

# 3) Apply domain scrubbing fixes
# Fix A — Canonical constructor lineages across team rebrands (e.g., Sauber <-> Alfa Romeo <-> Kick Sauber)
base_df["constructor_lineage"] = [
    CONSTRUCTOR_LINEAGE_MAP.get(int(cid), f"team_{cref}")
    for cid, cref in zip(base_df["constructorId"], base_df["constructorRef"])
]
# Pre-race entry count for each Grand Prix (varies from 18 to 24 across 2010-2024)
base_df["n_entries"] = base_df.groupby("raceId")["driverId"].transform("count").astype(int)
# Pre-race schedule flag indicating whether the weekend includes a Saturday Sprint race
base_df["is_sprint_weekend"] = base_df["raceId"].isin(set(tables["sprint_results"]["raceId"].unique())).astype(int)

# Fix B — Pit-lane start fix: Ergast codes pit-lane / DNS entries as grid == 0;
# remap them strictly behind the last normal grid slot (n_entries + 1) and add a binary indicator
base_df["is_pit_lane_start"] = (base_df["grid"] == 0).astype(int)
base_df["grid_clean"] = np.where(base_df["grid"] == 0, base_df["n_entries"] + 1, base_df["grid"]).astype(float)

# Target & historical outcome helpers (strictly segregated; only shifted past values enter features)
base_df["top10"] = (base_df["positionOrder"] <= 10).astype(int)  # Primary binary target (1 = Top-10 points finish)
# Unified 25-18-15-...-1 points scale so 1995-2009 warm-start points match modern 2010+ scale
base_df["modern_points_equiv"] = base_df["positionOrder"].map(MODERN_POINTS_MAP).fillna(0.0).astype(float)
# Net positions gained from scrubbed grid to finish (positive = gained places; negative = lost places)
base_df["positions_gained"] = base_df["grid_clean"] - base_df["positionOrder"].astype(float)
base_df["status_category"] = base_df["status"].map(classify_status)
base_df["is_dnf"] = (base_df["status_category"] != "finished").astype(int)
base_df["is_mech_dnf"] = (base_df["status_category"] == "mechanical_dnf").astype(int)
base_df["is_incident_dnf"] = (base_df["status_category"] == "incident_dnf").astype(int)

# 4) Inspect scrubbing diagnostics on the 2010-2024 modeling period
mod_base = base_df[base_df["year"] >= 2010]
raw_acc = ((mod_base["grid"] <= 10) == mod_base["top10"]).mean()              # Naive raw rule treats grid=0 as pole!
clean_acc = ((mod_base["grid_clean"] <= 10) == mod_base["top10"]).mean()     # Scrubbed rule places grid=0 at back
pit_top10 = int(mod_base.loc[mod_base["is_pit_lane_start"] == 1, "top10"].sum())
discrepancies = int(((mod_base["positionOrder"] <= 10) != (mod_base["points"] > 0)).sum())

print("=== Scrubbing Audit Summary (2010-2024) ===")
print(f"Modeling rows / races              : {len(mod_base):,} entries across {mod_base['raceId'].nunique()} Grands Prix")
print(f"Unique drivers / circuits          : {mod_base['driverId'].nunique()} drivers, {mod_base['circuitId'].nunique()} circuits")
print(f"Constructors raw -> lineages       : {mod_base['constructorId'].nunique()} raw IDs -> {mod_base['constructor_lineage'].nunique()} canonical lineages")
print(f"Target positive rate (top10)       : {mod_base['top10'].mean()*100:.2f}% (discrepancies vs points>0: {discrepancies})")
print(f"Pit-lane/grid==0 entries           : {int(mod_base['is_pit_lane_start'].sum())} (of which {pit_top10} recovered to Top-10)")
print(f"Missing qualifying rows / Q1 times : {int(mod_base['qualy_pos_raw'].isna().sum())} rows / {int(mod_base['best_q_ms'].isna().sum())} lap times")
print(f"Naive raw grid <= 10 accuracy      : {raw_acc*100:.2f}%")
print(f"Scrubbed grid_clean <= 10 accuracy : {clean_acc*100:.2f}% (+{(clean_acc - raw_acc)*100:.2f} pp)")

# Build season-by-season summary table (2010-2024) for inspection and Visual Story 1
season_rows = []
for yr, grp in mod_base.groupby("year"):
    season_rows.append({
        "year": int(yr),
        "races": int(grp["raceId"].nunique()),
        "entries": int(len(grp)),
        "mean_field_size": round(len(grp) / grp["raceId"].nunique(), 1),
        "top10_rate": round(grp["top10"].mean() * 100, 1),
        "dnf_rate": round(grp["is_dnf"].mean() * 100, 1),
        "pit_lane_starts": int(grp["is_pit_lane_start"].sum()),
        "grid10_clean_acc": round(((grp["grid_clean"] <= 10) == grp["top10"]).mean() * 100, 2),
    })

season_df = pd.DataFrame(season_rows)
# Label each season's role in the strict temporal evaluation design
season_df["temporal_split"] = np.where(
    season_df["year"] <= 2016,
    "Train Core",
    np.where(season_df["year"] <= TRAIN_END_YEAR, "Train / Expanding CV Val", "Held-Out Test (Ground-Effect)"),
)
display(season_df)
```

**Observed Outputs (Cell 5):**
```text
=== Scrubbing Audit Summary (2010-2024) ===
Modeling rows / races              : 6,436 entries across 305 Grands Prix
Unique drivers / circuits          : 80 drivers, 35 circuits
Constructors raw -> lineages       : 23 raw IDs -> 13 canonical lineages
Target positive rate (top10)       : 47.39% (discrepancies vs points>0: 0)
Pit-lane/grid==0 entries           : 85 (of which 14 recovered to Top-10)
Missing qualifying rows / Q1 times : 24 rows / 86 lap times
Naive raw grid <= 10 accuracy      : 76.03%
Scrubbed grid_clean <= 10 accuracy : 76.91% (+0.89 pp)
```

| year | races | entries | mean_field_size | top10_rate | dnf_rate | pit_lane_starts | grid10_clean_acc | temporal_split |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 2010 | 19 | 456 | 24.0 | 41.7 | 25.9 | 0 | 77.19 | Train Core |
| 2011 | 19 | 456 | 24.0 | 41.7 | 18.0 | 3 | 78.95 | Train Core |
| 2012 | 20 | 480 | 24.0 | 41.7 | 19.0 | 3 | 73.33 | Train Core |
| 2013 | 19 | 418 | 22.0 | 45.5 | 15.3 | 0 | 81.34 | Train Core |
| 2014 | 19 | 407 | 21.4 | 46.7 | 21.1 | 0 | 77.40 | Train Core |
| 2015 | 19 | 378 | 19.9 | 50.3 | 21.4 | 3 | 75.13 | Train Core |
| 2016 | 21 | 462 | 22.0 | 45.5 | 18.2 | 4 | 82.03 | Train Core |
| 2017 | 20 | 400 | 20.0 | 50.0 | 23.8 | 2 | 74.75 | Train / Expanding CV Val |
| 2018 | 21 | 420 | 20.0 | 50.0 | 20.2 | 1 | 74.29 | Train / Expanding CV Val |
| 2019 | 21 | 420 | 20.0 | 50.0 | 14.3 | 12 | 74.29 | Train / Expanding CV Val |
| 2020 | 17 | 340 | 20.0 | 50.0 | 16.8 | 5 | 74.71 | Train / Expanding CV Val |
| 2021 | 22 | 440 | 20.0 | 50.0 | 13.4 | 12 | 77.95 | Train / Expanding CV Val |
| 2022 | 22 | 440 | 20.0 | 50.0 | 16.8 | 11 | 73.18 | Held-Out Test (Ground-Effect) |
| 2023 | 22 | 440 | 20.0 | 50.0 | 15.0 | 18 | 73.86 | Held-Out Test (Ground-Effect) |
| 2024 | 24 | 479 | 20.0 | 50.1 | 11.3 | 11 | 83.72 | Held-Out Test (Ground-Effect) |

---

## Cell 6 (Markdown) — Section 4: Leakage-Free Temporal Feature Engineering

---
### 4. Leakage-Free Temporal Feature Engineering (3 Factor Groups)

We engineer **26 strictly pre-race features** partitioned cleanly into three mutually exclusive factor groups:

* **Group A — Qualifying & Grid Context (8 features):** `grid_clean`, `grid_pct`, `is_pit_lane_start`, `qualy_pos`, `grid_penalty_drop` ($\max(0, \text{grid\_clean} - \text{qualy\_pos})$, isolating grid penalties without exact algebraic rank deficiency), `reached_q3`, `qualy_gap_to_pole_pct` (scale-invariant qualifying deficit), and `qualy_delta_teammate_pct` (pure Saturday driver-vs-car delta).
* **Group B — Rolling Constructor & Driver Momentum (11 features):** All constructor streams are first aggregated to the **`(constructor_lineage, raceId)` race level** and shifted strictly by 1 race (`shift(1)`) before rolling over $W \in \{3, 5, 10\}$ prior races so **neither car can see its teammate's outcome from the same race**. Points use the unified modern `25-18-...-1` scale (`modern_points_equiv`). Rates use **Empirical Bayes / MAP smoothing** $(\sum y + m \cdot p_0)/(n + m)$ with fixed domain priors.
* **Group C — Historical Track & Circuit Characteristics (7 features):** Physical altitude (`circuit_alt_log`) plus strictly prior-race circuit dynamics (`circuit_hist_grid_corr` measuring overtaking difficulty, `circuit_hist_attrition_rate`, `circuit_hist_top10_retention`) and Empirical-Bayes-shrunk prior driver/constructor circuit affinity (`drv_circuit_hist_top10_rate`, `drv_circuit_prior_starts`, `const_circuit_hist_top10_rate`).

---

## Cell 7 (Code) — Feature Engineering: Group A (8) & Group B (11)

> **Detailed Explanation:**  
> - **Why `grid_penalty_drop = max(0, grid_clean - qualy_pos)`?** If we used raw `grid_clean - qualy_pos`, it would create exact linear collinearity (`grid_clean - qualy_pos` = exact difference of two features already in Group A). Taking $\max(0, \cdot)$ non-linearly isolates grid-drop penalties (engine/gearbox changes, sprint drops) while avoiding exact rank deficiency for linear models.
> - **Why `qualy_gap_to_pole_pct` is winsorized to `[0, 12]` and left `NaN` when missing:** Percentage gap to pole makes a 65-second Austria lap comparable to a 105-second Spa lap; clipping at `12%` dampens extreme wet/red-flag qualifying anomalies; keeping the 86 missing values as `NaN` ensures `SimpleImputer(strategy="median")` in Follow-up #2 computes medians strictly inside each CV training fold.
> - **Why `qualy_delta_teammate_pct` subtracts the *other* car's gap:** Formula `(team_sum - own_gap) / (team_cnt - 1)` computes the teammate's exact qualifying pace without including the driver's own lap, isolating pure driver Saturday execution relative to car potential.
> - **Why Group B aggregates constructors to `(constructor_lineage, raceId)` BEFORE `shift(1)`:** Because two drivers share a constructor in race $t$, a naive row-level `.shift(1)` on the driver-race table would allow Car #2 in race $t$ to see Car #1's outcome from the *exact same* race $t$! Aggregating to one row per `(constructor_lineage, raceId)` first guarantees zero same-race teammate leakage.
> - **Empirical Bayes / MAP Smoothing:** Early in a team's or driver's history ($n$ small), raw binary rates (`0/1` or `1/1`) are noisy extremes. Shrinking toward a neutral prior $p_0$ with pseudo-count $m$ via $\frac{\sum y + m \cdot p_0}{n + m}$ smoothly stabilizes early rounds without ever peeking at dataset-wide statistics (`p_0 = 0.50` for Top-10 rate, `0.10` for constructor mechanical DNF, `0.15` for driver DNF).
> - **Why `drv_career_starts_log` uses all 1950+ results:** Drivers active in 2010 (e.g., Rubens Barrichello, Michael Schumacher, Jenson Button, Fernando Alonso) started many races before 1995/2010; merging against the complete `results` + `races` tables computes exact prior career starts via `cumcount()`.

```python
df = base_df.copy()

# ==============================================================================
# GROUP A — Qualifying & Grid Context (8 features, 100% Saturday / pre-race)
# Note: `grid_clean` and `is_pit_lane_start` were already created in Cell 5.
# ==============================================================================
# GROUP A — Qualifying & Grid Context (8 features, 100% Saturday / pre-race)
# Note: Features [A1/8] `grid_clean` and [A2/8] `is_pit_lane_start` were already
# created in Cell 5:
#   - [A1/8] `grid_clean`:
#     WHAT: Driver's actual starting grid position (1 = pole, ..., n_entries + 1 = pit lane).
#     HOW: Maps raw grid == 0 -> n_entries + 1; keeps grid >= 1 unchanged.
#     WHY: Prevents pit-lane starters from being falsely treated as pole position.
#   - [A2/8] `is_pit_lane_start`:
#     WHAT: Binary 0/1 flag indicating whether the driver started from the pit lane.
#     HOW: (grid == 0).astype(int).
#     WHY: Starting from pit lane carries distinct Lap-1 traffic and strategy risk.
# ==============================================================================

# [A3/8] `grid_pct`:
# WHAT: Normalized starting grid position from 0.0 (pole) to ~1.0 (back of grid).
# HOW: (grid_clean - 1) / (n_entries - 1).
# WHY: Makes starting P10 on a 20-car grid comparable to P10 on a 24-car grid (2010-2012).
df["grid_pct"] = (df["grid_clean"] - 1.0) / np.maximum(df["n_entries"] - 1.0, 1.0)

# [A4/8] `qualy_pos`:
# WHAT: Driver's Saturday qualifying classification rank (1 = fastest in qualifying).
# HOW: Raw Saturday qualifying rank, falling back to grid_clean for the 24 missing rows.
# WHY: Captures true one-lap car+driver pace before Sunday grid penalties are applied.
df["qualy_pos"] = df["qualy_pos_raw"].fillna(df["grid_clean"]).astype(float)

# [A5/8] `grid_penalty_drop`:
# WHAT: Number of grid places lost between Saturday qualifying and Sunday's starting grid.
# HOW: max(0, grid_clean - qualy_pos).
# WHY: Isolates engine/gearbox/sprint penalties without creating exact linear collinearity
# (rank deficiency) with grid_clean and qualy_pos.
df["grid_penalty_drop"] = np.maximum(0.0, df["grid_clean"] - df["qualy_pos"])

# [A6/8] `reached_q3`:
# WHAT: Binary 0/1 indicator of whether the driver reached the Q3 top-10 qualifying shootout.
# HOW: 1 if Q3 lap time is present, else 0.
# WHY: Making Q3 separates genuine front-running pace from Q1/Q2 eliminations.
df["reached_q3"] = df["reached_q3"].fillna(0).astype(float)

# [A7/8] `qualy_gap_to_pole_pct`:
# WHAT: Percentage lap-time deficit behind Saturday's pole-sitter (0.0% = pole).
# HOW: (best_q_ms - pole_ms) / pole_ms * 100, clipped to [0, 12]%.
# WHY: Percentage deficit is scale-invariant across short (65s) and long (105s) tracks;
# NaNs (86 missing times) are kept for strictly within-fold median imputation in CV.
pole_ms = df.groupby("raceId")["best_q_ms"].transform("min")
df["qualy_gap_to_pole_pct"] = ((df["best_q_ms"] - pole_ms) / pole_ms * 100.0).clip(0.0, 12.0)

# [A8/8] `qualy_delta_teammate_pct`:
# WHAT: Qualifying pace difference (%) vs. the driver's teammate in the exact same car (negative = faster).
# HOW: Driver's qualy_gap_to_pole_pct minus teammate's mean gap, clipped to [-5, 5]% (0.0 if single-car/missing).
# WHY: Cancels out car performance to measure pure Saturday driver execution vs. identical machinery.
team_grp = df.groupby(["raceId", "constructorId"])["qualy_gap_to_pole_pct"]
team_sum = team_grp.transform("sum")
team_cnt = team_grp.transform("count")
has_teammate = (team_cnt >= 2) & df["qualy_gap_to_pole_pct"].notna()
teammate_mean = np.where(
    has_teammate,
    (team_sum - df["qualy_gap_to_pole_pct"]) / np.maximum(team_cnt - 1, 1),
    np.nan,
)
df["qualy_delta_teammate_pct"] = (df["qualy_gap_to_pole_pct"] - teammate_mean).clip(-5.0, 5.0).fillna(0.0)


# ==============================================================================
# GROUP B — Rolling Constructor & Driver Momentum (11 features, strictly prior)
# ==============================================================================

# 1) Aggregate constructor metrics to ONE ROW per (constructor_lineage, raceId) BEFORE shifting
#    so neither teammate in race t can ever observe the other teammate's race-t finish!
const_race = (
    df.groupby(["constructor_lineage", "year", "round", "raceId"], as_index=False)
    .agg(
        team_entries=("driverId", "count"),             # Cars entered by team in that Grand Prix (usually 2)
        team_top10_sum=("top10", "sum"),                # Total Top-10 finishes scored by the team in that GP
        team_pts_mean=("modern_points_equiv", "mean"),  # Average modern points per car in that GP
        team_pos_mean=("positionOrder", "mean"),        # Average finish position across the team's cars
        team_mech_dnf_sum=("is_mech_dnf", "sum"),       # Count of mechanical DNFs suffered by the team
    )
    .sort_values(["constructor_lineage", "year", "round", "raceId"])
    .reset_index(drop=True)
)
gc = const_race.groupby("constructor_lineage", sort=False)

# [B1/11] `const_roll5_top10_rate`:
# WHAT: Team's share of cars finishing in the Top-10 over its last 5 Grands Prix.
# HOW: Rolling 5-race sum of team Top-10s / entries (shifted by 1), smoothed with prior p0=0.50 (m=2).
# WHY: Measures recent team reliability + points-scoring consistency without extreme 0/1 swings early on.
r5_top10 = gc["team_top10_sum"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum()).fillna(0.0)
r5_entries = gc["team_entries"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum()).fillna(0.0)
const_race["const_roll5_top10_rate"] = (r5_top10 + 2.0 * 0.50) / (r5_entries + 2.0)

# [B2/11] `const_roll5_pts_per_car`:
# WHAT: Team's average modern points scored per car over its last 5 Grands Prix.
# HOW: Rolling 5-race mean of modern_points_equiv per car (shifted by 1).
# WHY: Captures recent car pace weighted toward podium/front-running finishes (25-18-15... scale).
const_race["const_roll5_pts_per_car"] = gc["team_pts_mean"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())

# [B3/11] `const_roll10_avg_pos`:
# WHAT: Team's average finishing position across both cars over its last 10 Grands Prix.
# HOW: Rolling 10-race mean of team_pos_mean (shifted by 1).
# WHY: Longer-horizon baseline of car competitiveness that dampens single-race DNF noise.
# [B4/11] `const_momentum_delta`:
# WHAT: Recent points trend comparing the last 3 races against the last 10 races (positive = improving).
# HOW: 3-race rolling pts/car minus 10-race rolling pts/car (shifted by 1).
# WHY: Detects whether a team is currently improving (recent upgrades) or fading relative to its 10-race trend.
r3_pts = gc["team_pts_mean"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
r10_pts = gc["team_pts_mean"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
const_race["const_roll10_avg_pos"] = gc["team_pos_mean"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
const_race["const_momentum_delta"] = (r3_pts - r10_pts).fillna(0.0)

# [B5/11] `const_roll10_mech_dnf_rate`:
# WHAT: Team's mechanical retirement rate per car entry over its last 10 Grands Prix.
# HOW: Rolling 10-race mechanical DNF rate (shifted by 1), smoothed with prior p0=0.10 (m=2).
# WHY: Captures car unreliability risk (power-unit/gearbox/brake fragility) entering the weekend.
r10_mech = gc["team_mech_dnf_sum"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
r10_entries = gc["team_entries"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
const_race["const_roll10_mech_dnf_rate"] = (r10_mech + 2.0 * 0.10) / (r10_entries + 2.0)

# [B6/11] `const_season_pts_per_race`:
# WHAT: Team's average points per car so far in the current season before this round.
# HOW: Expanding mean of team pts/car within the current season (shifted by 1), falling back to const_roll5_pts_per_car at Round 1.
# WHY: Reflects current-year regulation car strength once the season is underway.
gs = const_race.groupby(["constructor_lineage", "year"], sort=False)
const_race["const_season_pts_per_race"] = (
    gs["team_pts_mean"].transform(lambda s: s.shift(1).expanding().mean())
    .fillna(const_race["const_roll5_pts_per_car"])
)

# Merge strictly past race-level constructor features back onto driver-race entries
df = df.merge(
    const_race[[
        "constructor_lineage", "raceId", "const_roll5_top10_rate", "const_roll5_pts_per_car",
        "const_roll10_avg_pos", "const_momentum_delta", "const_roll10_mech_dnf_rate", "const_season_pts_per_race",
    ]],
    on=["constructor_lineage", "raceId"],
    how="left",
)

# 2) Driver-level rolling form (one row per driver-race, sorted chronologically, shifted strictly by 1)
df = df.sort_values(["driverId", "year", "round", "raceId"]).reset_index(drop=True)
gd = df.groupby("driverId", sort=False)

# [B7/11] `drv_roll5_top10_rate`:
# WHAT: Driver's personal Top-10 finish rate over their last 5 starts.
# HOW: Driver's rolling 5-race Top-10 rate (shifted by 1), smoothed with prior p0=0.50 (m=2).
# WHY: Captures driver's own recent points-scoring streak independent of car changes.
d_r5_top10 = gd["top10"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum()).fillna(0.0)
d_r5_cnt = gd["top10"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).count()).fillna(0.0)
df["drv_roll5_top10_rate"] = (d_r5_top10 + 2.0 * 0.50) / (d_r5_cnt + 2.0)

# [B8/11] `drv_roll5_avg_pos`:
# WHAT: Driver's average finishing position over their last 5 starts.
# HOW: Driver's rolling 5-race mean finishing position (shifted by 1).
# WHY: Smoothly summarizes recent Sunday race results (NaN on career debut -> imputed inside CV).
df["drv_roll5_avg_pos"] = gd["positionOrder"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())

# [B9/11] `drv_roll5_pos_gained`:
# WHAT: Average net positions gained (or lost) from grid to finish over the driver's last 5 starts.
# HOW: Driver's rolling 5-race mean (grid_clean - positionOrder), shifted by 1.
# WHY: Measures Sunday racecraft/overtaking ability vs. Saturday qualifying.
df["drv_roll5_pos_gained"] = gd["positions_gained"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean()).fillna(0.0)

# [B10/11] `drv_roll10_dnf_rate`:
# WHAT: Driver's overall retirement (DNF) rate over their last 10 starts.
# HOW: Driver's rolling 10-race overall DNF rate (shifted by 1), smoothed with prior p0=0.15 (m=2).
# WHY: Captures recent retirement propensity (both crashes and car failures).
d_r10_dnf = gd["is_dnf"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
d_r10_cnt = gd["is_dnf"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).count()).fillna(0.0)
df["drv_roll10_dnf_rate"] = (d_r10_dnf + 2.0 * 0.15) / (d_r10_cnt + 2.0)

# [B11/11] `drv_career_starts_log`:
# WHAT: Log-transformed count of F1 races the driver has started prior to this race.
# HOW: log(1 + prior career starts across the full 1950+ Ergast archive).
# WHY: Separates rookies (higher mistake/DNF risk) from seasoned veterans with diminishing returns at high counts.
all_starts = (
    tables["results"][["raceId", "driverId"]]
    .merge(tables["races"][["raceId", "year", "round"]], on="raceId", how="inner")
    .drop_duplicates(subset=["raceId", "driverId"])
    .sort_values(["driverId", "year", "round", "raceId"])
)
all_starts["_prior_career_starts"] = all_starts.groupby("driverId").cumcount()
df = df.merge(all_starts[["raceId", "driverId", "_prior_career_starts"]], on=["raceId", "driverId"], how="left")
df["drv_career_starts_log"] = np.log1p(df["_prior_career_starts"].fillna(0.0).astype(float))
df = df.drop(columns=["_prior_career_starts"])

print("Computed Group A (8 features) and Group B (11 features).")
```

**Observed Output (Cell 7):**
```text
Computed Group A (8 features) and Group B (11 features).
```

---

## Cell 8 (Code) — Feature Engineering: Group C (7), Dataset Export & Schema Table

> **Detailed Explanation:**  
> - **Group C (`C_track`, 7 features):**
>   1. `circuit_alt_log`: $\log(1 + \max(0, \text{alt}))$ captures physical elevation stress (cooling & turbo density, e.g., Mexico City at ~2,200 m).
>   2. `circuit_hist_grid_corr`: Expanding prior mean Spearman rank correlation between `grid_clean` and `positionOrder` at that circuit (higher correlation = harder to overtake, e.g., Monaco/Barcelona vs. Baku/Spa), shifted strictly by 1 race per `circuitId` and smoothed toward `p0 = 0.65` (`m = 2`).
>   3. `circuit_hist_attrition_rate`: Expanding prior race DNF rate at that circuit, smoothed toward `p0 = 0.18` (`m = 2`).
>   4. `circuit_hist_top10_retention`: Fraction of Top-10 starters (`grid_clean <= 10`) who actually finish Top-10 at that circuit in prior visits, smoothed toward `p0 = 0.75` (`m = 2`).
>   5. `drv_circuit_prior_starts` & `drv_circuit_hist_top10_rate`: Prior visits by that driver to that specific circuit (`cumcount()`) and Empirical-Bayes-shrunk prior Top-10 rate (`m = 3, p0 = 0.50`).
>   6. `const_circuit_hist_top10_rate`: Aggregated first to `(constructor_lineage, circuitId, raceId)` race level, then `shift(1).cumsum()` with Empirical Bayes smoothing (`m = 4, p0 = 0.50`) so teammate same-race outcomes never leak.
> - **Export & Compatibility:** Restricts rows to `year >= 2010`, tags `split` (`"train_dev"` for `2010–2021`, `"test"` for `2022–2024`), writes `f1_modeling_2010_2024.csv` and `.parquet`, updates `feature_metadata.json` cleanly, and displays missingness + Development-split summary statistics (`mean_dev`, `std_dev`) across all 26 features.

```python
# ==============================================================================
# GROUP C — Historical Track & Circuit Characteristics (7 features, strictly prior)
# ==============================================================================

# [C1/7] `circuit_alt_log`:
# WHAT: Log-transformed circuit elevation above sea level (in meters).
# HOW: log(1 + max(0, alt)).
# WHY: Captures physical elevation (e.g., Mexico City ~2,200m) which stresses engine cooling and turbo efficiency.
df["circuit_alt_log"] = np.log1p(np.clip(df["alt"].fillna(0.0).astype(float), 0.0, None))

# 2) Race-level circuit metrics aggregated per Grand Prix, then shifted by 1 race per circuitId:
#   - [C2/7] `circuit_hist_grid_corr`:
#     WHAT: Historical correlation between starting grid and finish order at this circuit.
#     HOW: Expanding prior Spearman corr(grid, finish), smoothed with prior 0.65 (m=2).
#     WHY: Measures overtaking difficulty (high at Monaco/Barcelona, lower at Baku/Spa).
#   - [C3/7] `circuit_hist_attrition_rate`:
#     WHAT: Historical average DNF/retirement rate per race at this circuit.
#     HOW: Expanding prior race DNF rate, smoothed with prior 0.18 (m=2).
#     WHY: Street/high-speed tracks with frequent safety cars/DNFs create more midfield upsets.
#   - [C4/7] `circuit_hist_top10_retention`:
#     WHAT: Historical fraction of Top-10 starters (P1-P10) who still finish Top-10 at this circuit.
#     HOW: Expanding prior share of P1-P10 starters finishing Top-10, smoothed with prior 0.75 (m=2).
#     WHY: Directly quantifies how "sticky" a Top-10 grid slot is at that specific circuit.
race_records = []
for (cid, yr, rnd, rid), grp in df.groupby(["circuitId", "year", "round", "raceId"], sort=True):
    g_vals, f_vals = grp["grid_clean"], grp["positionOrder"]
    # Compute within-race Spearman rank correlation safely (requires >= 5 cars & non-constant values)
    rho = spearmanr(g_vals, f_vals)[0] if (len(g_vals) >= 5 and g_vals.nunique() >= 2 and f_vals.nunique() >= 2) else np.nan
    top10_starters = grp[grp["grid_clean"] <= 10]
    race_records.append({
        "circuitId": cid,
        "year": yr,
        "round": rnd,
        "raceId": rid,
        "race_grid_corr": float(rho) if np.isfinite(rho) else np.nan,
        "race_dnf_rate": float(grp["is_dnf"].mean()),
        "race_top10_retention": float(top10_starters["top10"].mean()) if len(top10_starters) > 0 else np.nan,
    })

circ_race = pd.DataFrame(race_records).sort_values(["circuitId", "year", "round", "raceId"]).reset_index(drop=True)
g_circ = circ_race.groupby("circuitId", sort=False)

# Expanding strictly prior average with Empirical Bayes shrinkage (pseudo-count m=2 prior races)
for raw_col, feat_col, prior in [
    ("race_grid_corr", "circuit_hist_grid_corr", 0.65),
    ("race_dnf_rate", "circuit_hist_attrition_rate", 0.18),
    ("race_top10_retention", "circuit_hist_top10_retention", 0.75),
]:
    s_sum = g_circ[raw_col].transform(lambda s: s.shift(1).expanding().sum()).fillna(0.0)
    s_cnt = g_circ[raw_col].transform(lambda s: s.shift(1).expanding().count()).fillna(0.0)
    circ_race[feat_col] = (s_sum + 2.0 * prior) / (s_cnt + 2.0)

df = df.merge(
    circ_race[["circuitId", "raceId", "circuit_hist_grid_corr", "circuit_hist_attrition_rate", "circuit_hist_top10_retention"]],
    on=["circuitId", "raceId"],
    how="left",
)

# 3) Driver-at-circuit prior visits & Empirical-Bayes-shrunk Top-10 rate (m=3, p0=0.50)
df = df.sort_values(["driverId", "circuitId", "year", "round", "raceId"]).reset_index(drop=True)
g_dc = df.groupby(["driverId", "circuitId"], sort=False)
# [C5/7] `drv_circuit_prior_starts`:
# WHAT: Number of times the driver has previously raced at this exact circuit.
# HOW: cumcount() per (driverId, circuitId).
# WHY: Measures driver familiarity and experience at that specific track.
df["drv_circuit_prior_starts"] = g_dc.cumcount().astype(float)
# [C6/7] `drv_circuit_hist_top10_rate`:
# WHAT: Driver's historical Top-10 finish rate at this exact circuit prior to today's race.
# HOW: Shifted cumulative Top-10s at circuit, smoothed with prior p0=0.50 (m=3).
# WHY: Captures whether a driver historically excels or struggles at this specific circuit.
prior_dc_top10 = g_dc["top10"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
df["drv_circuit_hist_top10_rate"] = (prior_dc_top10 + 3.0 * 0.50) / (df["drv_circuit_prior_starts"] + 3.0)

# 4) [C7/7] `const_circuit_hist_top10_rate`:
# WHAT: Constructor's historical Top-10 finish rate at this exact circuit prior to today's race.
# HOW: Aggregated to (constructor_lineage, circuitId, raceId) first, then shift(1).cumsum() with prior p0=0.50 (m=4).
# WHY: Captures historical team-track affinity (e.g., high-downforce vs. low-drag tracks) without teammate leakage.
cc_race = (
    df.groupby(["constructor_lineage", "circuitId", "year", "round", "raceId"], as_index=False)
    .agg(cc_entries=("driverId", "count"), cc_top10_sum=("top10", "sum"))
    .sort_values(["constructor_lineage", "circuitId", "year", "round", "raceId"])
    .reset_index(drop=True)
)
g_cc = cc_race.groupby(["constructor_lineage", "circuitId"], sort=False)
prior_cc_entries = g_cc["cc_entries"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
prior_cc_top10 = g_cc["cc_top10_sum"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
cc_race["const_circuit_hist_top10_rate"] = (prior_cc_top10 + 4.0 * 0.50) / (prior_cc_entries + 4.0)

df = df.merge(
    cc_race[["constructor_lineage", "circuitId", "raceId", "const_circuit_hist_top10_rate"]],
    on=["constructor_lineage", "circuitId", "raceId"],
    how="left",
)


# ==============================================================================
# FINALIZE 2010-2024 MODELING DATASET & PERSIST HANDOFF ARTIFACTS
# ==============================================================================

# Drop the 1995-2009 warm-start window and sort deterministically by season, round, grid, driver
mod_df = (
    df[df["year"] >= 2010]
    .sort_values(["year", "round", "date", "raceId", "grid_clean", "driverId"])
    .reset_index(drop=True)
)
# Tag strict season-based temporal split (2010-2021 Development vs 2022-2024 Held-Out Test)
mod_df["split"] = np.where(mod_df["year"] <= TRAIN_END_YEAR, "train_dev", "test")

# Retain only vetted metadata columns, temporal split tag, and the 26 strictly pre-race features
keep_cols = list(dict.fromkeys(METADATA_COLUMNS + ["split"] + ALL_FEATURES))
mod_df = mod_df[keep_cols].copy()

# Persist processed dataset in both CSV (human-readable) and Parquet (fast typed handoff to Follow-up #2)
mod_df.to_csv(DATA_PROCESSED_DIR / "f1_modeling_2010_2024.csv", index=False)
mod_df.to_parquet(DATA_PROCESSED_DIR / "f1_modeling_2010_2024.parquet", index=False)

# Save feature schema & temporal split metadata cleanly (preserving existing metadata fields if present)
meta_path = DATA_PROCESSED_DIR / "feature_metadata.json"
existing_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
metadata = {
    "feature_groups": FEATURE_GROUPS,
    "all_features": ALL_FEATURES,
    "feature_labels": FEATURE_LABELS,
    "temporal_split": {
        "modeling_start_year": 2010,
        "train_end_year": TRAIN_END_YEAR,
        "test_start_year": TEST_START_YEAR,
        "cv_val_seasons": [2017, 2018, 2019, 2020, 2021],
    },
    "leakage_audit": existing_meta.get(
        "leakage_audit",
        {"status": "NOT_RUN", "future_mutation_max_abs_diff": None, "same_race_mutation_max_abs_diff": None},
    ),
}
meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

print(f"Saved modeling dataset: {mod_df.shape[0]:,} rows x {len(ALL_FEATURES)} features "
      f"(train_dev={(mod_df['split']=='train_dev').sum():,}, test={(mod_df['split']=='test').sum():,})")

# Inspect engineered feature schema & exact missingness (mean/std computed strictly on 2010-2021 Dev!)
schema_rows = [
    {
        "group": grp_name,
        "feature": col,
        "description": FEATURE_LABELS[col],
        "missing_total": int(mod_df[col].isna().sum()),
        "missing_pct": round(mod_df[col].isna().mean() * 100, 2),
        "mean_dev": round(float(mod_df.loc[mod_df["year"] <= TRAIN_END_YEAR, col].mean()), 3),
        "std_dev": round(float(mod_df.loc[mod_df["year"] <= TRAIN_END_YEAR, col].std()), 3),
    }
    for grp_name, cols in FEATURE_GROUPS.items()
    for col in cols
]
display(pd.DataFrame(schema_rows))
```

**Observed Outputs (Cell 8):**
```text
Saved modeling dataset: 6,436 rows x 26 features (train_dev=5,077, test=1,359)
```

| group | feature | description | missing_total | missing_pct | mean_dev | std_dev |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `A_qualifying` | `grid_clean` | Starting Grid Position (scrubbed) | 0 | 0.00 | 11.306 | 6.322 |
| `A_qualifying` | `grid_pct` | Normalized Grid Percentile | 0 | 0.00 | 0.501 | 0.304 |
| `A_qualifying` | `is_pit_lane_start` | Pit-Lane Start Indicator | 0 | 0.00 | 0.009 | 0.094 |
| `A_qualifying` | `qualy_pos` | Qualifying Rank | 0 | 0.00 | 11.278 | 6.296 |
| `A_qualifying` | `grid_penalty_drop` | Grid Penalty Drop (Places Lost) | 0 | 0.00 | 0.340 | 1.523 |
| `A_qualifying` | `reached_q3` | Reached Q3 Shootout | 0 | 0.00 | 0.449 | 0.497 |
| `A_qualifying` | `qualy_gap_to_pole_pct` | Qualifying Gap to Pole (%) | 86 | 1.34 | 2.464 | 2.142 |
| `A_qualifying` | `qualy_delta_teammate_pct` | Qualifying Gap vs Teammate (%) | 0 | 0.00 | 0.000 | 1.000 |
| `B_form` | `const_roll5_top10_rate` | Constructor Top-10 Rate (Last 5) | 0 | 0.00 | 0.473 | 0.274 |
| `B_form` | `const_roll5_pts_per_car` | Constructor Pts/Car (Last 5) | 8 | 0.12 | 4.719 | 5.325 |
| `B_form` | `const_roll10_avg_pos` | Constructor Avg Finish (Last 10) | 8 | 0.12 | 11.276 | 4.227 |
| `B_form` | `const_momentum_delta` | Constructor Momentum (3 vs 10 Races) | 0 | 0.00 | 0.001 | 1.747 |
| `B_form` | `const_roll10_mech_dnf_rate` | Constructor Mech. DNF Rate (Last 10) | 0 | 0.00 | 0.113 | 0.086 |
| `B_form` | `const_season_pts_per_race` | Constructor Season Pts/Race (Prior) | 8 | 0.12 | 4.720 | 5.359 |
| `B_form` | `drv_roll5_top10_rate` | Driver Top-10 Rate (Last 5) | 0 | 0.00 | 0.481 | 0.250 |
| `B_form` | `drv_roll5_avg_pos` | Driver Avg Finish (Last 5) | 55 | 0.85 | 11.224 | 4.659 |
| `B_form` | `drv_roll5_pos_gained` | Driver Avg Positions Gained (Last 5) | 0 | 0.00 | 0.041 | 2.686 |
| `B_form` | `drv_roll10_dnf_rate` | Driver DNF Rate (Last 10) | 0 | 0.00 | 0.184 | 0.119 |
| `B_form` | `drv_career_starts_log` | Log Driver Prior Career Starts | 0 | 0.00 | 4.113 | 1.200 |
| `C_track` | `circuit_alt_log` | Log Circuit Altitude (m) | 0 | 0.00 | 3.867 | 1.946 |
| `C_track` | `circuit_hist_grid_corr` | Circuit Grid-to-Finish Corr. (Prior) | 0 | 0.00 | 0.563 | 0.086 |
| `C_track` | `circuit_hist_attrition_rate` | Circuit Historical DNF Rate (Prior) | 0 | 0.00 | 0.273 | 0.083 |
| `C_track` | `circuit_hist_top10_retention` | Circuit P1-P10 Retention (Prior) | 0 | 0.00 | 0.715 | 0.050 |
| `C_track` | `drv_circuit_hist_top10_rate` | Driver Circuit Top-10 Rate (Prior) | 0 | 0.00 | 0.521 | 0.144 |
| `C_track` | `drv_circuit_prior_starts` | Driver Prior Starts at Circuit | 0 | 0.00 | 3.630 | 3.920 |
| `C_track` | `const_circuit_hist_top10_rate` | Constructor Circuit Top-10 Rate (Prior) | 0 | 0.00 | 0.505 | 0.168 |

---

## Cell 9 (Markdown) — Section 5: Explore

---
### 5. Explore — Exploratory Data Analysis & Statistical Hypothesis Preview

To preserve complete scientific discipline, **all exploratory feature-target statistics, univariate ROC-AUC rankings, mutual information scores, and VIF diagnostics are computed exclusively on the 2010–2021 Development split ($n=5{,}077$)**, keeping the 2022–2024 Ground-Effect Test set ($n=1{,}359$) untouched until Follow-up #2 evaluation.

---

## Cell 10 (Code) — Univariate Predictive Signal & Multicollinearity (Dev 2010–2021)

> **Detailed Explanation:**  
> This cell quantitatively previews our research hypothesis (**H1**) strictly on `train_dev` (`year <= 2021`):
> - **Median imputation strictly inside `train_dev`:** Fills the handful of missing `qualy_gap_to_pole_pct`, `const_roll*`, and `drv_roll5_avg_pos` values using `X_raw.median()` calculated *only* on `2010–2021`.
> - **Oriented Univariate ROC-AUC (`max(raw_auc, 1 - raw_auc)`):** Because features like `qualy_pos` or `grid_clean` are inversely associated with finishing Top-10 (smaller rank = better), taking `max(AUC, 1 - AUC)` measures pure discriminative strength in `[0.5, 1.0]` while tracking the sign in `direction` (`"+"` vs `"-"`).
> - **Mutual Information (`mutual_info_classif`):** Captures both linear and non-linear statistical dependence with `top10` in nats using fixed `random_state=42`.
> - **Variance Inflation Factor (`variance_inflation_factor`):** Standardizes features (`(X - mean) / std`) and measures how strongly each predictor is linearly explained by the remaining 25 predictors. High VIFs in Group A (`139.9` on `grid_clean`, `104.1` on `qualy_pos`) and Group B (`13.8–22.2` on rolling constructor metrics) directly motivate **L2 (Ridge)** and **L1 (Lasso)** regularization in Follow-up #2!

```python
# Filter strictly to Development seasons (2010-2021) so zero test-set peeking occurs
train_dev = mod_df[mod_df["year"] <= TRAIN_END_YEAR].copy()
y_dev = train_dev["top10"].values
X_raw = train_dev[ALL_FEATURES].copy()

# Impute the small fraction of missing values using strictly Development-split medians
X_imp = X_raw.fillna(X_raw.median())

# Non-linear dependence (Mutual Information in nats; fixed RANDOM_STATE for exact reproducibility)
mi_vals = mutual_info_classif(X_imp.values, y_dev, discrete_features=False, random_state=RANDOM_STATE)

# Standardize features to zero mean / unit variance for numerically stable VIF calculation
X_std = ((X_imp - X_imp.mean()) / X_imp.std().replace(0.0, 1.0)).values
vifs = [float(variance_inflation_factor(X_std, i)) for i in range(X_std.shape[1])]

# Lookup mapping each feature column -> its factor group ("A_qualifying", "B_form", or "C_track")
feat_to_group = {feat: grp for grp, cols in FEATURE_GROUPS.items() for feat in cols}

# Compute univariate ROC-AUC, direction, Mutual Information, Spearman correlation, and VIF per feature
univar_rows = []
for idx, feat in enumerate(ALL_FEATURES):
    vals = X_imp[feat].values
    raw_auc = float(roc_auc_score(y_dev, vals))
    rho, _ = spearmanr(vals, y_dev)
    univar_rows.append({
        "feature": feat,
        "label": FEATURE_LABELS[feat],
        "group": feat_to_group[feat],
        "univariate_auc": max(raw_auc, 1.0 - raw_auc),  # Oriented AUC in [0.5, 1.0] regardless of sign
        "direction": "+" if raw_auc >= 0.5 else "-",    # '+' = higher value increases P(Top-10); '-' = decreases
        "mutual_info_nats": float(mi_vals[idx]),
        "spearman_r": float(rho),
        "vif": vifs[idx],
    })

# Sort strongest-to-weakest by oriented ROC-AUC and persist CSV to reports/metrics/
univar_df = pd.DataFrame(univar_rows).sort_values("univariate_auc", ascending=False).reset_index(drop=True)
univar_df.to_csv(REPORTS_DIR / "metrics" / "followup1_univariate_stats.csv", index=False)

# Aggregate univariate signal and collinearity by Factor Group (A vs B vs C)
grp_summary_df = (
    univar_df.groupby("group")
    .agg(
        n_features=("feature", "count"),
        mean_auc=("univariate_auc", "mean"),
        max_auc=("univariate_auc", "max"),
        mean_mi=("mutual_info_nats", "mean"),
        max_mi=("mutual_info_nats", "max"),
        max_vif=("vif", "max"),
    )
    .reset_index()
)

print("=== Univariate Predictive Signal by Factor Group (Dev 2010-2021) ===")
display(grp_summary_df.round(4))

print("\nTop 15 Pre-Race Features Ranked by Oriented Univariate ROC-AUC (Dev 2010-2021):")
display(
    univar_df[["feature", "group", "univariate_auc", "direction", "mutual_info_nats", "spearman_r", "vif"]]
    .head(15)
    .round(4)
)
```

**Observed Outputs (Cell 10):**

*Univariate Predictive Signal by Factor Group (Dev 2010-2021):*

| group | n_features | mean_auc | max_auc | mean_mi | max_mi | max_vif |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_qualifying` | 8 | 0.7088 | 0.8419 | 0.1180 | 0.2003 | 139.9391 |
| `B_form` | 11 | 0.7277 | 0.8346 | 0.1282 | 0.1990 | 22.1835 |
| `C_track` | 7 | 0.5765 | 0.7044 | 0.0288 | 0.0846 | 8.3575 |

*Top 15 Pre-Race Features Ranked by Oriented Univariate ROC-AUC (Dev 2010-2021):*

| rank | feature | group | univariate_auc | direction | mutual_info_nats | spearman_r | vif |
| ---: | :--- | :--- | ---: | :---: | ---: | ---: | ---: |
| 0 | `qualy_pos` | `A_qualifying` | 0.8419 | `-` | 0.1983 | -0.5915 | 104.1167 |
| 1 | `grid_clean` | `A_qualifying` | 0.8362 | `-` | 0.2003 | -0.5816 | 139.9391 |
| 2 | `const_season_pts_per_race` | `B_form` | 0.8346 | `+` | 0.1990 | 0.5798 | 16.6875 |
| 3 | `const_roll10_avg_pos` | `B_form` | 0.8326 | `-` | 0.1916 | -0.5749 | 22.1835 |
| 4 | `const_roll5_pts_per_car` | `B_form` | 0.8326 | `+` | 0.1897 | 0.5764 | 19.5970 |
| 5 | `grid_pct` | `A_qualifying` | 0.8325 | `-` | 0.1869 | -0.5747 | 53.5484 |
| 6 | `const_roll5_top10_rate` | `B_form` | 0.8222 | `+` | 0.1870 | 0.5600 | 13.8209 |
| 7 | `qualy_gap_to_pole_pct` | `A_qualifying` | 0.8200 | `-` | 0.1702 | -0.5531 | 2.7596 |
| 8 | `drv_roll5_avg_pos` | `B_form` | 0.8109 | `-` | 0.1699 | -0.5374 | 16.3539 |
| 9 | `drv_roll5_top10_rate` | `B_form` | 0.8009 | `+` | 0.1546 | 0.5273 | 12.2554 |
| 10 | `reached_q3` | `A_qualifying` | 0.7592 | `+` | 0.1509 | 0.5200 | 3.8510 |
| 11 | `const_circuit_hist_top10_rate` | `C_track` | 0.7044 | `+` | 0.0846 | 0.3543 | 1.7976 |
| 12 | `drv_career_starts_log` | `B_form` | 0.6881 | `+` | 0.0755 | 0.3250 | 2.4968 |
| 13 | `drv_circuit_prior_starts` | `C_track` | 0.6612 | `+` | 0.0516 | 0.2816 | 2.4682 |
| 14 | `drv_circuit_hist_top10_rate` | `C_track` | 0.6494 | `+` | 0.0657 | 0.2631 | 1.4848 |

---

## Cell 11 (Markdown) — Visual Story 1

### Visual Story 1: Scoring Eras & Strict Season-Based Temporal Split
Restricting the dataset to **2010–2024** provides a uniform Top-10 points regime (**47.4%** balanced positive rate vs 23%–39% in earlier eras), while splitting chronologically isolates **2022–2024** as a true Ground-Effect out-of-regime test set.

---

## Cell 12 (Code) — Plot Visual Story 1 (Inline + Saved PNG)

> **Detailed Explanation:**  
> Directly plots two side-by-side panels from `eras_df` (Cell 3) and `season_df` (Cell 5):
> - **Panel A:** Grouped bar chart comparing actual FIA points-scoring shares vs. Top-10 rates across all four historical F1 eras, highlighting why `2010–2024` yields a clean, nearly 50/50 target (`47.4%`).
> - **Panel B:** Time-series across seasons `2010–2024` with shaded temporal split zones (`Core Train 2010–16`, `Expanding CV Val 2017–21`, `Held-Out Ground-Effect Test 2022–24`), overlaid with the scrubbed `grid <= 10` baseline accuracy, Top-10 target rate, and annual DNF attrition rate (showing 2024's record-low `11.3%` DNF rate).

```python
# Create 1x2 side-by-side figure with wider Panel B (1.0 : 1.45 width ratio)
fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.45]})

# --- Panel A: Historical scoring rules across F1 eras ---
ax = axes[0]
x = np.arange(len(eras_df))
width = 0.36
# Side-by-side bars: actual points scorers vs Top-10 finishers
bars1 = ax.bar(x - width / 2, eras_df["points_scoring_rate"], width, color=PALETTE["blue"], label="Actual Points-Scoring Rate (%)", alpha=0.9)
ax.bar(x + width / 2, eras_df["top10_rate"], width, color=PALETTE["sky"], label="Top-10 Finish Rate (%)", alpha=0.85)
ax.axhline(50, color=PALETTE["gray"], linestyle=":", linewidth=1.0, label="50% Balanced Target")

ax.set_xticks(x)
ax.set_xticklabels(["1950-59\n(Top 5)", "1960-02\n(Top 6)", "2003-09\n(Top 8)", "2010-24\n(Top 10)"], fontsize=9.5)
ax.set_ylabel("Share of Driver Entries (%)")
ax.set_ylim(0, 62)
ax.set_title("A. Scoring Rule Regimes Across F1 History")
# Annotate exact percentages on top of each points-scoring bar
for bar in bars1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# Highlight the selected 2010-2024 era in translucent green
ax.axvspan(2.55, 3.45, color=PALETTE["green"], alpha=0.10, zorder=0)
ax.text(3.0, 56.5, "Selected\nEra", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["green"])
ax.legend(loc="upper left", fontsize=8.5)

# --- Panel B: 2010-2024 season dynamics & strict temporal split boundaries ---
ax = axes[1]
years = season_df["year"].values
# Shade the three strictly chronological split regions
ax.axvspan(2009.5, 2016.5, color=PALETTE["sky"], alpha=0.10, label="Core Train Only (2010-16)")
ax.axvspan(2016.5, 2021.5, color=PALETTE["orange"], alpha=0.12, label="Expanding-Window CV Val (2017-21)")
ax.axvspan(2021.5, 2024.5, color=PALETTE["vermillion"], alpha=0.11, label="Held-Out Test: Ground-Effect Era (2022-24)")
ax.axvline(2021.5, color=PALETTE["vermillion"], linestyle="--", linewidth=1.6)  # Train/Test temporal boundary

# Plot annual baseline accuracy, target rate, and attrition (DNF) rate
ax.plot(years, season_df["grid10_clean_acc"], marker="o", linewidth=2.2, color=PALETTE["blue"], label="Scrubbed Baseline (grid <= 10) Acc (%)")
ax.plot(years, season_df["top10_rate"], marker="s", linewidth=1.8, linestyle="--", color=PALETTE["green"], label="Top-10 Target Rate (%)")
ax.plot(years, season_df["dnf_rate"], marker="^", linewidth=1.6, linestyle=":", color=PALETTE["purple"], label="Race DNF / Attrition Rate (%)")

ax.set_xticks(years)
ax.set_xticklabels([str(y)[2:] for y in years], fontsize=9)  # Compact 2-digit year ticks: 10..24
ax.set_xlabel("Season (20XX)")
ax.set_ylabel("Percentage (%)")
ax.set_ylim(5, 96)
ax.set_title("B. Season Dynamics & Strict Temporal Split (2010-2024)")
ax.text(2015.5, 90.0, "Development (n=5,077)", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["dark"])
ax.text(2023.0, 90.0, "Test (n=1,359)", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["vermillion"])
# Place shared legend cleanly below Panel B to avoid overlapping curves
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0, framealpha=0.95)

fig.tight_layout()
fig.subplots_adjust(bottom=0.24)  # Reserve bottom margin for the external legend
fig.savefig(FIGURES_F1_DIR / "fig01_scoring_eras_and_temporal_split.png")
plt.show()
```

**Observed Output (Cell 12):**

![Visual Story 1: Scoring Eras and Temporal Split](../reports/figures/followup1/fig01_scoring_eras_and_temporal_split.png)

---

## Cell 13 (Markdown) — Visual Story 2

### Visual Story 2: Grid Probability Curve, Pit-Lane Scrubbing & Midfield Failure Modes
Notice how the `grid <= 10` heuristic achieves **83.55%** outside the midfield, yet drops to **59.59%** inside the **P8–P13 midfield transition zone** (27.9% of all race entries). Moreover, Panel B proves that **Top-Tier teams starting P11+ still finish in the Top-10 55%–59% of the time**—directly violating the vertical `grid <= 10` decision rule!

---

## Cell 14 (Code) — Plot Visual Story 2 (Inline + Saved PNG)

> **Detailed Explanation:**  
> - **`wilson_ci(k, n, z=1.96)`:** Computes exact 95% Wilson score confidence intervals for binomial proportions ($k$ Top-10 finishes out of $n$ starts), which remains well-behaved even when $p$ is near 0% or 100% or when $n$ is small (such as pit-lane starts $n=45$).
> - **Midfield Breakdown:** Explicitly splits `train_dev` into `P8–P13` (`27.9%` of entries) vs. outside `P8–P13` (`72.1%`) to show *exactly where* the `grid <= 10` baseline loses accuracy (`83.55%` $\rightarrow$ `59.59%`).
> - **Panel A:** Plots empirical $P(\text{Top-10} \mid \text{Grid})$ from `P1` to `P20`, plus `Pit-Lane (grid=0)` plotted cleanly at the far right (`x=21.5`) in vermillion — visually proving why treating `grid == 0` as pole position is a severe error!
> - **Panel B:** Splits all `grid_clean > 10` starts into pre-race constructor form tertiles (`Top-Tier`, `Midfield`, `Backmarker` via 33rd/67th quantiles of `const_roll5_pts_per_car`) and compares regular P11+ qualifiers against grid-penalty drops (`grid_penalty_drop >= 3`), showing Top-Tier cars starting outside the Top-10 recover **55%–59%** of the time (above the 50% decision boundary!).

```python
def wilson_ci(k, n, z=1.96):
    """Compute 95% Wilson score interval (lo, hi) for k successes out of n trials."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# Quantify baseline accuracy outside vs inside the P8-P13 midfield transition zone (2010-2021 Dev)
midfield = train_dev[train_dev["grid_clean"].between(8, 13)]
outside_mid = train_dev[~train_dev["grid_clean"].between(8, 13)]
overall_acc = ((train_dev["grid_clean"] <= 10) == train_dev["top10"]).mean() * 100
out_acc = ((outside_mid["grid_clean"] <= 10) == outside_mid["top10"]).mean() * 100
mid_acc = ((midfield["grid_clean"] <= 10) == midfield["top10"]).mean() * 100

print(f"Baseline grid <= 10 overall accuracy (Dev 2010-21) : {overall_acc:.2f}%")
print(f"  -> Outside P8-P13 ({len(outside_mid)/len(train_dev)*100:.1f}% of grid)               : {out_acc:.2f}%")
print(f"  -> Inside P8-P13 Midfield Zone ({len(midfield)/len(train_dev)*100:.1f}% of grid)  : {mid_acc:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

# --- Panel A: Empirical P(Top-10 | Grid) for P1..P20 + Pit-Lane (grid=0) ---
ax = axes[0]
grid_records = []
for g in range(1, 21):
    sub = train_dev[(train_dev["is_pit_lane_start"] == 0) & (train_dev["grid"] == g)]
    lo, hi = wilson_ci(sub["top10"].sum(), len(sub))
    grid_records.append({"pos": g, "p": sub["top10"].mean(), "lo": lo, "hi": hi, "n": len(sub)})

pit = train_dev[train_dev["is_pit_lane_start"] == 1]
pit_lo, pit_hi = wilson_ci(pit["top10"].sum(), len(pit))
gdf = pd.DataFrame(grid_records)

# Shade the P8-P13 midfield transition zone and mark the vertical grid<=10 rule cutoff
ax.axvspan(7.5, 13.5, color=PALETTE["orange"], alpha=0.14, label="Midfield Transition Zone (P8-P13)")
ax.axvline(10.5, color=PALETTE["vermillion"], linestyle="--", linewidth=1.4, label="Heuristic Cutoff (grid <= 10)")
ax.axhline(50, color=PALETTE["gray"], linestyle=":", linewidth=1.0)

# Plot normal grid slots P1..P20 with asymmetric 95% Wilson error bars
ax.errorbar(
    gdf["pos"], gdf["p"] * 100,
    yerr=[(gdf["p"] - gdf["lo"]) * 100, (gdf["hi"] - gdf["p"]) * 100],
    fmt="o-", color=PALETTE["blue"], capsize=3, linewidth=2.0, markersize=5.5,
    label="Grid Start P(Top-10) +/- 95% CI",
)
# Plot scrubbed pit-lane starts separately on the right (x=21.5)
pit_p = pit["top10"].mean()
ax.errorbar(
    [21.5], [pit_p * 100],
    yerr=[[(pit_p - pit_lo) * 100], [(pit_hi - pit_p) * 100]],
    fmt="D", color=PALETTE["vermillion"], capsize=4, markersize=7.5,
    label=f"Pit-Lane Start (grid=0, n={len(pit)})",
)
ax.set_xticks(list(range(1, 21, 2)) + [10, 21.5])
ax.set_xticklabels([f"P{i}" for i in range(1, 21, 2)] + ["P10", "Pit\n(g=0)"], fontsize=8.5)
ax.set_xlabel("Starting Grid Position (2010-2021 Development Set)")
ax.set_ylabel("Empirical Top-10 Finish Rate (%)")
ax.set_ylim(-2, 102)
ax.set_title("A. Points Probability by Grid Slot & Pit-Lane Scrubbing")
ax.legend(loc="upper right", fontsize=8.2)

# --- Panel B: P11+ recovery rate by pre-race team form tier and grid penalties ---
ax = axes[1]
df_b = train_dev.copy()
# Stratify teams into tertiles strictly on pre-race rolling 5-race constructor pts/car
q33, q67 = df_b["const_roll5_pts_per_car"].quantile([0.33, 0.67])
df_b["team_tier"] = np.where(
    df_b["const_roll5_pts_per_car"] >= q67, "Top-Tier Team",
    np.where(df_b["const_roll5_pts_per_car"] >= q33, "Midfield Team", "Backmarker Team"),
)
outside = df_b[df_b["grid_clean"] > 10].copy()
outside["scenario"] = np.where(
    outside["grid_penalty_drop"] >= 3,
    "Grid Penalty Drop\n(Drop >= +3)",
    "Qualified P11+\n(No Major Penalty)",
)

tiers = ["Top-Tier Team", "Midfield Team", "Backmarker Team"]
scenarios = ["Qualified P11+\n(No Major Penalty)", "Grid Penalty Drop\n(Drop >= +3)"]
x = np.arange(len(tiers))
w = 0.36
for s_idx, (scen, col) in enumerate(zip(scenarios, [PALETTE["sky"], PALETTE["orange"]])):
    vals, errs_lo, errs_hi, ns = [], [], [], []
    for tier in tiers:
        sub = outside[(outside["team_tier"] == tier) & (outside["scenario"] == scen)]
        n, k = len(sub), int(sub["top10"].sum())
        p = k / n if n > 0 else 0.0
        lo, hi = wilson_ci(k, n)
        vals.append(p * 100)
        errs_lo.append((p - lo) * 100)
        errs_hi.append((hi - p) * 100)
        ns.append(n)
    xpos = x + (s_idx - 0.5) * w
    ax.bar(xpos, vals, w, yerr=[errs_lo, errs_hi], capsize=3.5, color=col, alpha=0.9, label=scen)
    for bx, val, e_hi, n in zip(xpos, vals, errs_hi, ns):
        ax.text(bx, val + e_hi + 2.2, f"{val:.0f}%\n(n={n})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

ax.axhline(50, color=PALETTE["vermillion"], linestyle="--", linewidth=1.2, label="50% Decision Boundary")
ax.set_xticks(x)
ax.set_xticklabels(tiers, fontsize=9)
ax.set_ylabel("Top-10 Recovery Rate from P11+ (%)")
ax.set_ylim(0, 94)
ax.set_title("B. P11+ Recovery Rate by Team Form & Grid Penalties")
ax.legend(loc="upper right", fontsize=8.0)

fig.tight_layout()
fig.savefig(FIGURES_F1_DIR / "fig02_grid_vs_top10_and_pitlane_scrub.png")
plt.show()
```

**Observed Outputs (Cell 14):**
```text
Baseline grid <= 10 overall accuracy (Dev 2010-21) : 76.86%
  -> Outside P8-P13 (72.1% of grid)               : 83.55%
  -> Inside P8-P13 Midfield Zone (27.9% of grid)  : 59.59%
```

![Visual Story 2: Grid Probability Curve, Pit-Lane Scrubbing & Midfield Failure Modes](../reports/figures/followup1/fig02_grid_vs_top10_and_pitlane_scrub.png)

---

## Cell 15 (Markdown) — Visual Story 3

### Visual Story 3: Grid $\times$ Constructor Form Interaction & Team Lineage Continuity
Panel A reveals the core geometric insight behind our hypothesis: **within the same starting grid band**, Top-10 probability shifts dramatically by constructor rolling form! Starting **P16+ / Pit Lane** yields only a **2%** Top-10 rate for Q1 backmarkers, yet **66%** for Q5 top constructors; conversely, starting **P6–P10** yields **84%** for Q5 teams vs only **43%** for Q1 teams. This suggests a **tilted linear decision boundary** in `(Grid, Constructor Form)` space should substantially outperform the vertical `grid <= 10` cutoff!

---

## Cell 16 (Code) — Plot Visual Story 3 (Inline + Saved PNG)

> **Detailed Explanation:**  
> - **Panel A (2D Joint Interaction Heatmap on `train_dev`):** Bins `grid_clean` into 4 bands (`P1-P5`, `P6-P10`, `P11-P15`, `P16+ / Pit`) and `const_roll5_pts_per_car` into 5 equal-count quintiles (`Q1`..`Q5` using `.rank(method="first")` to break ties cleanly at zero points). Computes the exact empirical Top-10 rate and sample count `n` in every cell, displaying a smooth diagonal gradient (`2%` in bottom-left vs `66%` in bottom-right; `43%` vs `84%` in `P6-P10`) that motivates a tilted linear boundary over the vertical `grid <= 10` cutoff.
> - **Panel B (Canonical Team Lineages across `2010–2024`):** Uses `mod_df` (rolling pre-race average points/car, never targets) to verify that three heavily rebranded lineages (*Force India $\rightarrow$ Racing Point $\rightarrow$ Aston Martin*, *Sauber $\rightarrow$ Alfa Romeo $\rightarrow$ Kick Sauber*, and *Toro Rosso $\rightarrow$ AlphaTauri $\rightarrow$ RB F1*) retain smooth longitudinal rolling trajectories across the `2019`, `2021`, and `2024` rebrand transitions.

```python
fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8), gridspec_kw={"width_ratios": [1.05, 1.25]})

# --- Panel A: 2D Heatmap of P(Top-10) across Grid Band x Constructor Form Quintile ---
ax = axes[0]
tmp = train_dev.dropna(subset=["const_roll5_pts_per_car"]).copy()
# Group starting positions into 4 interpretable grid bands
tmp["grid_band"] = pd.cut(tmp["grid_clean"], bins=[0, 5, 10, 15, 30], labels=["P1-P5", "P6-P10", "P11-P15", "P16+ / Pit"])
# Split rolling constructor pace into 5 equal-sized quintiles (rank breaks ties cleanly at 0 pts)
tmp["form_q"] = pd.qcut(
    tmp["const_roll5_pts_per_car"].rank(method="first"),
    q=5,
    labels=["Q1\n(Weakest)", "Q2", "Q3", "Q4", "Q5\n(Strongest)"],
)
piv_rate = tmp.pivot_table(index="grid_band", columns="form_q", values="top10", aggfunc="mean", observed=False) * 100
piv_cnt = tmp.pivot_table(index="grid_band", columns="form_q", values="top10", aggfunc="count", observed=False)

im = ax.imshow(piv_rate.values, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
# Annotate each cell with both Top-10 finish percentage and entry count; switch text color for readability
for r in range(piv_rate.shape[0]):
    for c in range(piv_rate.shape[1]):
        val, cnt = piv_rate.values[r, c], piv_cnt.values[r, c]
        txt_color = "white" if val > 58 else PALETTE["dark"]
        ax.text(c, r, f"{val:.0f}%\n(n={cnt})", ha="center", va="center", fontsize=8.2, color=txt_color, fontweight="bold")

ax.set_xticks(range(piv_rate.shape[1]))
ax.set_xticklabels(piv_rate.columns, fontsize=8.8)
ax.set_yticks(range(piv_rate.shape[0]))
ax.set_yticklabels(piv_rate.index, fontsize=9.2)
ax.set_xlabel("Constructor Rolling Form Quintile (Pts/Car, Last 5 Races)")
ax.set_ylabel("Starting Grid Band")
ax.set_title("A. Grid x Constructor Form Interaction (Dev 2010-21)")
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Top-10 Finish Rate (%)", fontsize=9)

# --- Panel B: Longitudinal constructor lineage continuity across rebrands (2010-2024) ---
ax = axes[1]
lineages = [
    ("silverstone_aston", "Force India -> Racing Point -> Aston Martin", PALETTE["green"]),
    ("hinwil_sauber", "Sauber -> Alfa Romeo -> Kick Sauber", PALETTE["vermillion"]),
    ("faenza_rb", "Toro Rosso -> AlphaTauri -> RB F1", PALETTE["blue"]),
]
for slug, label, color in lineages:
    sub = mod_df[mod_df["constructor_lineage"] == slug].groupby("year")["const_roll5_pts_per_car"].mean().reset_index()
    ax.plot(sub["year"], sub["const_roll5_pts_per_car"], marker="o", linewidth=2.1, color=color, label=label)

# Annotate key team rebrands / Ergast ID transitions
ax.axvline(2019, color=PALETTE["gray"], linestyle="--", linewidth=1.0, alpha=0.7)
ax.text(2019.05, 8.6, "2019: Alfa Romeo\n& Racing Point", fontsize=7.6, color=PALETTE["gray"])
ax.axvline(2021, color=PALETTE["gray"], linestyle="--", linewidth=1.0, alpha=0.7)
ax.text(2021.05, 7.6, "2021: Aston Martin\n& Alpine", fontsize=7.6, color=PALETTE["gray"])
ax.axvline(2024, color=PALETTE["gray"], linestyle="--", linewidth=1.0, alpha=0.7)
ax.text(2023.85, 6.2, "2024: RB &\nSauber ID revert", fontsize=7.6, ha="right", color=PALETTE["gray"])

ax.set_xlabel("Season")
ax.set_ylabel("Season Mean Rolling Constructor Pts/Car")
ax.set_title("B. Continuous Rolling Form via Canonical Team Lineages")
ax.set_ylim(-0.3, 10.0)
ax.legend(loc="upper left", fontsize=8.0)

fig.tight_layout()
fig.savefig(FIGURES_F1_DIR / "fig04_constructor_momentum_and_lineage.png")
plt.show()
```

**Observed Output (Cell 16):**

![Visual Story 3: Grid x Constructor Form Interaction & Team Lineages](../reports/figures/followup1/fig04_constructor_momentum_and_lineage.png)

---

## Cell 17 (Markdown) — Section 6: Follow-up #1 Summary & Handoff to Follow-up #2

---
### 6. Follow-up #1 Summary & Handoff to Follow-up #2 (Dec 11)

#### Key Deliverables Completed for Follow-up #1
1. **Clean Relational Pipeline:** Loaded & audited all 12 core Ergast CSV tables (`1950–2024`), restricted modeling to the balanced **2010–2024** Top-10 points era (`6,436` entries, `305` races, `47.39%` positive rate).
2. **Domain-Authentic Scrubbing:** Resolved `grid == 0` pit-lane starts (+0.89 pp baseline fix $\rightarrow$ `76.91%`), canonicalized 23 raw constructors into 13 continuous team lineages, and preserved clean within-fold missingness handling.
3. **Leakage-Free Temporal Feature Matrix:** Engineered **26 pre-race features** across disjoint Groups **A (8)**, **B (11)**, and **C (7)** using strict race-level `shift(1)` history.
4. **Processed Artifact Handoff:** Saved `data/processed/f1_modeling_2010_2024.parquet` (and `.csv`) plus `feature_metadata.json` for direct consumption by **Delivery 2 (`notebooks/02_followup2_model_interpret.ipynb`)**.

#### Modeling Roadmap for Follow-up #2
* Benchmark **9 ML algorithms** from the course curriculum (L2/L1 Logistic Regression, Linear SVM, Gaussian Naive Bayes, k-NN, RBF SVM, Decision Tree, Random Forest, Gradient Boosting) against **3 baselines** (`Majority`, `grid <= 10`, `Grid-Only Logistic`) using **5-fold expanding-window seasonal CV (2017–2021)** and **held-out Ground-Effect Test seasons (2022–2024)**.
* Execute the centerpiece **$2^3 - 1 = 7$-subset ablation matrix** across 5 model families with exact **Shapley group attribution** ($\phi_A, \phi_B, \phi_C$).
* Conduct "what-if" studies (L1/L2 regularization paths, rolling window sensitivity, lineage canonicalization impact, operating-threshold tuning) and **post-hoc irreducible DNF error decomposition**.
