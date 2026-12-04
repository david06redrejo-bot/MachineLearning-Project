"""Feature group schema, display labels, and temporal split constants."""

from __future__ import annotations

# Strict temporal split definition (by season)
MODELING_START_YEAR: int = 2010
TRAIN_END_YEAR: int = 2021        # 2010-2021: Train & Validation seasons
TEST_START_YEAR: int = 2022       # 2022-2024: Held-out Ground-Effect Test set

# Disjoint feature group specification
FEATURE_GROUPS: dict[str, list[str]] = {
    "A_qualifying": [
        "grid_clean",
        "grid_pct",
        "is_pit_lane_start",
        "qualy_pos",
        "grid_penalty_drop",
        "reached_q3",
        "qualy_gap_to_pole_pct",
        "qualy_delta_teammate_pct",
    ],
    "B_form": [
        "const_roll5_top10_rate",
        "const_roll5_pts_per_car",
        "const_roll10_avg_pos",
        "const_momentum_delta",
        "const_roll10_mech_dnf_rate",
        "const_season_pts_per_race",
        "drv_roll5_top10_rate",
        "drv_roll5_avg_pos",
        "drv_roll5_pos_gained",
        "drv_roll10_dnf_rate",
        "drv_career_starts_log",
    ],
    "C_track": [
        "circuit_alt_log",
        "circuit_hist_grid_corr",
        "circuit_hist_attrition_rate",
        "circuit_hist_top10_retention",
        "drv_circuit_hist_top10_rate",
        "drv_circuit_prior_starts",
        "const_circuit_hist_top10_rate",
    ],
}

ALL_FEATURES: list[str] = (
    FEATURE_GROUPS["A_qualifying"]
    + FEATURE_GROUPS["B_form"]
    + FEATURE_GROUPS["C_track"]
)

FEATURE_LABELS: dict[str, str] = {
    "grid_clean": "Starting Grid Position (scrubbed)",
    "grid_pct": "Normalized Grid Percentile",
    "is_pit_lane_start": "Pit-Lane Start Indicator",
    "qualy_pos": "Qualifying Rank",
    "grid_penalty_drop": "Grid Penalty Drop (Places Lost)",
    "reached_q3": "Reached Q3 Shootout",
    "qualy_gap_to_pole_pct": "Qualifying Gap to Pole (%)",
    "qualy_delta_teammate_pct": "Qualifying Gap vs Teammate (%)",
    "const_roll5_top10_rate": "Constructor Top-10 Rate (Last 5)",
    "const_roll5_pts_per_car": "Constructor Pts/Car (Last 5)",
    "const_roll10_avg_pos": "Constructor Avg Finish (Last 10)",
    "const_momentum_delta": "Constructor Momentum (3 vs 10 Races)",
    "const_roll10_mech_dnf_rate": "Constructor Mech. DNF Rate (Last 10)",
    "const_season_pts_per_race": "Constructor Season Pts/Race (Prior)",
    "drv_roll5_top10_rate": "Driver Top-10 Rate (Last 5)",
    "drv_roll5_avg_pos": "Driver Avg Finish (Last 5)",
    "drv_roll5_pos_gained": "Driver Avg Positions Gained (Last 5)",
    "drv_roll10_dnf_rate": "Driver DNF Rate (Last 10)",
    "drv_career_starts_log": "Log Driver Prior Career Starts",
    "circuit_alt_log": "Log Circuit Altitude (m)",
    "circuit_hist_grid_corr": "Circuit Grid-to-Finish Corr. (Prior)",
    "circuit_hist_attrition_rate": "Circuit Historical DNF Rate (Prior)",
    "circuit_hist_top10_retention": "Circuit P1-P10 Retention (Prior)",
    "drv_circuit_hist_top10_rate": "Driver Circuit Top-10 Rate (Prior)",
    "drv_circuit_prior_starts": "Driver Prior Starts at Circuit",
    "const_circuit_hist_top10_rate": "Constructor Circuit Top-10 Rate (Prior)",
}

# Identifiers & metadata retained for traceability and evaluation
METADATA_COLUMNS: list[str] = [
    "resultId",
    "raceId",
    "year",
    "round",
    "date",
    "circuitId",
    "circuitRef",
    "circuit_name",
    "race_name",
    "driverId",
    "driver_name",
    "code",
    "constructorId",
    "constructor_name",
    "constructor_lineage",
    "n_entries",
    "is_sprint_weekend",
    "grid",
    "positionOrder",
    "positionText",
    "points",
    "status",
    "status_category",
    "is_dnf",
    "is_mech_dnf",
    "is_incident_dnf",
    "top10",
]
