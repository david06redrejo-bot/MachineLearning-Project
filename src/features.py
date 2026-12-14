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
    "grid_penalty_drop": "Grid Drop Proxy (grid - qualy, incl. Sprint)",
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


def build_base_table(tables: dict):
    """Assemble and scrub the 1995-2024 relational base table from raw Ergast CSVs."""
    import numpy as np
    import pandas as pd
    from src.data import (
        CONSTRUCTOR_LINEAGE_MAP,
        MODERN_POINTS_MAP,
        classify_status,
        parse_lap_time_to_ms,
    )

    races = tables["races"][["raceId", "year", "round", "circuitId", "name", "date"]].rename(
        columns={"name": "race_name"}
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

    quali = tables["qualifying"][["raceId", "driverId", "position", "q1", "q2", "q3"]].rename(
        columns={"position": "qualy_pos_raw"}
    )
    quali = quali.sort_values("qualy_pos_raw").drop_duplicates(subset=["raceId", "driverId"], keep="first")
    for col in ("q1", "q2", "q3"):
        quali[f"{col}_ms"] = quali[col].map(parse_lap_time_to_ms)
    quali["best_q_ms"] = quali[["q1_ms", "q2_ms", "q3_ms"]].min(axis=1)
    quali["reached_q3"] = quali["q3_ms"].notna().astype(int)

    base_df = (
        tables["results"][
            [
                "resultId", "raceId", "driverId", "constructorId", "grid",
                "position", "positionText", "positionOrder", "points", "laps", "statusId",
            ]
        ]
        .merge(races, on="raceId", how="inner")
        .merge(circuits, on="circuitId", how="left")
        .merge(drivers, on="driverId", how="left")
        .merge(constructors, on="constructorId", how="left")
        .merge(tables["status"][["statusId", "status"]], on="statusId", how="left")
        .merge(
            quali[["raceId", "driverId", "qualy_pos_raw", "best_q_ms", "reached_q3"]],
            on=["raceId", "driverId"],
            how="left",
        )
    )
    base_df = (
        base_df[base_df["year"] >= 1995]
        .sort_values(["year", "round", "date", "raceId", "positionOrder", "resultId"])
        .reset_index(drop=True)
    )

    base_df["constructor_lineage"] = [
        CONSTRUCTOR_LINEAGE_MAP.get(int(cid), f"team_{cref}")
        for cid, cref in zip(base_df["constructorId"], base_df["constructorRef"])
    ]
    base_df["n_entries"] = base_df.groupby("raceId")["driverId"].transform("count").astype(int)
    base_df["is_sprint_weekend"] = base_df["raceId"].isin(set(tables["sprint_results"]["raceId"].unique())).astype(int)

    base_df["is_pit_lane_start"] = (base_df["grid"] == 0).astype(int)
    base_df["grid_clean"] = np.where(base_df["grid"] == 0, base_df["n_entries"] + 1, base_df["grid"]).astype(float)

    base_df["top10"] = (base_df["positionOrder"] <= 10).astype(int)
    base_df["modern_points_equiv"] = base_df["positionOrder"].map(MODERN_POINTS_MAP).fillna(0.0).astype(float)
    base_df["positions_gained"] = base_df["grid_clean"] - base_df["positionOrder"].astype(float)
    base_df["status_category"] = base_df["status"].map(classify_status)
    base_df["is_dnf"] = (base_df["status_category"] != "finished").astype(int)
    base_df["is_mech_dnf"] = (base_df["status_category"] == "mechanical_dnf").astype(int)
    base_df["is_incident_dnf"] = (base_df["status_category"] == "incident_dnf").astype(int)
    return base_df


def build_modeling_dataset(tables: dict, return_base: bool = False):
    """Build the leakage-free 2010-2024 modeling DataFrame (26 pre-race features) from raw tables."""
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    base_df = build_base_table(tables)
    df = base_df.copy()

    # --- Group A: Qualifying & Grid Context (8 features, strictly pre-race) ---
    df["grid_pct"] = (df["grid_clean"] - 1.0) / np.maximum(df["n_entries"] - 1.0, 1.0)
    df["qualy_pos"] = df["qualy_pos_raw"].fillna(df["grid_clean"]).astype(float)
    # Pre-race grid-drop proxy: captures FIA grid penalties and (in 2021-2022) Sprint-weekend grid shifts
    df["grid_penalty_drop"] = np.maximum(0.0, df["grid_clean"] - df["qualy_pos"])
    df["reached_q3"] = df["reached_q3"].fillna(0).astype(float)

    pole_ms = df.groupby("raceId")["best_q_ms"].transform("min")
    df["qualy_gap_to_pole_pct"] = ((df["best_q_ms"] - pole_ms) / pole_ms * 100.0).clip(0.0, 12.0)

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

    # --- Group B: Rolling Constructor & Driver Momentum (11 features, strictly prior races) ---
    const_race = (
        df.groupby(["constructor_lineage", "year", "round", "raceId"], as_index=False)
        .agg(
            team_entries=("driverId", "count"),
            team_top10_sum=("top10", "sum"),
            team_pts_mean=("modern_points_equiv", "mean"),
            team_pos_mean=("positionOrder", "mean"),
            team_mech_dnf_sum=("is_mech_dnf", "sum"),
        )
        .sort_values(["constructor_lineage", "year", "round", "raceId"])
        .reset_index(drop=True)
    )
    gc = const_race.groupby("constructor_lineage", sort=False)

    # Beta-Binomial posterior-mean (m-estimate) smoothing with fixed neutral domain priors
    r5_top10 = gc["team_top10_sum"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum()).fillna(0.0)
    r5_entries = gc["team_entries"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum()).fillna(0.0)
    const_race["const_roll5_top10_rate"] = (r5_top10 + 2.0 * 0.50) / (r5_entries + 2.0)

    const_race["const_roll5_pts_per_car"] = gc["team_pts_mean"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    r3_pts = gc["team_pts_mean"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    r10_pts = gc["team_pts_mean"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    const_race["const_roll10_avg_pos"] = gc["team_pos_mean"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    const_race["const_momentum_delta"] = (r3_pts - r10_pts).fillna(0.0)

    r10_mech = gc["team_mech_dnf_sum"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
    r10_entries = gc["team_entries"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
    const_race["const_roll10_mech_dnf_rate"] = (r10_mech + 2.0 * 0.10) / (r10_entries + 2.0)

    gs = const_race.groupby(["constructor_lineage", "year"], sort=False)
    const_race["const_season_pts_per_race"] = (
        gs["team_pts_mean"].transform(lambda s: s.shift(1).expanding().mean())
        .fillna(const_race["const_roll5_pts_per_car"])
    )

    df = df.merge(
        const_race[[
            "constructor_lineage", "raceId", "const_roll5_top10_rate", "const_roll5_pts_per_car",
            "const_roll10_avg_pos", "const_momentum_delta", "const_roll10_mech_dnf_rate", "const_season_pts_per_race",
        ]],
        on=["constructor_lineage", "raceId"],
        how="left",
    )

    df = df.sort_values(["driverId", "year", "round", "raceId"]).reset_index(drop=True)
    gd = df.groupby("driverId", sort=False)

    d_r5_top10 = gd["top10"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum()).fillna(0.0)
    d_r5_cnt = gd["top10"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).count()).fillna(0.0)
    df["drv_roll5_top10_rate"] = (d_r5_top10 + 2.0 * 0.50) / (d_r5_cnt + 2.0)
    df["drv_roll5_avg_pos"] = gd["positionOrder"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["drv_roll5_pos_gained"] = gd["positions_gained"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean()).fillna(0.0)

    d_r10_dnf = gd["is_dnf"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
    d_r10_cnt = gd["is_dnf"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).count()).fillna(0.0)
    df["drv_roll10_dnf_rate"] = (d_r10_dnf + 2.0 * 0.15) / (d_r10_cnt + 2.0)

    # Prior career starts across full 1950+ Ergast history (accurate for veterans entering 2010)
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

    # --- Group C: Historical Track & Circuit Characteristics (7 features, strictly prior races) ---
    df["circuit_alt_log"] = np.log1p(np.clip(df["alt"].fillna(0.0).astype(float), 0.0, None))

    race_records = []
    for (cid, yr, rnd, rid), grp in df.groupby(["circuitId", "year", "round", "raceId"], sort=True):
        g_vals, f_vals = grp["grid_clean"], grp["positionOrder"]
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

    df = df.sort_values(["driverId", "circuitId", "year", "round", "raceId"]).reset_index(drop=True)
    g_dc = df.groupby(["driverId", "circuitId"], sort=False)
    df["drv_circuit_prior_starts"] = g_dc.cumcount().astype(float)
    prior_dc_top10 = (g_dc["top10"].cumsum() - df["top10"]).astype(float)
    df["drv_circuit_hist_top10_rate"] = (prior_dc_top10 + 3.0 * 0.50) / (df["drv_circuit_prior_starts"] + 3.0)

    cc_race = (
        df.groupby(["constructor_lineage", "circuitId", "year", "round", "raceId"], as_index=False)
        .agg(cc_entries=("driverId", "count"), cc_top10_sum=("top10", "sum"))
        .sort_values(["constructor_lineage", "circuitId", "year", "round", "raceId"])
        .reset_index(drop=True)
    )
    g_cc = cc_race.groupby(["constructor_lineage", "circuitId"], sort=False)
    prior_cc_entries = (g_cc["cc_entries"].cumsum() - cc_race["cc_entries"]).astype(float)
    prior_cc_top10 = (g_cc["cc_top10_sum"].cumsum() - cc_race["cc_top10_sum"]).astype(float)
    cc_race["const_circuit_hist_top10_rate"] = (prior_cc_top10 + 4.0 * 0.50) / (prior_cc_entries + 4.0)

    df = df.merge(
        cc_race[["constructor_lineage", "circuitId", "raceId", "const_circuit_hist_top10_rate"]],
        on=["constructor_lineage", "circuitId", "raceId"],
        how="left",
    )

    mod_df = (
        df[df["year"] >= MODELING_START_YEAR]
        .sort_values(["year", "round", "date", "raceId", "grid_clean", "driverId"])
        .reset_index(drop=True)
    )
    mod_df["split"] = np.where(mod_df["year"] <= TRAIN_END_YEAR, "train_dev", "test")
    keep_cols = list(dict.fromkeys(METADATA_COLUMNS + ["split"] + ALL_FEATURES))
    mod_df = mod_df[keep_cols].copy()

    if return_base:
        return mod_df, base_df
    return mod_df


def run_adversarial_leakage_audit(tables: dict, orig_df=None) -> dict:
    """Verify zero future-race and zero same-race post-qualifying leakage by adversarial mutation.

    Returns a dictionary containing max_abs_diff across all 26 pre-race features for:
      1) Mutating all future races (year >= TEST_START_YEAR, plus mid-season 2023 rounds > 10)
      2) Mutating all post-qualifying race outcomes (positionOrder, points, statusId, laps)
         independently within each target race (2019 Round 10 and 2023 Round 10), testing
         both target isolation and same-race teammate/circuit isolation.
    """
    import numpy as np

    if orig_df is None:
        orig_df = build_modeling_dataset(tables)

    def _max_feature_diff(df_a, df_b) -> float:
        max_diff = 0.0
        for col in ALL_FEATURES:
            va = df_a[col].to_numpy(dtype=float)
            vb = df_b[col].to_numpy(dtype=float)
            if not np.array_equal(np.isnan(va), np.isnan(vb)):
                return float("inf")
            mask = ~np.isnan(va)
            if mask.any():
                diff = float(np.max(np.abs(va[mask] - vb[mask])))
                if diff > max_diff:
                    max_diff = diff
        return max_diff

    races = tables["races"]

    # 1) Future-race adversarial mutation: scramble ALL 2022-2024 results & qualifying times
    future_rids = set(races.loc[races["year"] >= TEST_START_YEAR, "raceId"])
    tables_future = {k: v.copy() for k, v in tables.items()}
    res_f = tables_future["results"]
    f_mask = res_f["raceId"].isin(future_rids)
    res_f.loc[f_mask, "positionOrder"] = 21 - res_f.loc[f_mask, "positionOrder"].clip(1, 20)
    res_f.loc[f_mask, "points"] = np.where(res_f.loc[f_mask, "points"] > 0, 0.0, 25.0)
    res_f.loc[f_mask, "statusId"] = 5  # Engine mechanical DNF
    res_f.loc[f_mask, "laps"] = 0
    q_f = tables_future["qualifying"]
    qf_mask = q_f["raceId"].isin(future_rids)
    q_f.loc[qf_mask, "position"] = 21 - q_f.loc[qf_mask, "position"].clip(1, 20)
    q_f.loc[qf_mask, "q1"] = "1:59.999"
    q_f.loc[qf_mask, "q2"] = np.nan
    q_f.loc[qf_mask, "q3"] = np.nan

    mut_future_df = build_modeling_dataset(tables_future)
    dev_orig = orig_df[orig_df["year"] <= TRAIN_END_YEAR].reset_index(drop=True)
    dev_mut = mut_future_df[mut_future_df["year"] <= TRAIN_END_YEAR].reset_index(drop=True)
    future_diff = _max_feature_diff(dev_orig, dev_mut)

    # Also test intra-test future mutation: corrupt 2023 Rounds > 10 & 2024, check <= 2023 R10
    late_rids = set(races.loc[(races["year"] > 2023) | ((races["year"] == 2023) & (races["round"] > 10)), "raceId"])
    tables_late = {k: v.copy() for k, v in tables.items()}
    res_l = tables_late["results"]
    l_mask = res_l["raceId"].isin(late_rids)
    res_l.loc[l_mask, "positionOrder"] = 21 - res_l.loc[l_mask, "positionOrder"].clip(1, 20)
    res_l.loc[l_mask, "points"] = 0.0
    res_l.loc[l_mask, "statusId"] = 3  # Accident
    mut_late_df = build_modeling_dataset(tables_late)
    early_mask = (orig_df["year"] < 2023) | ((orig_df["year"] == 2023) & (orig_df["round"] <= 10))
    future_diff = max(
        future_diff,
        _max_feature_diff(orig_df[early_mask].reset_index(drop=True), mut_late_df[early_mask].reset_index(drop=True)),
    )

    # 2) Same-race post-qualifying adversarial mutation: corrupt each single race t independently
    #    (both Car #1 and Car #2 of every team) and assert ALL 26 pre-race features for race t are invariant
    same_race_diff = 0.0
    for yr, rnd in [(2019, 10), (2023, 10)]:
        target_rid = int(races.loc[(races["year"] == yr) & (races["round"] == rnd), "raceId"].iloc[0])
        tables_same = {k: v.copy() for k, v in tables.items()}
        res_s = tables_same["results"]
        s_mask = res_s["raceId"] == target_rid
        res_s.loc[s_mask, "positionOrder"] = 21 - res_s.loc[s_mask, "positionOrder"].clip(1, 20)
        res_s.loc[s_mask, "points"] = np.where(res_s.loc[s_mask, "points"] > 0, 0.0, 25.0)
        res_s.loc[s_mask, "statusId"] = 5  # Engine failure
        res_s.loc[s_mask, "laps"] = 1

        mut_same_df = build_modeling_dataset(tables_same)
        same_orig = orig_df[orig_df["raceId"] == target_rid].reset_index(drop=True)
        same_mut = mut_same_df[mut_same_df["raceId"] == target_rid].reset_index(drop=True)
        same_race_diff = max(same_race_diff, _max_feature_diff(same_orig, same_mut))

    status = "PASS" if (future_diff == 0.0 and same_race_diff == 0.0) else "FAIL"
    return {
        "status": status,
        "future_mutation_max_abs_diff": future_diff,
        "same_race_mutation_max_abs_diff": same_race_diff,
    }

