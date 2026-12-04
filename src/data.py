"""Domain constants and lookup tables for Formula 1 Obtain & Scrub."""

from __future__ import annotations

REQUIRED_TABLES = (
    "circuits.csv",
    "constructors.csv",
    "constructor_results.csv",
    "constructor_standings.csv",
    "drivers.csv",
    "driver_standings.csv",
    "qualifying.csv",
    "races.csv",
    "results.csv",
    "seasons.csv",
    "sprint_results.csv",
    "status.csv",
)

# Forbidden in-race/post-race columns that MUST NEVER enter predictive features
FORBIDDEN_INRACE_COLUMNS: frozenset[str] = frozenset(
    {
        "position",
        "positionText",
        "positionOrder",
        "points",
        "laps",
        "time",
        "milliseconds",
        "fastestLap",
        "rank",
        "fastestLapTime",
        "fastestLapSpeed",
        "statusId",
        "status",
        "status_category",
        "is_dnf",
        "is_mech_dnf",
        "is_incident_dnf",
        "modern_points_equiv",
        "positions_gained",
        "top10",
    }
)

# Modern FIA Top-10 points schedule (introduced in 2010)
MODERN_POINTS_MAP: dict[int, float] = {
    1: 25.0,
    2: 18.0,
    3: 15.0,
    4: 12.0,
    5: 10.0,
    6: 8.0,
    7: 6.0,
    8: 4.0,
    9: 2.0,
    10: 1.0,
}

# Canonical constructor lineage mapping across 2006-2024 team rebrands
CONSTRUCTOR_LINEAGE_MAP: dict[int, str] = {
    # Enstone lineage: Renault -> Lotus F1 -> Renault -> Alpine
    4: "enstone_alpine",
    208: "enstone_alpine",
    214: "enstone_alpine",
    # Faenza lineage: Toro Rosso -> AlphaTauri -> RB F1 Team
    5: "faenza_rb",
    213: "faenza_rb",
    215: "faenza_rb",
    # Silverstone lineage: Force India -> Racing Point -> Aston Martin
    10: "silverstone_aston",
    211: "silverstone_aston",
    117: "silverstone_aston",
    # Hinwil lineage: BMW Sauber -> Sauber -> Alfa Romeo -> Kick Sauber
    2: "hinwil_sauber",
    15: "hinwil_sauber",
    51: "hinwil_sauber",
    # Brackley lineage: Honda / Brawn -> Mercedes
    11: "brackley_mercedes",
    23: "brackley_mercedes",
    131: "brackley_mercedes",
    # Banbury backmarker lineage: Virgin -> Marussia -> Manor Marussia
    166: "banbury_manor",
    206: "banbury_manor",
    209: "banbury_manor",
    # Hingham backmarker lineage: Lotus -> Caterham
    205: "hingham_caterham",
    207: "hingham_caterham",
    # Stable major teams
    1: "woking_mclaren",
    3: "grove_williams",
    6: "maranello_ferrari",
    9: "milton_keynes_redbull",
    210: "kannapolis_haas",
    164: "madrid_hrt",
}

INCIDENT_STATUSES: frozenset[str] = frozenset(
    {
        "Accident",
        "Collision",
        "Collision damage",
        "Spun off",
        "Damage",
        "Debris",
        "Fatal accident",
    }
)

DNS_DNQ_DSQ_STATUSES: frozenset[str] = frozenset(
    {
        "Disqualified",
        "Excluded",
        "Withdrew",
        "Did not qualify",
        "Did not prequalify",
        "107% Rule",
        "Not restarted",
        "Not classified",
        "Illness",
        "Injury",
        "Injured",
        "Driver unwell",
        "Physical",
    }
)
