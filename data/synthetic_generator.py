"""
============================================================
HSE AI PROJECT — Synthetic Dataset Generator
============================================================
Generates 18 months of realistic operational safety data
calibrated to:
  • ADNOC / Saudi Aramco published KPIs
  • HSE UK industry fatality rates
  • Gulf climate conditions (temperature, humidity)
  • OSHA incident-type distributions

Output: data/processed/hse_dataset.csv
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os, json, logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

SEED = 42
np.random.seed(SEED)

# ── CONFIGURATION ──────────────────────────────────────────
MONTHS          = 18          # dataset span
RECORDS_PER_DAY = 8           # shifts/work-orders logged per day
START_DATE      = datetime(2023, 1, 1)

LOCATIONS = {
    "Ruwais Refinery (UAE)":        {"country": "UAE",  "lat": 24.10, "lon": 52.73},
    "Jebel Ali Terminal (UAE)":     {"country": "UAE",  "lat": 25.01, "lon": 55.07},
    "Jubail Industrial City (KSA)": {"country": "KSA",  "lat": 27.00, "lon": 49.66},
    "Ras Tanura Refinery (KSA)":    {"country": "KSA",  "lat": 26.65, "lon": 50.14},
    "Musaffah Industrial (UAE)":    {"country": "UAE",  "lat": 24.37, "lon": 54.49},
    "Al Khobar Offshore (KSA)":     {"country": "KSA",  "lat": 26.28, "lon": 50.21},
    "Takreer Processing (UAE)":     {"country": "UAE",  "lat": 24.47, "lon": 54.37},
    "SABIC Yanbu (KSA)":            {"country": "KSA",  "lat": 24.09, "lon": 38.06},
}

INCIDENT_TYPES = [
    "Slip/Trip/Fall",
    "Struck-by Object",
    "Heat Stress",
    "Chemical Exposure (H2S)",
    "Machinery Entanglement",
    "Electrical Flash",
    "Confined Space Incident",
    "Dropped Object",
    "Vehicle/Transport Collision",
    "Fire & Explosion",
    "Near Miss - Pressure Release",
    "Ergonomic Injury",
    "Eye Injury",
    "Burns",
    "No Incident",
]

EQUIPMENT_CONDITIONS = ["Excellent", "Good", "Fair", "Poor", "Critical"]
PPE_ITEMS            = ["Hard Hat", "Safety Vest", "Gloves", "Safety Boots",
                        "Goggles", "Gas Monitor", "Harness"]
WORK_CATEGORIES      = ["Drilling", "Maintenance", "Lifting", "Electrical",
                        "Chemical Handling", "Confined Space Entry",
                        "Hot Work", "Scaffolding", "Excavation", "Transport"]
SHIFTS               = ["Day (06:00-18:00)", "Night (18:00-06:00)", "Rotating"]


# ── TEMPERATURE MODEL ─────────────────────────────────────
def gulf_temperature(date: datetime, location: str) -> float:
    """
    Realistic Gulf temperature curve based on UAE/KSA climatology.
    Peak ~47°C in July, min ~18°C in January.
    """
    month    = date.month
    hour_var = np.random.uniform(-3, 3)          # daily variation
    base_temp = (
        18 + 29 * np.sin(np.pi * (month - 1) / 11) ** 2   # seasonal curve
    )
    if "KSA" in location:
        base_temp += 1.5                                    # KSA slightly hotter
    noise = np.random.normal(0, 1.5)
    return round(min(52, max(12, base_temp + hour_var + noise)), 1)


# ── GAS LEVEL MODEL (H2S ppm) ─────────────────────────────
def h2s_level(incident_type: str, equipment_cond: str) -> float:
    """
    H2S concentration in ppm.
    OSHA STEL: 15 ppm | IDLH: 100 ppm
    """
    base = np.random.exponential(2)            # mostly low background
    if "Chemical Exposure" in incident_type:
        base += np.random.uniform(20, 90)
    if "Fire" in incident_type:
        base += np.random.uniform(10, 40)
    if equipment_cond in ["Poor", "Critical"]:
        base *= 1.4
    return round(min(150, base), 2)


# ── FATIGUE MODEL ─────────────────────────────────────────
def worker_fatigue(working_hours: float, shift: str, month: int) -> float:
    """
    Fatigue score 0-10.
    Elevated during long shifts, night work, and summer months.
    """
    base = (working_hours - 8) * 0.5                    # overtime penalty
    if "Night" in shift:
        base += 1.5
    if month in [6, 7, 8]:                               # heat fatigue
        base += 1.2
    base += np.random.normal(0, 0.8)
    return round(float(np.clip(base + 2.5, 0, 10)), 2)


# ── PPE COMPLIANCE ─────────────────────────────────────────
def ppe_compliance(fatigue: float, temp: float, supervision: int) -> float:
    """
    PPE compliance rate (0-100 %).
    Drops with fatigue, high heat, and low supervision.
    """
    base = 95
    base -= fatigue * 2.5
    if temp > 42:
        base -= (temp - 42) * 0.8   # workers remove PPE in extreme heat
    base -= (5 - supervision) * 2
    base += np.random.normal(0, 3)
    return round(float(np.clip(base, 40, 100)), 1)


# ── RISK SCORE ────────────────────────────────────────────
def compute_risk_score(row: dict) -> float:
    """
    Composite risk score 0-100.
    Weights tuned to ADNOC risk matrix (5×5 likelihood-consequence).
    """
    score = 0

    # Temperature component (heat stress is #1 killer in Gulf)
    if row["temperature"] > 45:
        score += 25
    elif row["temperature"] > 40:
        score += 15
    elif row["temperature"] > 35:
        score += 8

    # PPE compliance
    score += (100 - row["PPE_compliance"]) * 0.25

    # Fatigue
    score += row["worker_fatigue"] * 3

    # Gas levels
    if row["gas_levels_H2S_ppm"] > 50:
        score += 20
    elif row["gas_levels_H2S_ppm"] > 15:
        score += 10

    # Working hours
    if row["working_hours"] > 12:
        score += 10
    elif row["working_hours"] > 10:
        score += 5

    # Equipment
    eq_penalty = {"Excellent": 0, "Good": 2, "Fair": 8, "Poor": 18, "Critical": 30}
    score += eq_penalty.get(row["equipment_condition"], 5)

    # Near miss history
    score += row["near_miss_count_30d"] * 4

    # Noise
    score += np.random.normal(0, 3)

    return round(float(np.clip(score, 0, 100)), 2)


# ── INCIDENT PROBABILITY ──────────────────────────────────
def incident_occurred(risk_score: float, incident_type_base: str) -> int:
    """Binary: 1 = recordable incident, 0 = no incident."""
    prob = risk_score / 100 * 0.18      # base calibration
    if incident_type_base != "No Incident":
        prob *= 1.5
    return int(np.random.random() < prob)


# ── MAIN GENERATOR ────────────────────────────────────────
def generate_dataset() -> pd.DataFrame:
    log.info("Generating 18-month Gulf HSE synthetic dataset …")

    records    = []
    end_date   = START_DATE + timedelta(days=MONTHS * 30)
    date_range = [START_DATE + timedelta(days=i)
                  for i in range((end_date - START_DATE).days)]

    # Rolling near-miss counter (site-level)
    near_miss_tracker = {loc: [] for loc in LOCATIONS}

    for date in date_range:
        for _ in range(RECORDS_PER_DAY):
            location  = np.random.choice(list(LOCATIONS.keys()))
            loc_info  = LOCATIONS[location]
            shift     = np.random.choice(SHIFTS, p=[0.55, 0.30, 0.15])
            work_cat  = np.random.choice(WORK_CATEGORIES)

            # Hours worked (incl. overtime)
            if date.month in [6, 7, 8]:         # summer hours often reduced
                working_hours = np.random.normal(9.5, 1.2)
            else:
                working_hours = np.random.normal(10.5, 1.5)
            working_hours = round(float(np.clip(working_hours, 6, 16)), 1)

            temp        = gulf_temperature(date, loc_info["country"])
            eq_cond     = np.random.choice(
                EQUIPMENT_CONDITIONS, p=[0.15, 0.40, 0.30, 0.12, 0.03]
            )
            supervision = np.random.randint(1, 6)   # 1=low, 5=high
            fatigue     = worker_fatigue(working_hours, shift, date.month)
            ppe_comp    = ppe_compliance(fatigue, temp, supervision)

            # Near-miss count (30-day rolling)
            site_nm = [d for d in near_miss_tracker[location]
                       if (date - d).days <= 30]
            nm_30d  = len(site_nm)

            inc_type_base = np.random.choice(
                INCIDENT_TYPES,
                p=[0.12, 0.10, 0.14, 0.06, 0.05, 0.04,
                   0.03, 0.07, 0.05, 0.02, 0.04, 0.05,
                   0.04, 0.03, 0.16]
            )
            gas_h2s = h2s_level(inc_type_base, eq_cond)

            row_dict = {
                "temperature":          temp,
                "PPE_compliance":       ppe_comp,
                "worker_fatigue":       fatigue,
                "working_hours":        working_hours,
                "equipment_condition":  eq_cond,
                "gas_levels_H2S_ppm":   gas_h2s,
                "near_miss_count_30d":  nm_30d,
            }
            risk_score = compute_risk_score(row_dict)

            is_incident = incident_occurred(risk_score, inc_type_base)
            is_near_miss = int(
                (not is_incident) and
                (risk_score > 45) and
                np.random.random() < 0.3
            )

            if is_near_miss:
                near_miss_tracker[location].append(date)

            # LTI (Lost Time Injury) flag
            is_lti = int(is_incident and risk_score > 60 and
                         np.random.random() < 0.35)

            # Days lost (if LTI)
            days_lost = (
                int(np.random.exponential(4)) if is_lti else 0
            )

            # Workers on shift
            workers_on_shift = np.random.randint(15, 120)

            records.append({
                "date":                   date.strftime("%Y-%m-%d"),
                "month":                  date.month,
                "year":                   date.year,
                "quarter":               f"Q{(date.month - 1) // 3 + 1}",
                "location":               location,
                "country":                loc_info["country"],
                "shift":                  shift,
                "work_category":          work_cat,
                "incident_type":          inc_type_base,
                "incident_occurred":      is_incident,
                "near_miss":              is_near_miss,
                "LTI":                    is_lti,
                "days_lost":              days_lost,
                "PPE_compliance":         ppe_comp,
                "worker_fatigue":         fatigue,
                "temperature":            temp,
                "gas_levels_H2S_ppm":     gas_h2s,
                "working_hours":          working_hours,
                "equipment_condition":    eq_cond,
                "supervision_level":      supervision,
                "workers_on_shift":       workers_on_shift,
                "near_miss_count_30d":    nm_30d,
                "risk_score":             risk_score,
                "risk_category":          _risk_cat(risk_score),
                "data_source":            "Synthetic_Gulf_HSE",
            })

    df = pd.DataFrame(records)
    log.info(f"Generated {len(df):,} records")
    return df


def _risk_cat(score: float) -> str:
    if score < 20:   return "Low"
    if score < 40:   return "Medium"
    if score < 60:   return "High"
    if score < 80:   return "Very High"
    return "Critical"


# ── KPI CALCULATOR ────────────────────────────────────────
def compute_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute TRIR, LTIFR, Severity Rate per month per location.
    Standard formulae used across GCC HSE programs.
    """
    df["date"] = pd.to_datetime(df["date"])
    df["yearmonth"] = df["date"].dt.to_period("M")

    kpis = []
    for (ym, loc), grp in df.groupby(["yearmonth", "location"]):
        hours_worked  = grp["working_hours"].sum() * grp["workers_on_shift"].mean()
        recordables   = grp["incident_occurred"].sum()
        ltis          = grp["LTI"].sum()
        days_lost_sum = grp["days_lost"].sum()
        near_misses   = grp["near_miss"].sum()
        manhours      = max(hours_worked, 1)

        trir  = (recordables * 200_000) / manhours   # per 200k hours
        ltifr = (ltis        * 1_000_000) / manhours  # per million hours
        sev_r = (days_lost_sum * 200_000) / manhours

        kpis.append({
            "period":            str(ym),
            "location":          loc,
            "total_recordables": int(recordables),
            "total_LTI":         int(ltis),
            "near_misses":       int(near_misses),
            "man_hours":         round(manhours, 0),
            "TRIR":              round(trir, 3),
            "LTIFR":             round(ltifr, 3),
            "severity_rate":     round(sev_r, 3),
        })

    kpi_df = pd.DataFrame(kpis)
    return kpi_df


if __name__ == "__main__":
    df = generate_dataset()

    out_dir = os.path.join(os.path.dirname(__file__), "processed")
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "hse_dataset.csv")
    df.to_csv(csv_path, index=False)
    log.info(f"✅ Dataset saved → {csv_path}")

    kpi_df = compute_kpis(df)
    kpi_path = os.path.join(out_dir, "kpi_monthly.csv")
    kpi_df.to_csv(kpi_path, index=False)
    log.info(f"✅ KPIs saved  → {kpi_path}")

    print(df.describe().to_string())
    print("\nSample KPIs:")
    print(kpi_df.head(10).to_string())
