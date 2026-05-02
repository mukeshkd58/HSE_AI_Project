"""
============================================================
HSE AI PROJECT — Automated Alert & Notification System
============================================================
Alert Levels (aligned to ADNOC / Saudi Aramco risk matrix):

  Level 1 – Advisory     (Risk 40–59)  → Supervisor notification
  Level 2 – Warning      (Risk 60–74)  → Area Superintendent + HSE
  Level 3 – High Alert   (Risk 75–89)  → Site Manager + Emergency standby
  Level 4 – Critical     (Risk ≥ 90)   → Stop Work Authority + Emergency response

Additional triggers (irrespective of composite risk score):
  • Gas > 15 ppm H2S     → Mandatory evacuation alert
  • Temperature > 46°C   → Heat emergency protocol
  • PPE compliance < 65% → Immediate supervision escalation
  • Worker fatigue > 8.5 → Mandatory rest break alert
"""

import os, json, logging
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict, field
from typing import List, Optional
import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE    = os.path.dirname(os.path.dirname(__file__))
LOG_DIR = os.path.join(BASE, "reports")
os.makedirs(LOG_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────
# ALERT CONFIGURATION
# ─────────────────────────────────────────────────────────
THRESHOLDS = {
    "risk_score": {
        "advisory":   40,
        "warning":    60,
        "high_alert": 75,
        "critical":   90,
    },
    "gas_h2s_ppm": {
        "stel":  15,    # OSHA Short-Term Exposure Limit
        "idlh":  100,   # Immediately Dangerous to Life/Health
    },
    "temperature_c": {
        "heat_advisory":   40,
        "heat_warning":    44,
        "heat_emergency":  46,
    },
    "ppe_compliance": {
        "supervision_escalation": 65,
        "work_suspension":        55,
    },
    "worker_fatigue": {
        "mandatory_rest": 8.5,
        "stop_work":       9.5,
    },
    "working_hours": {
        "overtime_flag": 12,
        "fatigue_critical": 14,
    },
}

ESCALATION_MATRIX = {
    "advisory":   {
        "level":       1,
        "color":       "YELLOW",
        "action":      "Notify supervisor. Increase monitoring frequency. Review JSA.",
        "notify":      ["Area Supervisor", "HSE Officer"],
        "response_min": 30,
    },
    "warning":    {
        "level":       2,
        "color":       "ORANGE",
        "action":      "Stop non-critical work. Deploy additional HSE support. Review permit validity.",
        "notify":      ["Area Superintendent", "HSE Manager", "Site Safety Rep"],
        "response_min": 15,
    },
    "high_alert": {
        "level":       3,
        "color":       "RED",
        "action":      "Suspend task. Mobilise emergency standby. Conduct emergency toolbox talk.",
        "notify":      ["Site Manager", "HSE Director", "Emergency Response Team"],
        "response_min": 5,
    },
    "critical":   {
        "level":       4,
        "color":       "PURPLE",
        "action":      "STOP WORK AUTHORITY INVOKED. Evacuate area. Activate Emergency Response Plan.",
        "notify":      ["Site Director", "Country HSE VP", "Emergency Services", "Regulatory Authority"],
        "response_min": 0,
    },
}


# ─────────────────────────────────────────────────────────
# ALERT DATACLASS
# ─────────────────────────────────────────────────────────
@dataclass
class HSEAlert:
    alert_id:          str
    timestamp:         str
    location:          str
    alert_type:        str          # composite | gas | heat | ppe | fatigue | hours
    severity_level:    str          # advisory | warning | high_alert | critical
    level_number:      int
    color_code:        str
    trigger_value:     float
    threshold_value:   float
    trigger_metric:    str
    recommended_action: str
    notify_list:       List[str]
    required_response_min: int
    additional_context: dict = field(default_factory=dict)
    acknowledged:      bool  = False
    acknowledged_by:   Optional[str] = None
    acknowledged_at:   Optional[str] = None


# ─────────────────────────────────────────────────────────
# ALERT ENGINE
# ─────────────────────────────────────────────────────────
class HSEAlertEngine:
    def __init__(self):
        self.alert_log:   List[HSEAlert] = []
        self.alert_count: int = 0

    def _new_id(self) -> str:
        self.alert_count += 1
        ts = datetime.now().strftime("%Y%m%d%H%M%S")
        return f"ALERT-{ts}-{self.alert_count:04d}"

    def _get_risk_level(self, risk_score: float) -> Optional[str]:
        th = THRESHOLDS["risk_score"]
        if risk_score >= th["critical"]:   return "critical"
        if risk_score >= th["high_alert"]: return "high_alert"
        if risk_score >= th["warning"]:    return "warning"
        if risk_score >= th["advisory"]:   return "advisory"
        return None

    def _emit(self, alert: HSEAlert):
        self.alert_log.append(alert)
        esc = ESCALATION_MATRIX[alert.severity_level]
        log.warning(
            f"[{esc['color']}] ALERT L{alert.level_number} | "
            f"{alert.location} | {alert.alert_type.upper()} | "
            f"{alert.trigger_metric}={alert.trigger_value} "
            f"(threshold={alert.threshold_value}) → {alert.recommended_action}"
        )

    # ── COMPOSITE RISK CHECK ──────────────────────────────
    def check_composite_risk(self, row: dict) -> Optional[HSEAlert]:
        level = self._get_risk_level(row.get("risk_score", 0))
        if level is None:
            return None
        esc = ESCALATION_MATRIX[level]
        alert = HSEAlert(
            alert_id=self._new_id(),
            timestamp=str(row.get("date", datetime.now().isoformat())),
            location=row.get("location", "Unknown"),
            alert_type="composite_risk",
            severity_level=level,
            level_number=esc["level"],
            color_code=esc["color"],
            trigger_value=row["risk_score"],
            threshold_value=THRESHOLDS["risk_score"][level],
            trigger_metric="risk_score",
            recommended_action=esc["action"],
            notify_list=esc["notify"],
            required_response_min=esc["response_min"],
            additional_context={
                "temperature":    row.get("temperature"),
                "PPE_compliance": row.get("PPE_compliance"),
                "worker_fatigue": row.get("worker_fatigue"),
                "working_hours":  row.get("working_hours"),
            },
        )
        self._emit(alert)
        return alert

    # ── GAS LEVEL CHECK ───────────────────────────────────
    def check_gas_levels(self, row: dict) -> Optional[HSEAlert]:
        h2s = row.get("gas_levels_H2S_ppm", 0)
        if h2s >= THRESHOLDS["gas_h2s_ppm"]["idlh"]:
            level, thresh = "critical", THRESHOLDS["gas_h2s_ppm"]["idlh"]
        elif h2s >= THRESHOLDS["gas_h2s_ppm"]["stel"]:
            level, thresh = "warning", THRESHOLDS["gas_h2s_ppm"]["stel"]
        else:
            return None
        esc = ESCALATION_MATRIX[level]
        return self._emit_and_return(
            row, "h2s_gas_level", level, esc, h2s, thresh, "gas_levels_H2S_ppm"
        )

    # ── HEAT CHECK ────────────────────────────────────────
    def check_temperature(self, row: dict) -> Optional[HSEAlert]:
        temp = row.get("temperature", 0)
        th   = THRESHOLDS["temperature_c"]
        if temp >= th["heat_emergency"]:
            level, thresh = "critical", th["heat_emergency"]
        elif temp >= th["heat_warning"]:
            level, thresh = "high_alert", th["heat_warning"]
        elif temp >= th["heat_advisory"]:
            level, thresh = "advisory", th["heat_advisory"]
        else:
            return None
        esc = ESCALATION_MATRIX[level]
        return self._emit_and_return(
            row, "heat_stress", level, esc, temp, thresh, "temperature_°C"
        )

    # ── PPE CHECK ─────────────────────────────────────────
    def check_ppe(self, row: dict) -> Optional[HSEAlert]:
        ppe = row.get("PPE_compliance", 100)
        th  = THRESHOLDS["ppe_compliance"]
        if ppe <= th["work_suspension"]:
            level, thresh = "high_alert", th["work_suspension"]
        elif ppe <= th["supervision_escalation"]:
            level, thresh = "warning", th["supervision_escalation"]
        else:
            return None
        esc = ESCALATION_MATRIX[level]
        return self._emit_and_return(
            row, "ppe_compliance", level, esc, ppe, thresh, "PPE_compliance_%"
        )

    # ── FATIGUE CHECK ─────────────────────────────────────
    def check_fatigue(self, row: dict) -> Optional[HSEAlert]:
        fatigue = row.get("worker_fatigue", 0)
        hours   = row.get("working_hours", 0)
        th_f    = THRESHOLDS["worker_fatigue"]
        th_h    = THRESHOLDS["working_hours"]

        if fatigue >= th_f["stop_work"] or hours >= th_h["fatigue_critical"]:
            level, thresh = "high_alert", th_f["stop_work"]
        elif fatigue >= th_f["mandatory_rest"] or hours >= th_h["overtime_flag"]:
            level, thresh = "warning", th_f["mandatory_rest"]
        else:
            return None
        esc = ESCALATION_MATRIX[level]
        return self._emit_and_return(
            row, "worker_fatigue", level, esc,
            round(max(fatigue, hours), 2), thresh, "fatigue_score"
        )

    def _emit_and_return(self, row, alert_type, level, esc, val, thresh, metric):
        alert = HSEAlert(
            alert_id=self._new_id(),
            timestamp=str(row.get("date", datetime.now().isoformat())),
            location=row.get("location", "Unknown"),
            alert_type=alert_type,
            severity_level=level,
            level_number=esc["level"],
            color_code=esc["color"],
            trigger_value=val,
            threshold_value=thresh,
            trigger_metric=metric,
            recommended_action=esc["action"],
            notify_list=esc["notify"],
            required_response_min=esc["response_min"],
        )
        self._emit(alert)
        return alert

    # ── FULL ROW SCAN ─────────────────────────────────────
    def scan_row(self, row: dict) -> List[HSEAlert]:
        alerts = []
        for check_fn in [
            self.check_composite_risk,
            self.check_gas_levels,
            self.check_temperature,
            self.check_ppe,
            self.check_fatigue,
        ]:
            result = check_fn(row)
            if result:
                alerts.append(result)
        return alerts

    # ── BATCH SCAN ────────────────────────────────────────
    def scan_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        log.info(f"Scanning {len(df):,} records for HSE alerts …")
        all_alerts = []
        for _, row in df.iterrows():
            alerts = self.scan_row(row.to_dict())
            all_alerts.extend(alerts)

        if all_alerts:
            alert_df = pd.DataFrame([asdict(a) for a in all_alerts])
            alert_df.to_csv(os.path.join(LOG_DIR, "alert_log.csv"), index=False)
            log.info(f"✅ {len(alert_df):,} alerts generated and saved → reports/alert_log.csv")
            self._print_alert_summary(alert_df)
            return alert_df
        else:
            log.info("No alerts triggered.")
            return pd.DataFrame()

    def _print_alert_summary(self, alert_df: pd.DataFrame):
        print("\n" + "=" * 55)
        print("ALERT SUMMARY")
        print("=" * 55)
        summary = (alert_df.groupby(["severity_level", "alert_type"])
                   .size().reset_index(name="count")
                   .sort_values(["severity_level", "count"], ascending=[True, False]))
        print(summary.to_string(index=False))
        print(f"\nTotal alerts:    {len(alert_df):,}")
        print(f"Critical alerts: {(alert_df['level_number'] == 4).sum():,}")
        print(f"High alerts:     {(alert_df['level_number'] == 3).sum():,}")
        print(f"Unique locations: {alert_df['location'].nunique()}")

    # ── ACKNOWLEDGEMENT ───────────────────────────────────
    def acknowledge(self, alert_id: str, by: str):
        for a in self.alert_log:
            if a.alert_id == alert_id:
                a.acknowledged    = True
                a.acknowledged_by = by
                a.acknowledged_at = datetime.now().isoformat()
                log.info(f"Alert {alert_id} acknowledged by {by}")
                return
        log.warning(f"Alert {alert_id} not found")


# ─────────────────────────────────────────────────────────
# REAL-TIME EVALUATOR  (for Streamlit integration)
# ─────────────────────────────────────────────────────────
def evaluate_conditions(conditions: dict) -> dict:
    """
    Single-row alert evaluation — used by the Streamlit web app.
    Returns human-readable alert messages and recommendations.
    """
    engine = HSEAlertEngine()
    alerts = engine.scan_row(conditions)

    if not alerts:
        return {
            "status":   "SAFE",
            "level":    0,
            "color":    "GREEN",
            "messages": ["All conditions within acceptable limits. Continue monitoring."],
            "actions":  ["Maintain current safety protocols."],
        }

    # Return highest-level alert
    top = max(alerts, key=lambda a: a.level_number)
    messages = [
        f"[{a.alert_type.upper()}] {a.trigger_metric}={a.trigger_value} "
        f"exceeds threshold {a.threshold_value}"
        for a in alerts
    ]
    return {
        "status":   top.severity_level.upper().replace("_", " "),
        "level":    top.level_number,
        "color":    top.color_code,
        "messages": messages,
        "actions":  [top.recommended_action],
        "notify":   top.notify_list,
        "response_window_min": top.required_response_min,
    }


# ─────────────────────────────────────────────────────────
# DEMO RUN
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    DATA_PATH = os.path.join(BASE, "data", "processed", "hse_dataset.csv")
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    # Scan high-risk subset for demo
    high_risk = df[df["risk_score"] > 70].head(200)

    engine = HSEAlertEngine()
    alert_df = engine.scan_dataset(high_risk)

    print("\nSample real-time evaluation:")
    sample_conditions = {
        "date":              "2024-07-15",
        "location":          "Ruwais Refinery (UAE)",
        "risk_score":        82,
        "temperature":       47.5,
        "PPE_compliance":    61,
        "worker_fatigue":    8.8,
        "gas_levels_H2S_ppm": 22,
        "working_hours":     13,
    }
    result = evaluate_conditions(sample_conditions)
    print(json.dumps(result, indent=2))
