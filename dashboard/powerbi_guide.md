# Power BI Dashboard — Gulf HSE AI Platform
## Setup Guide & DAX Measures

---

## Data Sources

Connect Power BI to these CSV files:

| File | Table Name |
|---|---|
| `data/processed/hse_dataset.csv` | HSEData |
| `data/processed/kpi_monthly.csv` | KPIMonthly |
| `reports/alert_log.csv` | AlertLog |
| `reports/nlp_analysis_results.csv` | NLPResults |

---

## Page 1: Executive Summary

### KPI Cards (Card Visual)

```dax
TRIR (Current Month) =
VAR LastMonth = LASTDATE(KPIMonthly[period])
RETURN
CALCULATE(AVERAGE(KPIMonthly[TRIR]), KPIMonthly[period] = LastMonth)

LTIFR (Current Month) =
VAR LastMonth = LASTDATE(KPIMonthly[period])
RETURN
CALCULATE(AVERAGE(KPIMonthly[LTIFR]), KPIMonthly[period] = LastMonth)

YTD Incidents =
CALCULATE(SUM(HSEData[incident_occurred]),
    YEAR(HSEData[date]) = YEAR(TODAY()))

Near Miss Ratio =
DIVIDE(SUM(HSEData[near_miss]), SUM(HSEData[incident_occurred]), 0)
```

### TRIR vs Benchmark (Line Chart)

- X-axis: KPIMonthly[period]
- Y-axis: KPIMonthly[TRIR]
- Add Constant Line: 0.45 (GCC avg), 0.21 (ADNOC), 0.14 (Saudi Aramco)
- Series: Average of TRIR grouped by period

---

## Page 2: Risk Heatmap

### Heatmap Matrix (Matrix Visual)

- Rows: HSEData[location]
- Columns: HSEData[month] (formatted as month name)
- Values: Average of HSEData[risk_score]

### Conditional Formatting for Heatmap

```
Rules:
  risk_score < 20  → Background: #D5F5E3 (Green)
  risk_score 20-40 → Background: #FDEBD0 (Light Orange)
  risk_score 40-60 → Background: #FAD7A0 (Orange)
  risk_score 60-80 → Background: #F1948A (Red)
  risk_score > 80  → Background: #C0392B (Dark Red)
```

### Risk Score Gauge (Gauge Visual)

```dax
Current Avg Risk =
CALCULATE(AVERAGE(HSEData[risk_score]),
    HSEData[date] = MAX(HSEData[date]))
```

---

## Page 3: Incident Deep-Dive

### Incident Type Bar Chart

- X-axis: HSEData[incident_type]
- Y-axis: Count of incident_occurred
- Filter: incident_occurred = 1
- Sort: Descending by count

### LTI Timeline (Line Chart)

```dax
Monthly LTI Count =
CALCULATE(SUM(HSEData[LTI]),
    DATESMTD(HSEData[date]))
```

### Severity Distribution (Donut Chart)

- Values: Count of HSEData[risk_category]
- Legend: HSEData[risk_category]
- Custom colours: Low=#27AE60, Medium=#F39C12, High=#E67E22, Very High=#E74C3C, Critical=#8E1A1A

---

## Page 4: Site Performance Scorecard

### Site RAG Table (Table Visual with Conditional Formatting)

Columns to include:
- location
- Average risk_score → Conditional format (Green/Amber/Red)
- Sum of incident_occurred
- Sum of LTI
- Average TRIR from KPIMonthly
- Average LTIFR from KPIMonthly

```dax
Site Risk Rating =
SWITCH(
    TRUE(),
    AVERAGE(HSEData[risk_score]) < 40, "LOW",
    AVERAGE(HSEData[risk_score]) < 60, "MEDIUM",
    AVERAGE(HSEData[risk_score]) < 75, "HIGH",
    "CRITICAL"
)
```

### PPE Compliance Trend

- X-axis: HSEData[date] (by month)
- Y-axis: Average of HSEData[PPE_compliance]
- Add Reference Line: 80% (minimum acceptable)
- Series: Slicer by location

---

## Page 5: Predictive Insights

### Alert Distribution (Stacked Bar)

- X-axis: AlertLog[severity_level]
- Y-axis: Count of alert_id
- Legend: AlertLog[alert_type]

### Alert Timeline (Area Chart)

```dax
Daily Alert Count =
COUNTROWS(FILTER(AlertLog,
    AlertLog[timestamp] = SELECTEDVALUE(AlertLog[timestamp])))
```

### Top Risk Sites (Treemap)

- Group: HSEData[location]
- Size: Average of HSEData[risk_score]
- Color saturation: Sum of incident_occurred

---

## Slicers to Add on All Pages

1. Country (UAE / KSA)
2. Date Range
3. Work Category
4. Risk Category
5. Shift (Day / Night / Rotating)

---

## Deployment Options

| Option | Steps |
|---|---|
| **Power BI Desktop** | Open .pbix, refresh data source to CSVs |
| **Power BI Service** | Publish workspace, schedule data refresh |
| **Embedded API** | Use Power BI Embedded with Azure AD token |
| **PDF Export** | File → Export → PDF for management reports |

---

## Refresh Schedule

Recommended: **Daily at 06:00 GST** (before day shift begins)

Data gateway required if data remains on local server.
Power BI Service Premium needed for hourly refresh.

---

*Dashboard aligned to ADNOC HSE Dashboard standards and GCC industry KPI reporting.*
