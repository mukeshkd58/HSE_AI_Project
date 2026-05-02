# ⛑️ AI-Based Predictive Safety & Risk Management System
## Gulf Region — Oil & Gas · Mining · Construction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-1B4F72?style=flat-square&logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
[![Standard: ISO 45001](https://img.shields.io/badge/Standard-ISO%2045001-orange?style=flat-square)]()
[![Region: GCC](https://img.shields.io/badge/Region-UAE%20%7C%20KSA-red?style=flat-square)]()

---

## 📌 Executive Summary

This project delivers a **production-grade, AI-powered HSE platform** designed specifically for high-hazard industrial operations in the **UAE and Saudi Arabia**. It predicts accident probability in real time, extracts root causes from incident reports using NLP, and triggers multi-level safety alerts — all aligned to **ADNOC, Saudi Aramco, and ISO 45001 HSE standards**.

---

## 🏭 Business Problem

The Gulf's Oil & Gas, Mining, and Construction sectors account for a disproportionate share of global occupational fatalities. Key challenges include:

| Challenge | Gulf-Specific Context |
|---|---|
| Extreme heat (up to 52°C) | Heat stress accounts for ~30% of Gulf site incidents |
| H2S exposure in O&G operations | OSHA STEL (15 ppm) frequently breached in confined spaces |
| High workforce turnover | 70-80% expatriate workforce, variable training levels |
| Multi-contractor environments | PTW/LOTO failures are top root causes |
| Regulatory pressure | UAE OSH Law 2023, KSA Vision 2030 safety mandates |

**Without predictive capability**, HSE teams react *after* harm occurs. This system shifts from **reactive reporting** to **proactive prevention**.

---

## 🎯 Project Objectives

1. Predict incident probability with ≥75% AUC before a shift begins
2. Automate root-cause extraction from free-text incident reports
3. Trigger tiered alerts when composite risk exceeds defined thresholds
4. Provide a deployable web interface for field HSE officers
5. Benchmark KPIs (TRIR, LTIFR) against GCC industry standards

---

## 📁 Project Structure

```
hse_ai_project/
│
├── data/
│   ├── scraper.py               # Real data: HSE UK + OSHA public APIs
│   ├── synthetic_generator.py   # 18-month Gulf-calibrated dataset (4,320 rows)
│   ├── raw/                     # Scraped raw data (hse_uk_raw.csv, osha_raw.csv)
│   └── processed/               # Cleaned dataset + KPI monthly summaries
│
├── eda/
│   └── exploratory_analysis.py  # 8 publication-quality EDA figures
│
├── models/
│   ├── train_models.py          # RF + XGBoost + Logistic Regression pipeline
│   └── saved/                   # Serialised models (.joblib) + metadata.json
│
├── nlp/
│   └── incident_nlp.py          # Root-cause extractor + severity classifier + NER
│
├── alerts/
│   └── alert_system.py          # 4-level alert engine + real-time evaluator
│
├── app/
│   └── streamlit_app.py         # Full multi-page Streamlit web application
│
├── dashboard/
│   └── powerbi_guide.md         # Power BI dashboard setup & DAX measures
│
├── reports/
│   ├── figures/                 # All EDA + ML visualisation outputs
│   ├── statistical_summary.csv
│   ├── model_comparison.csv
│   ├── nlp_analysis_results.csv
│   └── alert_log.csv
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Description

**Source:** Real data from HSE UK + OSHA public APIs, augmented with Gulf-calibrated synthetic data.

| Column | Type | Description |
|---|---|---|
| `date` | datetime | Observation date (Jan 2023 – Jun 2024) |
| `location` | str | Site name (UAE/KSA: Ruwais, Jubail, etc.) |
| `incident_type` | str | Type of incident or hazard category |
| `incident_occurred` | int (0/1) | Recordable incident flag |
| `near_miss` | int (0/1) | Near-miss event flag |
| `LTI` | int (0/1) | Lost Time Injury flag |
| `PPE_compliance` | float | PPE usage rate (%) |
| `worker_fatigue` | float | Fatigue index 0–10 |
| `temperature` | float | Ambient temp °C (Gulf seasonal curve) |
| `gas_levels_H2S_ppm` | float | H2S concentration (OSHA STEL: 15 ppm) |
| `working_hours` | float | Shift duration in hours |
| `equipment_condition` | str | Excellent / Good / Fair / Poor / Critical |
| `risk_score` | float | Composite risk 0–100 (ADNOC matrix aligned) |
| `risk_category` | str | Low / Medium / High / Very High / Critical |
| `TRIR` | float | Total Recordable Incident Rate (per 200k hrs) |
| `LTIFR` | float | Lost Time Injury Frequency Rate (per 1M hrs) |

**Calibration sources:**
- ADNOC Sustainability Reports 2019–2023
- Saudi Aramco Sustainability Reports 2019–2023
- HSE UK Annual Statistics 2022/23
- OSHA Severe Injury Records 2022–2023
- ILO Gulf Labour Market Reports

---

## 🤖 Machine Learning

### Models Trained

| Model | Use Case | Class Imbalance Handling |
|---|---|---|
| Logistic Regression | Baseline, interpretable | `class_weight="balanced"` |
| Random Forest | Non-linear risk patterns | `class_weight="balanced"` |
| XGBoost | High-performance, feature interactions | `scale_pos_weight` |

### Feature Engineering

- `temp_ppe_interact` — temperature × (1 - PPE compliance): captures heat-compliance coupling
- `fatigue_overtime` — fatigue × overtime hours: compound risk driver
- `is_summer` — binary flag for peak heat season (Jun–Aug)
- `is_night` — binary flag for night-shift operations
- 30-day rolling near-miss count per site

### Temporal Validation

Strict temporal train/test split (last 3 months held out) prevents data leakage — consistent with production deployment where predictions precede events.

---

## 🔤 NLP Module

### Capabilities

| Function | Method |
|---|---|
| Root-cause extraction | Rule-based keyword taxonomy (ICAM/Bow-tie aligned) |
| Incident severity classification | TF-IDF + Logistic Regression |
| Named-entity recognition | Custom regex NER (time, temperature, gas, equipment, PPE) |
| Report summarisation | Sentence frequency scoring |
| Word-cloud visualisation | Term-frequency with domain stopwords |

### Root-Cause Taxonomy (ISO 45001 / ICAM aligned)

- Isolation / LOTO Failure
- Permit-to-Work Failure
- Heat Stress
- Dropped Object / DROPS
- Communication Breakdown
- PPE Inadequacy
- Supervision Gap
- Procedure Non-Compliance
- Equipment / Mechanical Failure
- Chemical / Gas Exposure

---

## 🚨 Alert System

### Alert Levels (ADNOC Risk Matrix Aligned)

| Level | Colour | Risk Score | Trigger | Action |
|---|---|---|---|---|
| 1 Advisory | 🟡 YELLOW | 40–59 | Supervisor | Increase monitoring. Review JSA. |
| 2 Warning | 🟠 ORANGE | 60–74 | Superintendent + HSE | Stop non-critical work. Deploy HSE. |
| 3 High Alert | 🔴 RED | 75–89 | Site Manager + ERT | Suspend task. Emergency standby. |
| 4 Critical | 🟣 PURPLE | ≥ 90 | Stop Work Authority | Evacuate. Activate ERP. |

### Standalone Triggers (regardless of composite score)

| Trigger | Threshold | Action |
|---|---|---|
| H2S > OSHA STEL | 15 ppm | Mandatory evacuation |
| H2S > IDLH | 100 ppm | Critical — Emergency services |
| Temperature | > 46°C | Heat emergency protocol |
| PPE compliance | < 65% | Immediate supervision escalation |
| Worker fatigue | > 8.5/10 | Mandatory rest break |
| Working hours | > 14 | Fatigue-critical stop |

---

## 📊 Power BI Dashboard

Five dashboard pages (see `dashboard/powerbi_guide.md`):

1. **Executive Summary** — TRIR, LTIFR, Near-Miss trend vs GCC benchmarks
2. **Risk Heatmap** — Month × Site matrix, drill-down to work category
3. **Incident Deep-Dive** — Type breakdown, root-cause frequency, LTI timeline
4. **Site Performance** — Location-level scorecard with RAG rating
5. **Predictive Insights** — AI risk score feed, alert status, 30-day forecast

---

## 🌐 Streamlit Web App — Pages

| Page | Description |
|---|---|
| 🏠 Overview | KPI summary, incident trends, risk distribution |
| ⚠️ Risk Predictor | Real-time risk scoring + ML prediction + alert output |
| 📊 EDA Explorer | Interactive charts + all generated figures |
| 🤖 NLP Analyser | Incident report analysis: root causes, entities, severity |
| 🚨 Alert Monitor | Live alert log, severity breakdown, site map |
| 📈 KPI Tracker | TRIR/LTIFR trends vs benchmarks, filterable by site |

---

## 🔧 Installation & Deployment

### 1. Clone & Install

```bash
git clone https://github.com/your-org/gulf-hse-ai
cd gulf-hse-ai
pip install -r requirements.txt
```

### 2. Data Pipeline

```bash
python data/scraper.py          # Collect real HSE data
python data/synthetic_generator.py   # Generate & augment dataset
```

### 3. EDA

```bash
python eda/exploratory_analysis.py   # Produces 8 figures in reports/figures/
```

### 4. Model Training

```bash
python models/train_models.py        # Train RF, XGBoost, LR + save models
```

### 5. NLP Analysis

```bash
python nlp/incident_nlp.py           # Analyse incident reports
```

### 6. Alert Demo

```bash
python alerts/alert_system.py        # Run alert engine on dataset
```

### 7. Launch Web App

```bash
streamlit run app/streamlit_app.py
# → http://localhost:8501
```

### 8. Docker Deployment (Optional)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t gulf-hse-ai .
docker run -p 8501:8501 gulf-hse-ai
```

---

## 📋 Requirements

```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
xgboost>=2.0.0
streamlit>=1.28.0
plotly>=5.17.0
requests>=2.31.0
beautifulsoup4>=4.12.0
wordcloud>=1.9.0
joblib>=1.3.0
openpyxl>=3.1.0
```

---

## 📏 Key HSE Metrics — Formulae

| Metric | Formula |
|---|---|
| TRIR | (Recordable Incidents × 200,000) ÷ Man-Hours |
| LTIFR | (LTIs × 1,000,000) ÷ Man-Hours |
| Severity Rate | (Days Lost × 200,000) ÷ Man-Hours |
| Near-Miss Ratio | Near Misses ÷ Recordable Incidents |

**GCC Industry Benchmarks (2023):**
- TRIR: 0.45 (industry avg) | ADNOC: 0.21 | Saudi Aramco: 0.14
- LTIFR: 0.20 (industry avg) | ADNOC: 0.08 | Saudi Aramco: 0.05

---

## 🛡️ Standards Alignment

| Standard | Application |
|---|---|
| ISO 45001:2018 | Overall OHSMS framework |
| ADNOC HSE Management System | Gulf O&G operations |
| Saudi Aramco GPHE | Process hazard and energy isolation |
| OSHA 29 CFR 1910 | Gas exposure limits (H2S STEL/IDLH) |
| ILO SafeWork Guidelines | Workforce protection standards |

---

## 👤 Author & Contact

**Mukesh** — Senior HSE Engineer & Data Scientist  
MSc Geoenergy · NEBOSH IGC · ISO 45001 Lead Implementer  
*Available for HSE AI consulting — UAE, KSA, European markets*

---

## 📄 License

MIT License — free for commercial and research use with attribution.

---

*"Safety is not a priority that can be traded off against production — it is a non-negotiable value."*  
— ADNOC HSE Golden Rules
