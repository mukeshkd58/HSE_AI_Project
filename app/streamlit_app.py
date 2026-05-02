"""
============================================================
HSE AI PROJECT — Streamlit Web Application
============================================================
Run:  streamlit run app/streamlit_app.py

Pages:
  1. 🏠 Overview Dashboard
  2. ⚠️  Real-time Risk Predictor
  3. 📊 EDA Explorer
  4. 🤖 NLP Incident Analyser
  5. 🚨 Alert Monitor
  6. 📈 KPI Tracker
"""

import os, sys, json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, date

# ── Path setup ────────────────────────────────────────────
APP_DIR  = os.path.dirname(__file__)
BASE_DIR = os.path.dirname(APP_DIR)
sys.path.insert(0, BASE_DIR)

DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "hse_dataset.csv")
KPI_PATH  = os.path.join(BASE_DIR, "data", "processed", "kpi_monthly.csv")
MDL_DIR   = os.path.join(BASE_DIR, "models", "saved")
NLP_PATH  = os.path.join(BASE_DIR, "reports", "nlp_analysis_results.csv")
FIG_DIR   = os.path.join(BASE_DIR, "reports", "figures")

# ── Streamlit config ──────────────────────────────────────
st.set_page_config(
    page_title="Gulf HSE AI Platform",
    page_icon="⛑️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Styling ───────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stSidebar"] { background: #1B2631; }
    [data-testid="stSidebar"] * { color: #ECF0F1 !important; }
    .metric-card {
        background: #1B2631; border-radius: 10px; padding: 18px;
        border-left: 5px solid #E74C3C; margin-bottom: 10px;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #E74C3C; }
    .metric-label { font-size: 0.85rem; color: #95A5A6; text-transform: uppercase; }
    .alert-critical { background:#4A1111; border-left:5px solid #E74C3C; padding:12px; border-radius:8px; }
    .alert-warning  { background:#4A3000; border-left:5px solid #F39C12; padding:12px; border-radius:8px; }
    .alert-safe     { background:#0D3B1A; border-left:5px solid #27AE60; padding:12px; border-radius:8px; }
    .section-header { font-size: 1.4rem; font-weight: 700; color: #1B4F72;
                      border-bottom: 2px solid #1B4F72; padding-bottom: 6px; margin: 20px 0; }
</style>
""", unsafe_allow_html=True)


# ── Data loaders ──────────────────────────────────────────
@st.cache_data
def load_data():
    df  = pd.read_csv(DATA_PATH, parse_dates=["date"])
    kpi = pd.read_csv(KPI_PATH)
    return df, kpi


@st.cache_resource
def load_models():
    from joblib import load
    try:
        rf  = load(os.path.join(MDL_DIR, "random_forest.joblib"))
        xgb = load(os.path.join(MDL_DIR, "xgboost.joblib"))
        lr  = load(os.path.join(MDL_DIR, "logistic_regression.joblib"))
        scaler = load(os.path.join(MDL_DIR, "scaler.joblib"))
        with open(os.path.join(MDL_DIR, "metadata.json")) as f:
            meta = json.load(f)
        return {"Random Forest": rf, "XGBoost": xgb,
                "Logistic Regression": lr}, scaler, meta
    except Exception as e:
        return None, None, None


# ── SIDEBAR ───────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/HSE%20AI%20Platform-v1.0-1B4F72?style=for-the-badge",
             use_container_width=True)
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠 Overview", "⚠️ Risk Predictor", "📊 EDA Explorer",
         "🤖 NLP Analyser", "🚨 Alert Monitor", "📈 KPI Tracker"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("""
    **Project:** AI-Based Predictive Safety  
    **Version:** 1.0.0  
    **Region:** UAE & KSA  
    **Standard:** ISO 45001 / ADNOC HSE  
    """)

df, kpi = load_data()
models, scaler, meta = load_models()


# ════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW DASHBOARD
# ════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("⛑️ Gulf HSE AI Platform")
    st.caption("AI-Based Predictive Safety & Risk Management — Oil & Gas / Mining / Construction")
    st.markdown("---")

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    total_inc  = df["incident_occurred"].sum()
    total_lti  = df["LTI"].sum()
    total_nm   = df["near_miss"].sum()
    avg_risk   = df["risk_score"].mean()
    avg_trir   = kpi["TRIR"].mean()

    c1.metric("Total Recordables", f"{int(total_inc):,}")
    c2.metric("Lost Time Injuries", f"{int(total_lti):,}")
    c3.metric("Near Misses", f"{int(total_nm):,}")
    c4.metric("Avg Risk Score", f"{avg_risk:.1f}/100")
    c5.metric("Avg TRIR", f"{avg_trir:.3f}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    # Monthly incidents trend
    with col1:
        st.markdown('<div class="section-header">Monthly Incident Trend</div>', unsafe_allow_html=True)
        monthly = df.groupby(df["date"].dt.to_period("M")).agg(
            incidents=("incident_occurred","sum"),
            near_misses=("near_miss","sum"),
        ).reset_index()
        monthly["date_str"] = monthly["date"].astype(str)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly["date_str"], y=monthly["incidents"],
                                 name="Recordable Incidents", line=dict(color="#E74C3C", width=2.5),
                                 fill="tozeroy", fillcolor="rgba(231,76,60,0.12)"))
        fig.add_trace(go.Bar(x=monthly["date_str"], y=monthly["near_misses"],
                             name="Near Misses", marker_color="#F39C12", opacity=0.6))
        fig.update_layout(height=350, legend=dict(orientation="h", y=1.1),
                          plot_bgcolor="#FAFAFA", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    # Risk distribution
    with col2:
        st.markdown('<div class="section-header">Risk Score Distribution by Site</div>', unsafe_allow_html=True)
        fig2 = px.box(df, x="location", y="risk_score",
                      color="country", color_discrete_map={"UAE":"#1B4F72","KSA":"#C0392B"},
                      labels={"location":"Site","risk_score":"Risk Score","country":"Country"})
        fig2.update_xaxes(tickangle=30)
        fig2.add_hline(y=60, line_dash="dash", line_color="red",
                       annotation_text="High Risk Threshold")
        fig2.update_layout(height=350, plot_bgcolor="#FAFAFA", paper_bgcolor="white")
        st.plotly_chart(fig2, use_container_width=True)

    # Incident types pie
    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Incident Type Breakdown</div>', unsafe_allow_html=True)
        inc_types = df[df["incident_occurred"]==1]["incident_type"].value_counts().head(8)
        fig3 = px.pie(values=inc_types.values, names=inc_types.index,
                      color_discrete_sequence=px.colors.qualitative.Set2,
                      hole=0.4)
        fig3.update_layout(height=320)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Risk Category Distribution</div>', unsafe_allow_html=True)
        risk_dist = df["risk_category"].value_counts()
        order = ["Low","Medium","High","Very High","Critical"]
        risk_dist = risk_dist.reindex([o for o in order if o in risk_dist.index])
        colors = ["#27AE60","#F39C12","#E67E22","#E74C3C","#8E1A1A"]
        fig4 = go.Figure(go.Bar(
            y=risk_dist.index, x=risk_dist.values,
            orientation="h",
            marker_color=colors[:len(risk_dist)],
        ))
        fig4.update_layout(height=320, plot_bgcolor="#FAFAFA")
        st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════════════════════
# PAGE 2: REAL-TIME RISK PREDICTOR
# ════════════════════════════════════════════════════════════
elif page == "⚠️ Risk Predictor":
    st.title("⚠️ Real-Time HSE Risk Predictor")
    st.caption("Enter current site conditions to generate a live risk assessment.")
    st.markdown("---")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Site Conditions")
        location = st.selectbox("Site Location", options=df["location"].unique())
        work_cat = st.selectbox("Work Category", options=df["work_category"].unique())
        shift    = st.selectbox("Shift", ["Day (06:00-18:00)", "Night (18:00-06:00)", "Rotating"])
        temp     = st.slider("Ambient Temperature (°C)", 15.0, 52.0, 38.0, 0.5)
        ppe      = st.slider("PPE Compliance (%)", 40.0, 100.0, 85.0, 1.0)

    with col2:
        st.subheader("Worker & Equipment Status")
        fatigue   = st.slider("Worker Fatigue Score (0-10)", 0.0, 10.0, 4.0, 0.1)
        gas_h2s   = st.slider("H2S Gas Level (ppm)", 0.0, 150.0, 2.0, 0.5)
        hours     = st.slider("Working Hours", 6.0, 16.0, 10.0, 0.5)
        eq_cond   = st.selectbox("Equipment Condition", ["Excellent","Good","Fair","Poor","Critical"])
        supervision = st.slider("Supervision Level (1=Low, 5=High)", 1, 5, 3)
        nm_30d    = st.number_input("Near Misses (last 30 days)", 0, 30, 2)

    st.markdown("---")

    if st.button("🔍 CALCULATE RISK & GENERATE ALERT", use_container_width=True, type="primary"):
        # Compute risk score
        eq_enc = {"Excellent":0,"Good":1,"Fair":2,"Poor":3,"Critical":4}
        loc_enc = {loc: i for i, loc in enumerate(sorted(df["location"].unique()))}
        wc_enc  = {wc: i for i, wc in enumerate(sorted(df["work_category"].unique()))}
        is_summer = 1 if datetime.now().month in [6,7,8] else 0
        is_night  = 1 if "Night" in shift else 0
        temp_ppe_interact = temp * (100 - ppe) / 100
        fatigue_overtime  = fatigue * max(0, hours - 8)

        # Composite risk score (rule-based for real-time feedback)
        risk = 0
        if temp > 45: risk += 25
        elif temp > 40: risk += 15
        elif temp > 35: risk += 8
        risk += (100 - ppe) * 0.25
        risk += fatigue * 3
        if gas_h2s > 50: risk += 20
        elif gas_h2s > 15: risk += 10
        if hours > 12: risk += 10
        elif hours > 10: risk += 5
        risk += {"Excellent":0,"Good":2,"Fair":8,"Poor":18,"Critical":30}[eq_cond]
        risk += nm_30d * 4
        risk = min(100, max(0, risk))

        # ML prediction
        feature_vec = np.array([[
            temp, ppe, fatigue, gas_h2s, hours, supervision,
            nm_30d, eq_enc[eq_cond],
            loc_enc.get(location, 0), wc_enc.get(work_cat, 0),
            is_summer, is_night, temp_ppe_interact, fatigue_overtime
        ]])

        ml_proba = None
        if models and scaler:
            try:
                feat_sc = scaler.transform(feature_vec)
                preds = {}
                for mname, model in models.items():
                    if "Logistic" in mname:
                        prob = model.predict_proba(feat_sc)[0][1]
                    else:
                        prob = model.predict_proba(feature_vec)[0][1]
                    preds[mname] = round(prob * 100, 1)
                ml_proba = preds
            except Exception:
                pass

        # Alert logic
        from alerts.alert_system import evaluate_conditions
        alert_result = evaluate_conditions({
            "risk_score": risk,
            "temperature": temp,
            "PPE_compliance": ppe,
            "worker_fatigue": fatigue,
            "gas_levels_H2S_ppm": gas_h2s,
            "working_hours": hours,
        })

        # Display results
        col_r1, col_r2, col_r3 = st.columns(3)
        col_r1.metric("Composite Risk Score", f"{risk:.1f}/100",
                      delta="HIGH" if risk > 60 else "MODERATE" if risk > 40 else "LOW",
                      delta_color="inverse")
        if ml_proba:
            col_r2.metric("RF Incident Probability", f"{ml_proba.get('Random Forest',0):.1f}%")
            col_r3.metric("XGB Incident Probability", f"{ml_proba.get('XGBoost',0):.1f}%")

        # Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=risk,
            delta={"reference": 40, "increasing": {"color": "red"}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": "#E74C3C" if risk > 60 else "#F39C12" if risk > 40 else "#27AE60"},
                "steps": [
                    {"range": [0,  20], "color": "#D5F5E3"},
                    {"range": [20, 40], "color": "#FDEBD0"},
                    {"range": [40, 60], "color": "#FAD7A0"},
                    {"range": [60, 80], "color": "#F1948A"},
                    {"range": [80,100], "color": "#C0392B"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "value": 60},
            },
            title={"text": "RISK SCORE"},
        ))
        fig_gauge.update_layout(height=280)
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Alert banner
        color_map = {
            "GREEN":  "alert-safe",
            "YELLOW": "alert-warning",
            "ORANGE": "alert-warning",
            "RED":    "alert-critical",
            "PURPLE": "alert-critical",
        }
        css_class = color_map.get(alert_result["color"], "alert-safe")
        alert_html = f"""
        <div class="{css_class}">
        <h3>🚨 {alert_result['status']} — Level {alert_result['level']}</h3>
        <p><strong>Action:</strong> {' '.join(alert_result['actions'])}</p>
        <p><strong>Triggered by:</strong></p>
        <ul>{"".join(f'<li>{m}</li>' for m in alert_result['messages'])}</ul>
        {"<p><strong>Notify:</strong> " + ", ".join(alert_result.get("notify",[])) + "</p>" if alert_result.get("notify") else ""}
        </div>
        """
        st.markdown(alert_html, unsafe_allow_html=True)

        # Safety recommendations
        st.subheader("Safety Recommendations")
        recs = []
        if temp > 40:   recs.append("🌡️ Implement heat-stress management plan: hydration schedule, cool rest areas, WBGT monitoring")
        if ppe < 80:    recs.append("🦺 Immediate PPE compliance drive: toolbox talk, supervisor checks, disciplinary action for non-compliance")
        if gas_h2s > 15: recs.append("☠️ H2S exceeds OSHA STEL: issue SCBAs, verify gas detection calibration, review area ventilation")
        if fatigue > 7: recs.append("😴 Worker fatigue critical: enforce mandatory rest break, consider shift rotation")
        if hours > 12:  recs.append("⏰ Overtime exceeds limit: reschedule non-critical tasks, review work-rest schedule")
        if eq_cond in ["Poor","Critical"]: recs.append("🔧 Equipment deficiency: raise maintenance work order, consider plant shutdown if critical")
        if nm_30d > 3:  recs.append("⚡ Near-miss surge: conduct root-cause analysis, increase inspection frequency")
        if not recs:    recs.append("✅ All parameters within acceptable range. Continue normal operations with standard monitoring.")

        for r in recs:
            st.markdown(f"- {r}")


# ════════════════════════════════════════════════════════════
# PAGE 3: EDA EXPLORER
# ════════════════════════════════════════════════════════════
elif page == "📊 EDA Explorer":
    st.title("📊 Exploratory Data Analysis")

    tab1, tab2, tab3 = st.tabs(["Distribution", "Correlations", "Time Series"])

    with tab1:
        col = st.selectbox("Select variable", ["risk_score","temperature","PPE_compliance",
                                                "worker_fatigue","gas_levels_H2S_ppm","working_hours"])
        fig = px.histogram(df, x=col, color="country",
                           barmode="overlay", nbins=40,
                           color_discrete_map={"UAE":"#1B4F72","KSA":"#C0392B"})
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        num_cols = ["risk_score","temperature","PPE_compliance","worker_fatigue",
                    "gas_levels_H2S_ppm","working_hours","incident_occurred","near_miss"]
        corr = df[num_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn_r",
                        zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        metric = st.selectbox("Metric", ["risk_score","temperature","PPE_compliance","incident_occurred"])
        group  = st.selectbox("Group by", ["All sites"] + list(df["location"].unique()))
        df2 = df if group == "All sites" else df[df["location"] == group]
        ts = df2.groupby("date")[metric].mean().reset_index()
        fig = px.line(ts, x="date", y=metric, title=f"{metric} over time — {group}")
        st.plotly_chart(fig, use_container_width=True)

    # Show figures from disk
    st.subheader("Generated Analysis Figures")
    fig_files = sorted([f for f in os.listdir(FIG_DIR) if f.endswith(".png")])
    cols = st.columns(2)
    for i, fname in enumerate(fig_files[:8]):
        with cols[i % 2]:
            st.image(os.path.join(FIG_DIR, fname), use_container_width=True,
                     caption=fname.replace("_"," ").replace(".png",""))


# ════════════════════════════════════════════════════════════
# PAGE 4: NLP ANALYSER
# ════════════════════════════════════════════════════════════
elif page == "🤖 NLP Analyser":
    st.title("🤖 NLP Incident Report Analyser")
    st.caption("Enter an incident description to extract root causes, entities, and predicted severity.")

    text_input = st.text_area(
        "Incident Description",
        height=180,
        placeholder="Describe the incident in detail — location, activity, persons involved, sequence of events, immediate causes …",
        value="Worker sustained hand injury while performing maintenance on pump P-201. LOTO procedure was not followed, permit-to-work had expired. Supervisor was not present. Temperature was 44°C and worker had been on shift for 13 hours without adequate rest.",
    )

    if st.button("🔍 Analyse Report", type="primary"):
        sys.path.insert(0, os.path.join(BASE_DIR, "nlp"))
        from incident_nlp import extract_root_causes, extract_entities, summarise_report, build_severity_classifier, classify_severity, SEVERITY_LEVELS

        with st.spinner("Running NLP analysis …"):
            clf, vec = build_severity_classifier()
            root_causes = extract_root_causes(text_input)
            entities    = extract_entities(text_input)
            summary     = summarise_report(text_input)
            pred_sev    = classify_severity(text_input, clf, vec)

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Severity", pred_sev)
        c2.metric("Root Causes Found", len(root_causes))
        c3.metric("Entities Extracted", sum(len(v) for v in entities.values()))

        st.subheader("Root Causes Identified")
        for rc in root_causes:
            st.error(f"🔴 {rc}")

        st.subheader("Named Entities")
        for etype, vals in entities.items():
            st.write(f"**{etype}:** {', '.join(vals)}")

        st.subheader("Auto-Summary")
        st.info(summary)

    st.markdown("---")
    st.subheader("Previous Analysis Results")
    if os.path.exists(NLP_PATH):
        nlp_df = pd.read_csv(NLP_PATH)
        st.dataframe(
            nlp_df[["report_id","actual_severity","predicted_severity","root_causes"]],
            use_container_width=True,
        )


# ════════════════════════════════════════════════════════════
# PAGE 5: ALERT MONITOR
# ════════════════════════════════════════════════════════════
elif page == "🚨 Alert Monitor":
    st.title("🚨 HSE Alert Monitor")

    alert_path = os.path.join(BASE_DIR, "reports", "alert_log.csv")
    if os.path.exists(alert_path):
        alerts = pd.read_csv(alert_path)

        # Summary metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Alerts", len(alerts))
        c2.metric("Critical (L4)", int((alerts["level_number"]==4).sum()))
        c3.metric("High (L3)",     int((alerts["level_number"]==3).sum()))
        c4.metric("Unacknowledged", int((~alerts["acknowledged"].astype(bool)).sum()))

        # Alert type breakdown
        fig = px.bar(
            alerts.groupby(["severity_level","alert_type"]).size().reset_index(name="count"),
            x="alert_type", y="count", color="severity_level",
            color_discrete_map={
                "advisory":"#F1C40F","warning":"#E67E22",
                "high_alert":"#E74C3C","critical":"#8E1A1A"
            },
            title="Alert Distribution by Type and Severity",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Alert table
        st.subheader("Recent Alerts")
        st.dataframe(
            alerts[["timestamp","location","severity_level","alert_type",
                     "trigger_metric","trigger_value","threshold_value",
                     "recommended_action"]].tail(50),
            use_container_width=True,
        )
    else:
        st.warning("No alert log found. Run `python alerts/alert_system.py` first.")


# ════════════════════════════════════════════════════════════
# PAGE 6: KPI TRACKER
# ════════════════════════════════════════════════════════════
elif page == "📈 KPI Tracker":
    st.title("📈 KPI Tracker — TRIR, LTIFR & More")

    kpi["period_dt"] = pd.to_datetime(kpi["period"])
    sites = ["All Sites"] + sorted(kpi["location"].unique().tolist())
    sel   = st.selectbox("Filter by Site", sites)
    kpi2  = kpi if sel == "All Sites" else kpi[kpi["location"] == sel]
    kpi_m = kpi2.groupby("period").agg(
        TRIR=("TRIR","mean"), LTIFR=("LTIFR","mean"),
        near_misses=("near_misses","sum"),
        total_LTI=("total_LTI","sum"),
    ).reset_index()

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=kpi_m["period"], y=kpi_m["TRIR"],
                                 name="TRIR", line=dict(color="#E74C3C",width=2.5), mode="lines+markers"))
        fig.add_hline(y=0.45, line_dash="dash", line_color="gray",
                      annotation_text="GCC Industry Avg (0.45)")
        fig.update_layout(title="TRIR Trend", height=320)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=kpi_m["period"], y=kpi_m["LTIFR"],
                                  name="LTIFR", line=dict(color="#1B4F72",width=2.5), mode="lines+markers"))
        fig2.add_hline(y=0.20, line_dash="dash", line_color="gray",
                       annotation_text="GCC Industry Avg (0.20)")
        fig2.update_layout(title="LTIFR Trend", height=320)
        st.plotly_chart(fig2, use_container_width=True)

    # Near miss trend
    fig3 = px.bar(kpi_m, x="period", y="near_misses",
                  title="Monthly Near-Miss Count",
                  color_discrete_sequence=["#F39C12"])
    st.plotly_chart(fig3, use_container_width=True)

    # KPI table
    st.subheader("Full KPI Table")
    st.dataframe(kpi2.sort_values(["period","location"]), use_container_width=True)


# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Gulf HSE AI Platform · Developed for Oil & Gas / Mining / Construction Safety "
    "in UAE & KSA · ISO 45001 | ADNOC HSE | Saudi Aramco GPHE Aligned"
)
