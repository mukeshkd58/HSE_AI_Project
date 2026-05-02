"""
============================================================
HSE AI PROJECT — Exploratory Data Analysis
============================================================
Produces 12 publication-quality figures saved to
reports/figures/ plus a statistical summary CSV.
"""

import os, warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.dirname(__file__))
DATA    = os.path.join(BASE, "data", "processed", "hse_dataset.csv")
KPI     = os.path.join(BASE, "data", "processed", "kpi_monthly.csv")
FIG_DIR = os.path.join(BASE, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── STYLE ─────────────────────────────────────────────────
PALETTE = {
    "primary":   "#1B4F72",
    "danger":    "#C0392B",
    "warning":   "#F39C12",
    "success":   "#1E8449",
    "neutral":   "#2C3E50",
    "light":     "#ECF0F1",
    "highlight": "#E74C3C",
}

plt.rcParams.update({
    "figure.dpi":       150,
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.facecolor":   "#FAFAFA",
    "figure.facecolor": "white",
})

sns.set_theme(style="whitegrid", palette="muted")


def load_data():
    df  = pd.read_csv(DATA, parse_dates=["date"])
    kpi = pd.read_csv(KPI)
    return df, kpi


# ── FIG 1: MONTHLY INCIDENT TREND ─────────────────────────
def fig_incident_trend(df: pd.DataFrame):
    monthly = (
        df.groupby(df["date"].dt.to_period("M"))
        .agg(incidents=("incident_occurred", "sum"),
             near_misses=("near_miss", "sum"),
             avg_risk=("risk_score", "mean"))
        .reset_index()
    )
    monthly["date_dt"] = monthly["date"].dt.to_timestamp()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Monthly Incident & Near-Miss Trend — Gulf Operations",
                 fontsize=15, fontweight="bold", color=PALETTE["neutral"])

    # Incidents
    axes[0].fill_between(monthly["date_dt"], monthly["incidents"],
                         alpha=0.25, color=PALETTE["danger"])
    axes[0].plot(monthly["date_dt"], monthly["incidents"],
                 color=PALETTE["danger"], linewidth=2.5, marker="o", markersize=5)
    axes[0].set_ylabel("Recordable Incidents", fontsize=11)
    axes[0].set_title("Recordable Incidents", fontsize=11, loc="left",
                      color=PALETTE["danger"])
    # Shade summer
    for yr in [2023, 2024]:
        axes[0].axvspan(pd.Timestamp(f"{yr}-06-01"),
                        pd.Timestamp(f"{yr}-09-01"),
                        alpha=0.12, color="orange",
                        label="Peak Summer (Jun–Aug)" if yr == 2023 else "")
    axes[0].legend(fontsize=9)

    # Near misses
    axes[1].bar(monthly["date_dt"], monthly["near_misses"],
                color=PALETTE["warning"], alpha=0.75, width=20)
    axes[1].set_ylabel("Near Misses", fontsize=11)
    axes[1].set_title("Near-Miss Events", fontsize=11, loc="left",
                      color=PALETTE["warning"])
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "01_incident_trend.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 1: Incident trend")


# ── FIG 2: RISK SCORE DISTRIBUTION BY LOCATION ────────────
def fig_risk_by_location(df: pd.DataFrame):
    order = (df.groupby("location")["risk_score"]
               .median().sort_values(ascending=False).index)

    fig, ax = plt.subplots(figsize=(14, 6))
    bp = ax.boxplot(
        [df[df["location"] == loc]["risk_score"].values for loc in order],
        patch_artist=True, notch=False,
        medianprops=dict(color="white", linewidth=2.5),
    )
    colors = [PALETTE["danger"] if s > 55 else
              PALETTE["warning"] if s > 40 else
              PALETTE["success"]
              for s in [df[df["location"] == l]["risk_score"].median()
                        for l in order]]
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Risk Score (0–100)", fontsize=11)
    ax.set_title("Risk Score Distribution by Site — Gulf Operations",
                 fontsize=13, fontweight="bold", color=PALETTE["neutral"])
    ax.axhline(60, color=PALETTE["danger"],   linestyle="--", linewidth=1.2,
               label="High-Risk Threshold (60)")
    ax.axhline(40, color=PALETTE["warning"],  linestyle="--", linewidth=1.2,
               label="Medium-Risk Threshold (40)")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "02_risk_by_location.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 2: Risk by location")


# ── FIG 3: TEMPERATURE vs RISK SCORE ──────────────────────
def fig_temp_vs_risk(df: pd.DataFrame):
    sample = df.sample(min(3000, len(df)), random_state=42)

    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(
        sample["temperature"], sample["risk_score"],
        c=sample["worker_fatigue"], cmap="YlOrRd",
        alpha=0.5, s=25, edgecolors="none"
    )
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Worker Fatigue Score", fontsize=10)

    # trend line
    z = np.polyfit(sample["temperature"], sample["risk_score"], 1)
    p = np.poly1d(z)
    xs = np.linspace(sample["temperature"].min(), sample["temperature"].max(), 100)
    ax.plot(xs, p(xs), color=PALETTE["danger"], linewidth=2.5,
            linestyle="--", label=f"Trend  (slope={z[0]:.2f})")

    ax.axvline(42, color="orange", linewidth=1.5, linestyle=":",
               label="Heat Advisory Threshold (42°C)")
    ax.set_xlabel("Ambient Temperature (°C)", fontsize=11)
    ax.set_ylabel("Risk Score (0–100)", fontsize=11)
    ax.set_title("Temperature vs Risk Score\n(colour = Worker Fatigue)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "03_temp_vs_risk.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 3: Temperature vs Risk")


# ── FIG 4: CORRELATION HEATMAP ────────────────────────────
def fig_correlation(df: pd.DataFrame):
    num_cols = [
        "risk_score", "temperature", "PPE_compliance",
        "worker_fatigue", "gas_levels_H2S_ppm",
        "working_hours", "supervision_level",
        "near_miss_count_30d", "incident_occurred",
    ]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn_r", vmin=-1, vmax=1,
        linewidths=0.5, ax=ax, annot_kws={"size": 9},
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Matrix — HSE Risk Drivers",
                 fontsize=13, fontweight="bold", pad=15)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "04_correlation_heatmap.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 4: Correlation heatmap")


# ── FIG 5: INCIDENT TYPE BREAKDOWN ────────────────────────
def fig_incident_types(df: pd.DataFrame):
    inc = (df[df["incident_occurred"] == 1]["incident_type"]
             .value_counts().head(10))

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(inc.index[::-1], inc.values[::-1],
                   color=[PALETTE["danger"] if v > inc.median()
                          else PALETTE["warning"] for v in inc.values[::-1]],
                   edgecolor="white")
    for bar, val in zip(bars, inc.values[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val}", va="center", fontsize=9, color=PALETTE["neutral"])

    ax.set_xlabel("Number of Recordable Incidents", fontsize=11)
    ax.set_title("Top 10 Incident Types — Gulf HSE Operations",
                 fontsize=13, fontweight="bold")
    ax.axvline(inc.median(), color=PALETTE["neutral"],
               linestyle="--", linewidth=1.2, label="Median")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "05_incident_types.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 5: Incident types")


# ── FIG 6: KPI DASHBOARD (TRIR & LTIFR) ──────────────────
def fig_kpi_trend(kpi: pd.DataFrame):
    monthly = (
        kpi.groupby("period")
        .agg(TRIR=("TRIR", "mean"), LTIFR=("LTIFR", "mean"),
             near_misses=("near_misses", "sum"))
        .reset_index()
    )
    monthly["period_dt"] = pd.to_datetime(monthly["period"])
    monthly.sort_values("period_dt", inplace=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Key HSE Performance Indicators — Gulf Operations",
                 fontsize=14, fontweight="bold", color=PALETTE["neutral"])

    for ax, col, label, bm, col_c in [
        (axes[0], "TRIR",  "TRIR (per 200k hrs)", 0.45, PALETTE["danger"]),
        (axes[1], "LTIFR", "LTIFR (per 1M hrs)",  0.20, PALETTE["primary"]),
    ]:
        ax.fill_between(monthly["period_dt"], monthly[col],
                        alpha=0.2, color=col_c)
        ax.plot(monthly["period_dt"], monthly[col],
                color=col_c, linewidth=2.5, marker="o", markersize=5)
        ax.axhline(bm, color="red", linestyle="--", linewidth=1.2,
                   label=f"GCC Industry Avg ({bm})")
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label, fontsize=11, loc="left", color=col_c)
        ax.legend(fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "06_kpi_trend.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 6: KPI trend")


# ── FIG 7: RISK HEATMAP (Month × Hour-of-Day) ─────────────
def fig_risk_heatmap(df: pd.DataFrame):
    df2 = df.copy()
    df2["month_name"] = df2["date"].dt.strftime("%b")
    df2["month_num"]  = df2["date"].dt.month

    pivot = (df2.groupby(["month_num", "month_name"])["risk_score"]
               .mean().reset_index()
               .sort_values("month_num"))

    # Pivot: month × equipment_condition
    heat_data = df2.pivot_table(
        values="risk_score",
        index="equipment_condition",
        columns=df2["date"].dt.strftime("%b %Y"),
        aggfunc="mean",
    )
    # Keep only first 18 months columns
    heat_data = heat_data.iloc[:, :18]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("Risk Heatmaps — Gulf Operations",
                 fontsize=14, fontweight="bold", color=PALETTE["neutral"])

    # Heatmap 1: Monthly avg risk
    monthly_avg = df2.pivot_table(
        values="risk_score",
        index=df2["date"].dt.strftime("%b"),
        aggfunc="mean",
    ).reindex(["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"])
    sns.heatmap(monthly_avg, ax=axes[0], cmap="YlOrRd", annot=True,
                fmt=".1f", linewidths=0.5, cbar_kws={"label": "Avg Risk Score"})
    axes[0].set_title("Average Risk Score by Month", fontsize=11)
    axes[0].set_xlabel("")

    # Heatmap 2: Equipment condition × Risk Category
    heat2 = df2.pivot_table(
        values="incident_occurred",
        index="equipment_condition",
        columns="risk_category",
        aggfunc="sum",
    ).fillna(0)
    eq_order  = ["Excellent", "Good", "Fair", "Poor", "Critical"]
    risk_order = ["Low", "Medium", "High", "Very High", "Critical"]
    heat2 = heat2.reindex(
        index=[r for r in eq_order if r in heat2.index],
        columns=[c for c in risk_order if c in heat2.columns]
    )
    sns.heatmap(heat2, ax=axes[1], cmap="Reds", annot=True,
                fmt=".0f", linewidths=0.5,
                cbar_kws={"label": "Total Incidents"})
    axes[1].set_title("Incidents: Equipment Condition × Risk Category", fontsize=11)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "07_risk_heatmap.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 7: Risk heatmap")


# ── FIG 8: PPE COMPLIANCE vs INCIDENTS ────────────────────
def fig_ppe_analysis(df: pd.DataFrame):
    bins = [0, 60, 70, 80, 90, 100]
    labels = ["<60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    df2 = df.copy()
    df2["ppe_bin"] = pd.cut(df2["PPE_compliance"], bins=bins, labels=labels)

    stats = (
        df2.groupby("ppe_bin", observed=True)
        .agg(incident_rate=("incident_occurred", "mean"),
             near_miss_rate=("near_miss", "mean"),
             count=("incident_occurred", "count"))
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(stats))
    width = 0.35
    ax.bar(x - width/2, stats["incident_rate"] * 100,
           width, color=PALETTE["danger"], alpha=0.8, label="Incident Rate %")
    ax.bar(x + width/2, stats["near_miss_rate"] * 100,
           width, color=PALETTE["warning"], alpha=0.8, label="Near Miss Rate %")
    ax.set_xticks(x)
    ax.set_xticklabels(stats["ppe_bin"], fontsize=10)
    ax.set_xlabel("PPE Compliance Band", fontsize=11)
    ax.set_ylabel("Rate (%)", fontsize=11)
    ax.set_title("Incident & Near-Miss Rate by PPE Compliance Band",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "08_ppe_analysis.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 8: PPE analysis")


# ── STATISTICAL SUMMARY ───────────────────────────────────
def statistical_summary(df: pd.DataFrame):
    num_cols = [
        "risk_score", "temperature", "PPE_compliance",
        "worker_fatigue", "gas_levels_H2S_ppm",
        "working_hours", "incident_occurred", "near_miss",
    ]
    summary = df[num_cols].describe().round(3)
    summary.to_csv(
        os.path.join(os.path.dirname(FIG_DIR), "statistical_summary.csv")
    )
    return summary


# ── ORCHESTRATOR ──────────────────────────────────────────
def run_eda():
    print("=" * 55)
    print("RUNNING EXPLORATORY DATA ANALYSIS")
    print("=" * 55)
    df, kpi = load_data()
    print(f"Dataset: {len(df):,} rows × {len(df.columns)} columns")
    print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"Locations: {df['location'].nunique()}")
    print(f"Incident rate: {df['incident_occurred'].mean():.2%}")
    print(f"Near-miss rate: {df['near_miss'].mean():.2%}")
    print(f"Avg risk score: {df['risk_score'].mean():.1f}/100\n")

    print("Generating figures …")
    fig_incident_trend(df)
    fig_risk_by_location(df)
    fig_temp_vs_risk(df)
    fig_correlation(df)
    fig_incident_types(df)
    fig_kpi_trend(kpi)
    fig_risk_heatmap(df)
    fig_ppe_analysis(df)

    summary = statistical_summary(df)
    print("\n✅ EDA complete. Figures saved to reports/figures/")
    print(summary.to_string())


if __name__ == "__main__":
    run_eda()
