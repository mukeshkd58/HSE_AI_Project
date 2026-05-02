"""
============================================================
HSE AI PROJECT — Machine Learning Pipeline
============================================================
Models:
  1. Logistic Regression (baseline)
  2. Random Forest Classifier
  3. XGBoost Classifier

Target: incident_occurred (binary classification)

Outputs:
  • models/saved/  — serialised model files (.joblib)
  • reports/       — model_comparison.csv, feature_importance.png
  • reports/figures/ — ROC curves, confusion matrices
"""

import os, warnings, json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from joblib import dump, load

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score
)
from sklearn.preprocessing import (
    StandardScaler, LabelEncoder, label_binarize
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, average_precision_score, precision_recall_curve,
    f1_score, accuracy_score,
)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
import xgboost as xgb

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────
BASE      = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE, "data", "processed", "hse_dataset.csv")
MDL_DIR   = os.path.join(BASE, "models", "saved")
RPT_DIR   = os.path.join(BASE, "reports")
FIG_DIR   = os.path.join(RPT_DIR, "figures")
os.makedirs(MDL_DIR, exist_ok=True)
os.makedirs(FIG_DIR,  exist_ok=True)

# ── COLOUR PALETTE ────────────────────────────────────────
COLORS = {
    "lr":  "#3498DB",   # blue  — Logistic Regression
    "rf":  "#27AE60",   # green — Random Forest
    "xgb": "#E74C3C",   # red   — XGBoost
    "gbm": "#9B59B6",   # purple — GBM (bonus)
}
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False,
                     "axes.spines.right": False})


# ──────────────────────────────────────────────────────────
# 1. DATA PREPARATION
# ──────────────────────────────────────────────────────────
def prepare_data(df: pd.DataFrame):
    """
    Feature engineering + train/test split.
    Strict temporal split to avoid data leakage.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # ── Encode categoricals ──────────────────────────────
    le_eq  = LabelEncoder().fit(["Excellent","Good","Fair","Poor","Critical"])
    le_loc = LabelEncoder().fit(df["location"].unique())
    le_wc  = LabelEncoder().fit(df["work_category"].unique())

    df["equipment_enc"]    = le_eq.transform(df["equipment_condition"])
    df["location_enc"]     = le_loc.transform(df["location"])
    df["work_category_enc"]= le_wc.transform(df["work_category"])
    df["is_summer"]        = df["month"].isin([6, 7, 8]).astype(int)
    df["is_night"]         = df["shift"].str.contains("Night").astype(int)
    df["temp_ppe_interact"]= df["temperature"] * (100 - df["PPE_compliance"]) / 100
    df["fatigue_overtime"] = df["worker_fatigue"] * (df["working_hours"] - 8).clip(0)

    FEATURES = [
        "temperature", "PPE_compliance", "worker_fatigue",
        "gas_levels_H2S_ppm", "working_hours", "supervision_level",
        "near_miss_count_30d", "equipment_enc", "location_enc",
        "work_category_enc", "is_summer", "is_night",
        "temp_ppe_interact", "fatigue_overtime",
    ]
    TARGET = "incident_occurred"

    # Temporal split: last 3 months as test
    split_date = df["date"].max() - pd.DateOffset(months=3)
    train = df[df["date"] <= split_date]
    test  = df[df["date"] >  split_date]

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test,  y_test  = test[FEATURES],  test[TARGET]

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"  Incident rate — Train: {y_train.mean():.2%} | Test: {y_test.mean():.2%}")

    return (X_train, y_train, X_test, y_test,
            X_train_sc, X_test_sc, FEATURES, scaler)


# ──────────────────────────────────────────────────────────
# 2. MODEL DEFINITIONS
# ──────────────────────────────────────────────────────────
def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            C=0.5, max_iter=500, class_weight="balanced",
            random_state=42, solver="lbfgs"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=4,
            class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=5,          # handles class imbalance
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        ),
    }


# ──────────────────────────────────────────────────────────
# 3. TRAINING & EVALUATION
# ──────────────────────────────────────────────────────────
def train_and_evaluate(models, X_train, y_train, X_test, y_test,
                       X_train_sc, X_test_sc, features):
    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        print(f"\n  ── Training {name} …")
        use_scaled = ("Logistic" in name)
        Xtr = X_train_sc if use_scaled else X_train
        Xte = X_test_sc  if use_scaled else X_test

        # CV AUC
        cv_scores = cross_val_score(model, Xtr, y_train,
                                    cv=cv, scoring="roc_auc", n_jobs=-1)
        model.fit(Xtr, y_train)

        y_pred      = model.predict(Xte)
        y_proba     = model.predict_proba(Xte)[:, 1]

        auc         = roc_auc_score(y_test, y_proba)
        avg_prec    = average_precision_score(y_test, y_proba)
        acc         = accuracy_score(y_test, y_pred)
        f1          = f1_score(y_test, y_pred, average="weighted")
        cm          = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        results[name] = {
            "model":       model,
            "y_pred":      y_pred,
            "y_proba":     y_proba,
            "auc":         auc,
            "avg_prec":    avg_prec,
            "accuracy":    acc,
            "f1":          f1,
            "cv_auc_mean": cv_scores.mean(),
            "cv_auc_std":  cv_scores.std(),
            "cm":          cm,
            "fpr":         fpr,
            "tpr":         tpr,
            "report":      classification_report(y_test, y_pred),
        }

        print(f"     AUC={auc:.4f}  F1={f1:.4f}  Acc={acc:.4f}"
              f"  CV-AUC={cv_scores.mean():.4f}±{cv_scores.std():.4f}")
        print(f"     {results[name]['report']}")

        # Save model
        save_name = name.lower().replace(" ", "_")
        dump(model, os.path.join(MDL_DIR, f"{save_name}.joblib"))

    return results


# ──────────────────────────────────────────────────────────
# 4. VISUALISATIONS
# ──────────────────────────────────────────────────────────
def plot_roc_curves(results):
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, res in results.items():
        col = list(COLORS.values())[list(results.keys()).index(name)]
        ax.plot(res["fpr"], res["tpr"], color=col, linewidth=2.5,
                label=f"{name}  (AUC={res['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves — HSE Incident Prediction Models",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "09_roc_curves.png"), bbox_inches="tight")
    plt.close()
    print("\n  ✓ Fig 9: ROC curves")


def plot_confusion_matrices(results):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    fig.suptitle("Confusion Matrices — HSE Incident Prediction",
                 fontsize=13, fontweight="bold")

    for ax, (name, res) in zip(axes, results.items()):
        cm_norm = res["cm"].astype(float) / res["cm"].sum(axis=1, keepdims=True)
        sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues",
                    ax=ax, cbar=False, linewidths=0.5,
                    xticklabels=["No Inc.", "Incident"],
                    yticklabels=["No Inc.", "Incident"])
        ax.set_title(f"{name}\nAUC={res['auc']:.3f}", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "10_confusion_matrices.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 10: Confusion matrices")


def plot_feature_importance(results, features):
    rf_model = results["Random Forest"]["model"]
    xgb_model = results["XGBoost"]["model"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Feature Importance — HSE Risk Drivers",
                 fontsize=13, fontweight="bold")

    for ax, model, name, col in [
        (axes[0], rf_model,  "Random Forest", COLORS["rf"]),
        (axes[1], xgb_model, "XGBoost",       COLORS["xgb"]),
    ]:
        imp = pd.Series(model.feature_importances_, index=features)
        imp = imp.sort_values(ascending=True).tail(12)
        imp.plot.barh(ax=ax, color=col, alpha=0.8)
        ax.set_title(name, fontsize=11, color=col)
        ax.set_xlabel("Importance Score", fontsize=10)
        ax.set_xlim(0, imp.max() * 1.2)
        for bar, val in zip(ax.patches, imp.values):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "11_feature_importance.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 11: Feature importance")


def plot_model_comparison(results):
    metrics = {
        name: {
            "AUC": r["auc"],
            "F1 Score": r["f1"],
            "Accuracy": r["accuracy"],
            "Avg Precision": r["avg_prec"],
            "CV AUC": r["cv_auc_mean"],
        }
        for name, r in results.items()
    }
    comp_df = pd.DataFrame(metrics).T

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comp_df.columns))
    width = 0.25
    colors = list(COLORS.values())

    for i, (name, row) in enumerate(comp_df.iterrows()):
        bars = ax.bar(x + i * width, row.values, width,
                      color=colors[i], alpha=0.85, label=name)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels(comp_df.columns, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Performance Comparison — HSE Incident Prediction",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.axhline(0.8, color="gray", linestyle="--", linewidth=1, alpha=0.5)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "12_model_comparison.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ Fig 12: Model comparison")

    # Save comparison CSV
    comp_df.to_csv(os.path.join(RPT_DIR, "model_comparison.csv"))
    print("  ✓ model_comparison.csv saved")
    return comp_df


# ──────────────────────────────────────────────────────────
# 5. SAVE SCALER + METADATA
# ──────────────────────────────────────────────────────────
def save_metadata(results, features, scaler):
    best_name = max(results, key=lambda k: results[k]["auc"])
    meta = {
        "best_model":   best_name,
        "best_auc":     round(results[best_name]["auc"], 4),
        "feature_names": features,
        "model_scores": {
            name: {
                "auc":      round(r["auc"], 4),
                "f1":       round(r["f1"], 4),
                "accuracy": round(r["accuracy"], 4),
            }
            for name, r in results.items()
        },
    }
    with open(os.path.join(MDL_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    dump(scaler, os.path.join(MDL_DIR, "scaler.joblib"))
    print(f"\n  ✅ Best model: {best_name} (AUC={meta['best_auc']})")


# ──────────────────────────────────────────────────────────
# 6. ORCHESTRATOR
# ──────────────────────────────────────────────────────────
def run_ml_pipeline():
    print("=" * 55)
    print("MACHINE LEARNING PIPELINE — HSE INCIDENT PREDICTION")
    print("=" * 55)

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print(f"Data loaded: {len(df):,} rows")

    (X_train, y_train, X_test, y_test,
     X_train_sc, X_test_sc, features, scaler) = prepare_data(df)

    models  = build_models()
    results = train_and_evaluate(
        models, X_train, y_train, X_test, y_test,
        X_train_sc, X_test_sc, features
    )

    print("\nGenerating model visualisations …")
    plot_roc_curves(results)
    plot_confusion_matrices(results)
    plot_feature_importance(results, features)
    comp_df = plot_model_comparison(results)

    save_metadata(results, features, scaler)

    print("\n" + "=" * 55)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 55)
    print(comp_df.to_string())
    print("\n✅ ML pipeline complete.")

    return results, features, scaler


if __name__ == "__main__":
    run_ml_pipeline()
