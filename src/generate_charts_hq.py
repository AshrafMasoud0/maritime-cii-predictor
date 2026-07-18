"""
Maritime CII Risk Predictor — Chart & Animation Generator
Run: python src/generate_charts_hq.py
Requires: pip install matplotlib numpy pillow scikit-learn xgboost joblib pandas

Output (outputs/charts/):
  01_feature_importance.png       - real importances from the trained model
  02_cii_grade_drift.png          - fleet grade distribution, 2023 vs 2027 vs 2030
  03_risk_score_distribution.png  - predicted risk probabilities, test set
  04_model_performance.png        - confusion matrix + ROC curve
  05_cii_boundary_tightening.gif  - required-CII threshold declining 2019-2030
                                     with the fleet's attained CII overlaid

All figures are drawn from data/cii_training_table.csv and
outputs/cii_risk_model.joblib produced by the earlier pipeline steps
(generate_sample_data.py -> build_cii_dataset.py -> train_model.py).
If those files don't exist yet, run the pipeline first.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from train_model import engineer_features, FEATURE_COLUMNS, CATEGORICAL, TARGET  # noqa: E402

# =============================================================================
# PATHS & GUARD CLAUSES
# =============================================================================
DATA_PATH = "data/cii_training_table.csv"
MODEL_PATH = "outputs/cii_risk_model.joblib"
OUT_DIR = "outputs/charts"
os.makedirs(OUT_DIR, exist_ok=True)

if not (os.path.exists(DATA_PATH) and os.path.exists(MODEL_PATH)):
    raise SystemExit(
        "Missing data or model. Run the pipeline first:\n"
        "  python src/generate_sample_data.py\n"
        "  python src/build_cii_dataset.py\n"
        "  python src/train_model.py"
    )

# =============================================================================
# STYLE — maritime professional, print-quality (300 DPI)
# 300 DPI is genuine print/report quality; 600 DPI roughly quadruples file
# size for no visible gain on screen or in a LinkedIn post, so it's skipped.
# =============================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.25,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.1,
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.color": "#CCCCCC",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "lines.linewidth": 2.3,
})

NAVY = "#0B2545"
STEEL = "#3A6EA5"
GOLD = "#C9A227"
GREEN = "#2E7D32"
RED = "#C62828"
ORANGE = "#EF6C00"
GRADE_COLORS = {"A": "#1A9850", "B": "#91CF60", "C": "#FEE08B", "D": "#FC8D59", "E": "#D73027"}

print("=" * 70)
print("MARITIME CII PREDICTOR — CHART GENERATOR (grounded in real project data)")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# =============================================================================
# CHART 1: Feature Importance — pulled directly from the trained XGBoost model
# =============================================================================
print("\n[1/5] Feature importance (from the actual trained model)...")

df_feat = engineer_features(df)
prep = model.named_steps["prep"]
clf = model.named_steps["clf"]

cat_feature_names = list(prep.named_transformers_["cat"].get_feature_names_out(CATEGORICAL))
numeric_extra = ["fuel_per_dwt", "distance_per_dwt"]
numeric_cols = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL] + numeric_extra
all_feature_names = cat_feature_names + numeric_cols

importances = clf.feature_importances_
imp_df = pd.DataFrame({"feature": all_feature_names, "importance": importances})
# Collapse one-hot columns back to their parent feature for a readable chart
imp_df["group"] = imp_df["feature"].apply(
    lambda f: next((c for c in CATEGORICAL if f.startswith(c)), f)
)
grouped = imp_df.groupby("group")["importance"].sum().sort_values(ascending=True)

NICE_NAMES = {
    "ship_type": "Ship Type",
    "fuel_type": "Fuel Type",
    "gross_tonnage": "Gross Tonnage",
    "deadweight_tonnage": "Deadweight Tonnage",
    "distance_travelled_nm": "Distance Travelled (NM)",
    "fuel_consumption_tonnes": "Fuel Consumption (tonnes)",
    "fuel_per_dwt": "Fuel per DWT (efficiency proxy)",
    "distance_per_dwt": "Distance per DWT (trading pattern)",
}
labels = [NICE_NAMES.get(g, g) for g in grouped.index]
values = grouped.values
bar_colors = [NAVY if v == values.max() else STEEL for v in values]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(labels, values, color=bar_colors, edgecolor="white", height=0.6)
for bar, v in zip(bars, values):
    ax.text(bar.get_width() + values.max() * 0.015, bar.get_y() + bar.get_height() / 2,
            f"{v:.1%}", va="center", fontsize=11, fontweight="bold", color="#333333")
ax.set_xlabel("Relative importance (XGBoost gain)")
ax.set_title("What Drives CII Risk? Feature Importance from the Trained Model")
ax.set_xlim(0, values.max() * 1.18)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/01_feature_importance.png")
plt.close(fig)
print(f"  saved -> {OUT_DIR}/01_feature_importance.png")

# =============================================================================
# CHART 2: CII grade distribution drift, 2023 vs 2027 vs 2030
# =============================================================================
print("[2/5] CII grade distribution drift...")

years = [2023, 2027, 2030]
grades = ["A", "B", "C", "D", "E"]
fig, ax = plt.subplots(figsize=(10, 6))
width = 0.25
x = np.arange(len(grades))
alphas = [0.45, 0.7, 1.0]
for i, yr in enumerate(years):
    counts = df[f"rating_{yr}"].value_counts().reindex(grades, fill_value=0)
    ax.bar(x + i * width, counts.values, width=width, label=str(yr),
           color=[GRADE_COLORS[g] for g in grades], alpha=alphas[i], edgecolor="white")
ax.set_xticks(x + width)
ax.set_xticklabels(grades)
ax.set_ylabel("Number of ships")
ax.set_title("Fleet CII Grade Drift, 2023 -> 2027 -> 2030\n(no efficiency improvement assumed)")
handles = [plt.Rectangle((0, 0), 1, 1, color="#777777", alpha=a) for a in alphas]
ax.legend(handles, [str(y) for y in years], title="Year")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/02_cii_grade_drift.png")
plt.close(fig)
print(f"  saved -> {OUT_DIR}/02_cii_grade_drift.png")

# =============================================================================
# CHART 3: Predicted risk score distribution (test set), split by actual label
# =============================================================================
print("[3/5] Risk score distribution on the held-out test set...")

X = df_feat[FEATURE_COLUMNS + numeric_extra]
y = df_feat[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
proba_test = model.predict_proba(X_test)[:, 1]

fig, ax = plt.subplots(figsize=(10, 6))
bins = np.linspace(0, 1, 21)
ax.hist(proba_test[y_test == 0], bins=bins, alpha=0.75, color=GREEN,
        label="Actually stayed A/B/C", edgecolor="white")
ax.hist(proba_test[y_test == 1], bins=bins, alpha=0.75, color=RED,
        label="Actually fell to D/E", edgecolor="white")
ax.axvline(0.5, color="#333333", linestyle="--", linewidth=1.5, label="Decision threshold (0.5)")
ax.set_xlabel("Predicted probability of CII grade D/E by 2027")
ax.set_ylabel("Number of ships (test set)")
ax.set_title("Predicted Risk Scores vs. Actual Outcome")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/03_risk_score_distribution.png")
plt.close(fig)
print(f"  saved -> {OUT_DIR}/03_risk_score_distribution.png")

# =============================================================================
# CHART 4: Confusion matrix + ROC curve, side by side
# =============================================================================
print("[4/5] Confusion matrix + ROC curve...")

y_pred = (proba_test >= 0.5).astype(int)
cm = confusion_matrix(y_test, y_pred)
fpr, tpr, _ = roc_curve(y_test, proba_test)
auc = roc_auc_score(y_test, proba_test)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

im = axes[0].imshow(cm, cmap="Blues")
axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Pred: OK", "Pred: D/E"])
axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["Actual: OK", "Actual: D/E"])
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, cm[i][j], ha="center", va="center", fontsize=16, fontweight="bold",
                      color="white" if cm[i][j] > cm.max() / 2 else "#333333")
axes[0].set_title("Confusion Matrix (Test Set)")
axes[0].grid(False)

axes[1].plot(fpr, tpr, color=NAVY, linewidth=2.5, label=f"Model (AUC = {auc:.3f})")
axes[1].plot([0, 1], [0, 1], color="#AAAAAA", linestyle="--", linewidth=1.3, label="Random guess")
axes[1].fill_between(fpr, tpr, alpha=0.12, color=STEEL)
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curve")
axes[1].legend(loc="lower right")

fig.suptitle("Model Performance: Predicting CII Grade D/E Risk", fontsize=15, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/04_model_performance.png")
plt.close(fig)
print(f"  saved -> {OUT_DIR}/04_model_performance.png")

# =============================================================================
# GIF: Required CII boundary tightening 2019-2030, fleet attained CII overlaid
# =============================================================================
print("[5/5] Animated CII boundary tightening (this takes a moment)...")

# Use a representative ship-type/weight class already in the fleet: whichever
# ship type is most common, so the boundary line is meaningful for the fleet
# shown as dots underneath it.
top_type = df["ship_type"].value_counts().idxmax()
subset = df[df["ship_type"] == top_type].copy()

# Reconstruct each year's required_cii for that ship type from the reporting
# year's required/attained ratio: required_cii scales down at a fixed % per
# year (the IMO reduction factor), so we back it out proportionally from the
# one required_cii value we do have (required_cii_reporting_year @ 2023).
IMO_REDUCTION_VS_2019 = {
    2019: 0.00, 2020: 0.01, 2021: 0.02, 2022: 0.03, 2023: 0.05, 2024: 0.07,
    2025: 0.09, 2026: 0.11, 2027: 0.13, 2028: 0.15, 2029: 0.17, 2030: 0.19,
}
req_2023 = subset["required_cii_reporting_year"].iloc[0]
req_2019 = req_2023 / (1 - IMO_REDUCTION_VS_2019[2023])
required_by_year = {yr: req_2019 * (1 - f) for yr, f in IMO_REDUCTION_VS_2019.items()}

attained_values = subset["attained_cii"].values
years_anim = list(range(2019, 2031))

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlim(2018.5, 2030.5)
y_max = max(attained_values.max(), max(required_by_year.values())) * 1.15
ax.set_ylim(0, y_max)
ax.set_xlabel("Year")
ax.set_ylabel("CII (gCO2 / transport work)")
title_txt = ax.set_title(f"Required CII Threshold Tightening — {top_type.replace('_', ' ').title()}")

line, = ax.plot([], [], color=RED, linewidth=3, label="Required CII (tightens yearly)")
scatter = ax.scatter([], [], s=22, color=NAVY, alpha=0.55, label=f"Fleet's attained CII (n={len(subset)})")
year_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=13, fontweight="bold", color="#333333")
ax.legend(loc="upper right")

def init():
    line.set_data([], [])
    scatter.set_offsets(np.empty((0, 2)))
    year_text.set_text("")
    return line, scatter, year_text

def animate(frame):
    current_years = years_anim[:frame + 1]
    current_reqs = [required_by_year[y] for y in current_years]
    line.set_data(current_years, current_reqs)

    this_year = years_anim[frame]
    jitter = (np.arange(len(attained_values)) % 7 - 3) * 0.0  # dots stay level per ship
    x_scatter = np.full(len(attained_values), this_year, dtype=float) + np.random.default_rng(0).uniform(-0.15, 0.15, len(attained_values))
    offsets = np.column_stack([x_scatter, attained_values])
    scatter.set_offsets(offsets)

    year_text.set_text(f"Year: {this_year}")
    return line, scatter, year_text

anim = FuncAnimation(fig, animate, init_func=init, frames=len(years_anim), interval=450, blit=True)
anim.save(f"{OUT_DIR}/05_cii_boundary_tightening.gif", writer=PillowWriter(fps=2))
plt.close(fig)
print(f"  saved -> {OUT_DIR}/05_cii_boundary_tightening.gif")

print("\n" + "=" * 70)
print(f"Done. All charts saved to {OUT_DIR}/")
print("=" * 70)
