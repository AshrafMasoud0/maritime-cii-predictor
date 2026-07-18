"""
maritime_visualizer.py

High-fidelity visualization suite for the Maritime CII Risk Predictor.
Loads the trained model and training table produced by the existing
pipeline (generate_sample_data.py -> build_cii_dataset.py -> train_model.py)
and produces:

  1. Fleet CII grade drift, 2023 -> 2027 -> 2030          (PNG + interactive HTML)
  2. Model performance: confusion matrix + ROC-AUC curve   (PNG + interactive HTML)
  3. Feature importance, from the trained model itself     (PNG)

Run as part of the pipeline:
    python src/maritime_visualizer.py
    python src/maritime_visualizer.py --input data/cii_training_table.csv \
        --model outputs/cii_risk_model.joblib --outdir outputs/charts

Install missing dependencies:
    pip install plotly kaleido pandas scikit-learn joblib numpy
"""
from __future__ import annotations

import argparse
import json
import locale
import logging
import os
import sys
from pathlib import Path

# Windows defaults text-mode file writes to the system's legacy code page
# (e.g. cp1252) unless told otherwise, which crashes on any non-ASCII
# character (accented letters, arrows, em dashes, etc.) written by any
# library, including plotly's own HTML/JSON export. Force UTF-8 everywhere
# in this process so that class of bug can't happen regardless of what
# characters end up in a chart title.
if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    try:
        locale.setlocale(locale.LC_ALL, "")
    except locale.Error:
        pass

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from train_model import CATEGORICAL, FEATURE_COLUMNS, TARGET, engineer_features  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# =============================================================================
# Palette — maritime professional
# =============================================================================
NAVY = "#0B2545"
STEEL = "#3A6EA5"
GOLD = "#C9A227"
GRADE_COLORS = {"A": "#1A9850", "B": "#91CF60", "C": "#FEE08B", "D": "#FC8D59", "E": "#D73027"}

NICE_FEATURE_NAMES = {
    "ship_type": "Ship Type",
    "fuel_type": "Fuel Type",
    "gross_tonnage": "Gross Tonnage",
    "deadweight_tonnage": "Deadweight Tonnage",
    "distance_travelled_nm": "Distance Travelled (NM)",
    "fuel_consumption_tonnes": "Fuel Consumption (tonnes)",
    "fuel_per_dwt": "Fuel per DWT (efficiency proxy)",
    "distance_per_dwt": "Distance per DWT (trading pattern)",
}

PLOTLY_TEMPLATE = "plotly_white"


# =============================================================================
# Image export helper — kaleido can fail silently on some Windows setups
# (missing Chrome/Chromium runtime, antivirus quarantine, permissions).
# This wraps every PNG export so one failure doesn't kill the whole run;
# the interactive HTML is always saved first and is never at risk.
# =============================================================================
import subprocess
import tempfile


def save_png_safely(fig: go.Figure, path: str, width: int = 1400, height: int = 800, scale: int = 2, timeout: int = 25) -> bool:
    """
    Exports a PNG in a separate subprocess with a hard timeout, so a hung
    kaleido/Chrome launch (a known, common issue on Windows) can never
    freeze this script indefinitely. If the subprocess doesn't finish
    within `timeout` seconds, it's killed and the run continues.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        fig_json_path = os.path.join(tmpdir, "fig.json")
        with open(fig_json_path, "w", encoding="utf-8") as f:
            fig.write_json(f)

        worker_code = (
            "import sys, plotly.io as pio\n"
            "with open(sys.argv[1], encoding='utf-8') as fh:\n"
            "    fig = pio.from_json(fh.read())\n"
            "fig.write_image(sys.argv[2], width=int(sys.argv[3]), height=int(sys.argv[4]), scale=int(sys.argv[5]))\n"
        )
        worker_path = os.path.join(tmpdir, "_export_worker.py")
        with open(worker_path, "w", encoding="utf-8") as f:
            f.write(worker_code)

        cmd = [sys.executable, worker_path, fig_json_path, path, str(width), str(height), str(scale)]
        try:
            result = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)
            if result.returncode == 0 and os.path.exists(path):
                logger.info("  saved PNG -> %s", path)
                return True
            logger.warning(
                "  Could not export PNG (kaleido exited with an error).\n"
                "  Fix with:\n      plotly_get_chrome\n"
                "  The interactive HTML version was still saved and contains the same chart.\n"
                "  Details: %s", (result.stderr or "").strip()[-400:],
            )
            return False
        except subprocess.TimeoutExpired:
            logger.warning(
                "  PNG export timed out after %ss (kaleido/Chrome hung) and was cancelled "
                "automatically -- your script did NOT freeze. This is a known kaleido issue "
                "on some Windows setups. The interactive HTML version was still saved and "
                "contains the same chart. To try fixing PNG export, run once from your "
                "terminal:\n      pip uninstall kaleido -y\n      pip install kaleido==0.2.1\n"
                "  If PNGs still won't export, use src/generate_charts_hq.py instead -- it "
                "renders the same charts with matplotlib and never touches Chrome.",
                timeout,
            )
            return False


def save_html(fig: go.Figure, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        fig.write_html(f, include_plotlyjs="cdn")
    logger.info("  saved HTML -> %s", path)


# =============================================================================
# 1. Fleet CII grade drift, 2023 -> 2027 -> 2030
# =============================================================================
def make_grade_drift_chart(df: pd.DataFrame) -> go.Figure:
    years = [2023, 2027, 2030]
    grades = ["A", "B", "C", "D", "E"]

    fig = go.Figure()
    opacities = [0.45, 0.72, 1.0]
    for yr, op in zip(years, opacities):
        counts = df[f"rating_{yr}"].value_counts().reindex(grades, fill_value=0)
        fig.add_trace(go.Bar(
            name=str(yr),
            x=grades,
            y=counts.values,
            marker=dict(
                color=[GRADE_COLORS[g] for g in grades],
                opacity=op,
                line=dict(color="white", width=1),
            ),
            hovertemplate="Grade %{x}<br>%{y} ships<br>Year " + str(yr) + "<extra></extra>",
        ))

    fig.update_layout(
        title="Fleet CII Grade Drift, 2023 -> 2027 -> 2030<br>"
              "<sup>No efficiency improvement assumed — shows regulatory tightening alone</sup>",
        xaxis_title="CII Grade",
        yaxis_title="Number of ships",
        barmode="group",
        template=PLOTLY_TEMPLATE,
        legend_title="Year",
        font=dict(size=13),
        title_font=dict(size=18, color=NAVY),
    )
    return fig


# =============================================================================
# 2. Model performance — confusion matrix + ROC curve, side by side
# =============================================================================
def make_model_performance_chart(model, X_test, y_test) -> go.Figure:
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Confusion Matrix (Test Set)", f"ROC Curve (AUC = {auc:.3f})"),
        specs=[[{"type": "heatmap"}, {"type": "scatter"}]],
        horizontal_spacing=0.15,
    )

    labels = ["OK (A/B/C)", "D/E Risk"]
    fig.add_trace(
        go.Heatmap(
            z=cm, x=[f"Pred: {l}" for l in labels], y=[f"Actual: {l}" for l in labels],
            colorscale="Blues", showscale=False,
            text=cm, texttemplate="%{text}", textfont=dict(size=18, color="white"),
            hovertemplate="%{y} / %{x}: %{z}<extra></extra>",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC={auc:.3f})",
                    line=dict(color=NAVY, width=3), fill="tozeroy",
                    fillcolor="rgba(58,110,165,0.12)"),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                    line=dict(color="#AAAAAA", width=1.5, dash="dash")),
        row=1, col=2,
    )
    fig.update_xaxes(title_text="False Positive Rate", row=1, col=2)
    fig.update_yaxes(title_text="True Positive Rate", row=1, col=2)

    fig.update_layout(
        title="Model Performance: Predicting CII Grade D/E Risk",
        template=PLOTLY_TEMPLATE,
        showlegend=True,
        font=dict(size=13),
        title_font=dict(size=18, color=NAVY),
    )
    return fig


# =============================================================================
# 3. Feature importance — read directly off the trained model, not guessed
# =============================================================================
def make_feature_importance_chart(model) -> go.Figure:
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]

    cat_feature_names = list(prep.named_transformers_["cat"].get_feature_names_out(CATEGORICAL))
    numeric_extra = ["fuel_per_dwt", "distance_per_dwt"]
    numeric_cols = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL] + numeric_extra
    all_feature_names = cat_feature_names + numeric_cols

    imp_df = pd.DataFrame({"feature": all_feature_names, "importance": clf.feature_importances_})
    imp_df["group"] = imp_df["feature"].apply(
        lambda f: next((c for c in CATEGORICAL if f.startswith(c)), f)
    )
    grouped = imp_df.groupby("group")["importance"].sum().sort_values(ascending=True)

    labels = [NICE_FEATURE_NAMES.get(g, g) for g in grouped.index]
    values = grouped.values
    colors = [NAVY if v == values.max() else STEEL for v in values]

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker=dict(color=colors, line=dict(color="white", width=1)),
        text=[f"{v:.1%}" for v in values], textposition="outside",
        hovertemplate="%{y}: %{x:.1%}<extra></extra>",
    ))
    fig.update_layout(
        title="What Drives CII Risk? Feature Importance from the Trained Model",
        xaxis_title="Relative importance (XGBoost gain)",
        template=PLOTLY_TEMPLATE,
        font=dict(size=13),
        title_font=dict(size=18, color=NAVY),
        xaxis=dict(tickformat=".0%", range=[0, values.max() * 1.25]),
        margin=dict(l=220),
    )
    return fig


# =============================================================================
# Orchestration
# =============================================================================
def run(input_path: str, model_path: str, outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)

    if not os.path.exists(input_path):
        raise SystemExit(f"Training table not found at {input_path}. Run build_cii_dataset.py first.")
    if not os.path.exists(model_path):
        raise SystemExit(f"Model not found at {model_path}. Run train_model.py first.")

    logger.info("Loading data and model...")
    df = pd.read_csv(input_path)
    model = joblib.load(model_path)

    df_feat = engineer_features(df)
    numeric_extra = ["fuel_per_dwt", "distance_per_dwt"]
    X = df_feat[FEATURE_COLUMNS + numeric_extra]
    y = df_feat[TARGET]
    # Same split as train_model.py so "test set" performance here matches
    # what was reported in outputs/metrics.json
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    logger.info("[1/3] Fleet CII grade drift...")
    fig1 = make_grade_drift_chart(df)
    save_html(fig1, os.path.join(outdir, "01_grade_drift.html"))
    save_png_safely(fig1, os.path.join(outdir, "01_grade_drift.png"))

    logger.info("[2/3] Model performance (confusion matrix + ROC)...")
    fig2 = make_model_performance_chart(model, X_test, y_test)
    save_html(fig2, os.path.join(outdir, "02_model_performance.html"))
    save_png_safely(fig2, os.path.join(outdir, "02_model_performance.png"))

    logger.info("[3/3] Feature importance...")
    fig3 = make_feature_importance_chart(model)
    save_png_safely(fig3, os.path.join(outdir, "03_feature_importance.png"))
    # Feature importance is simple enough that HTML adds little value, but
    # it's cheap to include for consistency with the other two charts.
    save_html(fig3, os.path.join(outdir, "03_feature_importance.html"))

    logger.info("Done. Charts saved to %s/", outdir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the CII predictor visualization suite.")
    parser.add_argument("--input", default="data/cii_training_table.csv")
    parser.add_argument("--model", default="outputs/cii_risk_model.joblib")
    parser.add_argument("--outdir", default="outputs/charts")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input, args.model, args.outdir)
