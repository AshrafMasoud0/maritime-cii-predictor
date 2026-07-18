"""
train_model.py

Trains a classifier that predicts whether a ship will be rated D or E by
2027 (i.e. at real risk of falling out of charter-market favour), using
only features that would be known TODAY (ship particulars + most recent
reported fuel consumption) -- not the rating trajectory itself, which
would leak the answer.

Run:
    python src/train_model.py --input data/cii_training_table.csv
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

FEATURE_COLUMNS = [
    "ship_type", "fuel_type",
    "gross_tonnage", "deadweight_tonnage",
    "distance_travelled_nm", "fuel_consumption_tonnes",
]
CATEGORICAL = ["ship_type", "fuel_type"]
NUMERIC = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL]
TARGET = "label_D_or_E_by_2027"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Fuel burned per unit of deadweight -- a size-independent efficiency proxy
    df["fuel_per_dwt"] = df["fuel_consumption_tonnes"] / df["deadweight_tonnage"]
    # Distance per unit of deadweight -- a trading-pattern proxy
    df["distance_per_dwt"] = df["distance_travelled_nm"] / df["deadweight_tonnage"]
    return df


def main(input_path: str):
    df = pd.read_csv(input_path)
    df = engineer_features(df)

    features = FEATURE_COLUMNS + ["fuel_per_dwt", "distance_per_dwt"]
    numeric_cols = NUMERIC + ["fuel_per_dwt", "distance_per_dwt"]

    X = df[features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], remainder="passthrough")

    model = Pipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=42,
        )),
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred).tolist()

    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {auc:.3f}")
    print(f"Confusion matrix (rows=actual, cols=predicted): {cm}")

    joblib.dump(model, "outputs/cii_risk_model.joblib")
    with open("outputs/metrics.json", "w") as f:
        json.dump({"classification_report": report, "roc_auc": auc, "confusion_matrix": cm}, f, indent=2)

    print("\nSaved model -> outputs/cii_risk_model.joblib")
    print("Saved metrics -> outputs/metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/cii_training_table.csv")
    args = parser.parse_args()
    main(args.input)
