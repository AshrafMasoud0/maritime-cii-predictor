"""
predict.py

Loads the trained model and scores a single new ship. Edit the `new_ship`
dict below, or import `predict_risk` into your own script/dashboard.

Run:
    python src/predict.py
"""
import joblib
import pandas as pd

from train_model import engineer_features, FEATURE_COLUMNS  # noqa: E402


def predict_risk(ship: dict, model_path: str = "outputs/cii_risk_model.joblib") -> float:
    model = joblib.load(model_path)
    df = pd.DataFrame([ship])
    df = engineer_features(df)
    numeric_extra = ["fuel_per_dwt", "distance_per_dwt"]
    proba = model.predict_proba(df[FEATURE_COLUMNS + numeric_extra])[0, 1]
    return float(proba)


if __name__ == "__main__":
    new_ship = {
        "ship_type": "BULK_CARRIER",
        "fuel_type": "HEAVY_FUEL_OIL",
        "gross_tonnage": 60000,
        "deadweight_tonnage": 110000,
        "distance_travelled_nm": 95000,
        "fuel_consumption_tonnes": 11500,
    }
    risk = predict_risk(new_ship)
    print(f"Predicted probability of CII grade D/E by 2027: {risk:.1%}")
