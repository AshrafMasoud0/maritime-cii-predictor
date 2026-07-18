"""
generate_sample_data.py

Produces a synthetic fleet CSV shaped like EU MRV data, so you can run the
whole pipeline end-to-end before you download the real EU MRV THETIS-MRV
public dataset (see data/README.md).

Real EU MRV data:  https://mrv.emsa.europa.eu/#public/emission-report
Columns you'll need to map from the real file: ship_type, gt, dwt,
distance travelled (nm), and total fuel consumption per fuel type (tonnes).

Run:
    python src/generate_sample_data.py
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

SHIP_TYPES = [
    "BULK_CARRIER", "TANKER", "CONTAINER_SHIP",
    "GENERAL_CARGO_SHIP", "GAS_CARRIER", "LNG_CARRIER",
]

FUEL_TYPES = ["HEAVY_FUEL_OIL", "LIGHT_FUEL_OIL", "DIESEL_OR_GASOIL", "LIQUIFIED_NATURAL_GAS"]


def make_fleet(n_ships: int = 400) -> pd.DataFrame:
    rows = []
    for i in range(n_ships):
        ship_type = RNG.choice(SHIP_TYPES)
        dwt = RNG.uniform(15_000, 220_000)
        gt = dwt * RNG.uniform(0.45, 0.65)
        distance_nm = RNG.uniform(60_000, 160_000)

        # Efficiency factor spreads ships across good/bad CII outcomes
        efficiency = RNG.normal(loc=1.0, scale=0.18)
        efficiency = np.clip(efficiency, 0.65, 1.5)

        base_fuel_tonnes = dwt * 0.09 * efficiency
        fuel_type = RNG.choice(FUEL_TYPES, p=[0.55, 0.15, 0.15, 0.15])

        rows.append({
            "imo_number": 9_000_000 + i,
            "ship_name": f"MV Synthetic {i:04d}",
            "ship_type": ship_type,
            "gross_tonnage": round(gt, 1),
            "deadweight_tonnage": round(dwt, 1),
            "distance_travelled_nm": round(distance_nm, 1),
            "fuel_type": fuel_type,
            "fuel_consumption_tonnes": round(base_fuel_tonnes, 2),
            "reporting_year": 2023,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = make_fleet()
    df.to_csv("data/sample_fleet_2023.csv", index=False)
    print(f"Wrote {len(df)} synthetic ships to data/sample_fleet_2023.csv")
