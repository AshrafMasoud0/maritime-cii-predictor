"""
build_cii_dataset.py

Loads a fleet CSV (EU MRV shaped: one row per ship per reporting year),
runs each ship through the open-imo-cii-calculator for every year
2023-2030, and outputs one row per ship with:
  - engineered features (size, fuel mix, efficiency proxies)
  - attained/required CII for the reporting year
  - CII rating for each year 2023-2030
  - the target label: will this ship be rated D or E by 2027?

Run:
    python src/build_cii_dataset.py --input data/sample_fleet_2023.csv \
        --output data/cii_training_table.csv
"""
import argparse
import pandas as pd

from open_imo_cii_calculator.ship_carbon_intensity_calculator import ShipCarbonIntensityCalculator
from open_imo_cii_calculator.models.ship_type import ShipType
from open_imo_cii_calculator.models.fuel_type import TypeOfFuel
from open_imo_cii_calculator.models.dto.fuel_type_consumption import FuelTypeConsumption

# --- map EU MRV-style string columns onto the calculator's enums ---
SHIP_TYPE_MAP = {
    "BULK_CARRIER": ShipType.BULK_CARRIER,
    "GAS_CARRIER": ShipType.GAS_CARRIER,
    "TANKER": ShipType.TANKER,
    "CONTAINER_SHIP": ShipType.CONTAINER_SHIP,
    "GENERAL_CARGO_SHIP": ShipType.GENERAL_CARGO_SHIP,
    "COMBINATION_CARRIER": ShipType.COMBINATION_CARRIER,
    "REFRIGERATED_CARGO_CARRIER": ShipType.REFRIGERATED_CARGO_CARRIER,
    "LNG_CARRIER": ShipType.LNG_CARRIER,
    "RORO_CARGO_SHIP_VEHICLE_CARRIER": ShipType.RORO_CARGO_SHIP_VEHICLE_CARRIER,
    "RORO_CARGO_SHIP": ShipType.RORO_CARGO_SHIP,
    "RORO_PASSENGER_SHIP": ShipType.RORO_PASSENGER_SHIP,
    "CRUISE_PASSENGER_SHIP": ShipType.CRUISE_PASSENGER_SHIP,
}

FUEL_TYPE_MAP = {
    "DIESEL_OR_GASOIL": TypeOfFuel.DIESEL_OR_GASOIL,
    "LIGHT_FUEL_OIL": TypeOfFuel.LIGHT_FUEL_OIL,
    "HEAVY_FUEL_OIL": TypeOfFuel.HEAVY_FUEL_OIL,
    "LIQUIFIED_PETROLEUM_PROPANE": TypeOfFuel.LIQUIFIED_PETROLEUM_PROPANE,
    "LIQUIFIED_PETROLEUM_BUTANE": TypeOfFuel.LIQUIFIED_PETROLEUM_BUTANE,
    "ETHANE": TypeOfFuel.ETHANE,
    "LIQUIFIED_NATURAL_GAS": TypeOfFuel.LIQUIFIED_NATURAL_GAS,
    "METHANOL": TypeOfFuel.METHANOL,
    "ETHANOL": TypeOfFuel.ETHANOL,
}

RATING_NAME = {1: "A", 2: "B", 3: "C", 4: "D", 5: "E"}

TONNES_TO_GRAMS = 1_000_000  # 1 tonne = 1,000,000 grams


def score_ship(row: pd.Series, calculator: ShipCarbonIntensityCalculator) -> dict:
    ship_type = SHIP_TYPE_MAP[row["ship_type"]]
    fuel_type = FUEL_TYPE_MAP[row["fuel_type"]]
    fuel_grams = row["fuel_consumption_tonnes"] * TONNES_TO_GRAMS

    result = calculator.calculate_attained_cii_rating_single_fuel(
        ship_type=ship_type,
        gross_tonnage=row["gross_tonnage"],
        deadweight_tonnage=row["deadweight_tonnage"],
        distance_travelled=row["distance_travelled_nm"],
        fuel_type=fuel_type,
        fuel_consumption=fuel_grams,
        target_year=int(row["reporting_year"]),
    )

    by_year = {r.year: r for r in result.results}
    reporting_year_result = by_year[int(row["reporting_year"])]

    out = {
        "imo_number": row["imo_number"],
        "ship_name": row["ship_name"],
        "ship_type": row["ship_type"],
        "gross_tonnage": row["gross_tonnage"],
        "deadweight_tonnage": row["deadweight_tonnage"],
        "distance_travelled_nm": row["distance_travelled_nm"],
        "fuel_type": row["fuel_type"],
        "fuel_consumption_tonnes": row["fuel_consumption_tonnes"],
        "reporting_year": row["reporting_year"],
        "attained_cii": reporting_year_result.attained_cii,
        "required_cii_reporting_year": reporting_year_result.required_cii,
        "attained_required_ratio": reporting_year_result.attained_cii / reporting_year_result.required_cii,
    }

    # Rating trajectory: since the fleet's fuel burn is held constant across
    # years but the *required* CII tightens annually (IMO reduction factor),
    # this shows how a ship with no efficiency improvement drifts down the
    # grading scale over time -- the core signal for the predictive model.
    for year in range(2023, 2031):
        out[f"rating_{year}"] = RATING_NAME[int(by_year[year].rating)]

    # Label: does this ship fall to D or E by 2027 if nothing changes?
    out["label_D_or_E_by_2027"] = int(RATING_NAME[int(by_year[2027].rating)] in ("D", "E"))

    return out


def main(input_path: str, output_path: str):
    fleet = pd.read_csv(input_path)
    calculator = ShipCarbonIntensityCalculator()

    rows = [score_ship(row, calculator) for _, row in fleet.iterrows()]
    training_table = pd.DataFrame(rows)
    training_table.to_csv(output_path, index=False)

    print(f"Scored {len(training_table)} ships -> {output_path}")
    print(training_table["label_D_or_E_by_2027"].value_counts(normalize=True).rename("share"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/sample_fleet_2023.csv")
    parser.add_argument("--output", default="data/cii_training_table.csv")
    args = parser.parse_args()
    main(args.input, args.output)
