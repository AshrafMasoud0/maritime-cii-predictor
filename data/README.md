# Data folder

`sample_fleet_2023.csv` (created by `src/generate_sample_data.py`) is
synthetic data used to validate the pipeline.

## To use real data

1. Go to https://mrv.emsa.europa.eu/#public/emission-report and download
   the public EU MRV emissions report (CSV/XLSX) for a recent reporting
   year.
2. Rename/map its columns to match what `build_cii_dataset.py` expects:

   | Your column needs to be named | Comes from EU MRV field |
   |---|---|
   | `imo_number` | IMO Number |
   | `ship_name` | Name |
   | `ship_type` | Ship type (map to the enum names in `src/build_cii_dataset.py`) |
   | `gross_tonnage` | Gross tonnage |
   | `deadweight_tonnage` | DWT |
   | `distance_travelled_nm` | Total distance travelled (n miles) |
   | `fuel_type` | Fuel type consumed (pick the dominant one, or extend the script to loop over the multi-fuel API) |
   | `fuel_consumption_tonnes` | Total fuel consumption (m tonnes) |
   | `reporting_year` | Reporting Period |

3. Save it as `data/real_fleet.csv` and run:
   ```bash
   python src/build_cii_dataset.py --input data/real_fleet.csv --output data/cii_training_table_real.csv
   python src/train_model.py --input data/cii_training_table_real.csv
   ```
