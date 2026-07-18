# Maritime CII Risk Predictor 🚢📉

Predicts which ships in a fleet are at risk of falling to IMO Carbon
Intensity Indicator (CII) grade **D or E by 2027** — the point at which
vessels typically start losing charter-market value and face corrective
action plan requirements — using only ship particulars and reported fuel
consumption available today.

Built on top of the excellent open-source
[`py-open-IMO-CII-calculator`](https://github.com/Etive-Mor/py-open-IMO-CII-calculator)
(unofficial implementation of IMO Resolution MEPC.354(78)), which computes
each ship's Attained CII against its Required CII boundaries for every year
2019–2030.

## Why this matters

CII grades are recalculated annually, and the *required* CII threshold
tightens every year on the way to 2030. A ship that does nothing to improve
its efficiency will drift down the grading scale over time — this project
quantifies that drift and flags which vessels in a fleet need attention
first.

![CII drift and model performance](outputs/cii_drift_and_model_performance.png)

## Pipeline

1. **`src/generate_sample_data.py`** — synthetic fleet generator (EU MRV
   shaped) so you can run the full pipeline before downloading real data.
2. **`src/build_cii_dataset.py`** — runs every ship through the CII
   calculator for 2019–2030 and builds a labelled training table
   (`label_D_or_E_by_2027`).
3. **`src/train_model.py`** — trains an XGBoost classifier on ship
   particulars + fuel consumption to predict that label, and saves the
   model + evaluation metrics.
4. **`src/predict.py`** — scores a single new ship against the trained
   model.

## Using real data

Replace the synthetic CSV with the EU MRV public dataset
(https://mrv.emsa.europa.eu/#public/emission-report), mapped to these
columns: `imo_number, ship_name, ship_type, gross_tonnage,
deadweight_tonnage, distance_travelled_nm, fuel_type,
fuel_consumption_tonnes, reporting_year`. See `data/README.md`.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/generate_sample_data.py
python src/build_cii_dataset.py
python src/train_model.py
python src/predict.py
```

## Model performance (synthetic demo data)

See `outputs/metrics.json` for the full classification report. On the
synthetic fleet the model achieves ROC-AUC ≈ 0.97 — expect this to be
lower and more interesting on real, noisier EU MRV data, which is the
point: the synthetic set exists to validate the pipeline, not to prove
the model.

## Roadmap

- [ ] Swap in real EU MRV multi-year data (captures genuine year-over-year
      efficiency change, not just a static snapshot)
- [ ] Add FuelEU Maritime GHG-intensity compliance balance as a second
      predicted output alongside CII grade
- [ ] Add a fleet-level compliance-pooling recommendation layer

## Disclaimer

This tool is for educational and portfolio purposes. CII calculations are
estimates based on an unofficial open-source implementation and should not
be treated as proof of regulatory compliance.

## License

MIT
