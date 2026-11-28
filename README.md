# Maritime CII Risk Predictor 🚢📉

This Python prototype projects which vessels in a synthetic fleet would receive an IMO Carbon Intensity Indicator (CII) grade of **D or E in 2027** if annual fuel consumption and distance sailed stayed fixed. It uses EU MRV-shaped inputs and demonstrates a reproducible scenario workflow.

The project uses [py-open-IMO-CII-calculator](https://github.com/Etive-Mor/py-open-IMO-CII-calculator), an unofficial CII calculator. The dataset builder holds operating inputs fixed and applies the calculator’s year-specific rating boundaries. This lets a reviewer compare vessels under the same assumptions and see which cases warrant a closer look.

![CII drift and model performance](outputs/cii_drift_and_model_performance.png)

## Pipeline

1. **`src/generate_sample_data.py`** — synthetic fleet generator (EU MRV
   shaped) so you can run the full pipeline before downloading real data.
2. **`src/build_cii_dataset.py`** — runs every ship through the CII
   calculator for 2023–2030 and builds a labelled training table
   (`label_D_or_E_by_2027`).
3. **`src/train_model.py`** — trains an XGBoost classifier on ship
   particulars + fuel consumption to predict that label, and saves the
   model + evaluation metrics.
4. **`src/predict.py`** — scores a single new ship against the trained
   model.

## Using real data

The included demo uses synthetic data. To try a public data integration, start with [EMSA’s EU MRV emissions reports](https://mrv.emsa.europa.eu/#public/emission-report) and map the available fields to the input schema in [data/README.md](data/README.md). Check units, vessel identifiers, reporting scope and whether the inputs required by the calculator are available before scoring. Real-data integration and validation are future work.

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

The saved [metrics](outputs/metrics.json) report ROC-AUC of approximately 0.97 on the synthetic demo. The XGBoost classifier learns to approximate calculator-generated labels from the same underlying operating inputs. This score measures how well it reproduces those labels on a synthetic holdout. Forecasting later, observed vessel performance would require independent outcomes, an out-of-time evaluation and a check on unseen vessels. Use the calculator directly when the scenario inputs are available.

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
