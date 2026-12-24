# AeroPredict Asia — Same-Day AQI Nowcast

A Streamlit data product that estimates the **current AQI class (1–5)** for 150 Asian cities from their
weather, location and time, built on `data/asia_air_pollution_cleaned.xlsx`
(24 Apr – 30 Oct 2026, about one reading per city per day). The model follows `AQI_Nowcasting_Final.ipynb`.

## Run

```bash
cd AeroPredict_Asia
pip install -r requirements.txt
streamlit run app.py
```

Trained results ship in `.cache/`, so the app starts in seconds. If the dataset changes, the first
launch retrains (about two minutes: the 14 notebook models on the chronological split) and caches the result.

## Pages

| Page | What it shows |
|---|---|
| **Nowcast · Current AQI** | Days from 15 Sep 2026 (unseen by the model). KPI tiles (population-weighted current scale, cities under a health alert, model accuracy, match against the reported class), a city map with health-alert rings, a nowcast matrix checked against the reported class, same-day guidance for the public, sensitive groups, schools and outdoor workers, and an alert-trigger trade-off chart |
| **Model Diagnostics** | Pick any of the notebook's 14 models (production model marked ★) and optionally a second model to compare, all scored on the chronological split: KPIs, leaderboard, confusion matrix, feature importance, per-class report, ROC / precision–recall curves, the health-alert trade-off, and the nowcast against a yesterday's-class baseline |
| **Spatial Telemetry** | All cities in the region coloured by nowcast or reported class, the regional mix of AQI classes over time, and pollutant and weather readings per city |

## Method

* **Task:** estimate each city's AQI class *now* from its weather, location, time and the previous day's readings. Today's pollutant readings are excluded, so the estimate does not depend on the reading it replaces. Covers only the 150 cities in the dataset.
* **Features:** the `AQI_Nowcasting_Final.ipynb` recipe: one-day lag features (yesterday's AQI class and pollutants, -1 plus a flag when there is no reading from exactly one day earlier), same-day pollutants and leakage columns dropped, cyclical hour and month, VIF-redundant columns dropped, label-encoded categoricals.
* **Validation (chronological split):** every model is trained on the 20,849 city-days before **15 Sep 2026** and tested on the 6,670 city-days from 15 Sep to 30 Oct, which it has never seen. This mirrors real use (build on past data, apply to new days). A random split overstates accuracy by 6–17 points (17 for the unpruned Decision Tree, 12 for tuned LightGBM), because neighbouring days of the same city fall on both sides. Early stopping for the pruned boosting models uses the latest 15% of the training days.
* **Model:** the notebook model with the best accuracy, weighted F1 and PR AUC on the unseen days, **Tuned Random Forest** (`PROD_MODEL` in `pipeline.py`).
* **Result (unseen days):** 67.3% accuracy, 0.670 weighted F1, PR AUC 0.703 and 97.4% within ±1 class. Simply repeating yesterday's AQI class scores 68.1% accuracy but has no probabilities (PR AUC 0.507), so the model is used for risk ranking and alerts rather than to beat persistence on the exact class.
* **Health alert:** a precautionary alert fires when P(class ≥ Poor) ≥ 0.30. On the unseen days it catches 88.3% of Poor-or-worse city-days with 79.7% precision.
* **All 14 notebook models** (chronological split, test accuracy): Tuned Random Forest 67.3%, Pruned Random Forest 66.9%, Pruned LightGBM 65.8%, Pruned XGBoost 65.6%, Random Forest 65.5%, Tuned XGBoost 65.0%, Pruned Decision Tree 63.9%, XGBoost 63.6%, Tuned LightGBM 63.5%, LightGBM 63.0%, Tuned Decision Tree 62.6%, Logistic Regression 61.7% (tuned identical), Decision Tree 51.4%. The constrained models generalise best to new days; the most flexible ones (fully grown trees and tuned LightGBM) lose the most.

## Limitations

* One snapshot per city per day (about 19–23 UTC), so the daily cycle is not modelled.
* The model uses each city's location and identity, so it does not apply to places outside the dataset.
* Reported AQI classes come from OpenWeather. Estimates support, and do not replace, official advisories.
