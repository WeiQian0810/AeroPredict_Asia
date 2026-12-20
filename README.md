# AeroPredict Asia — Same-Day AQI Nowcast

A Streamlit data product that estimates the **current AQI class (1–5)** for 150 Asian cities from their
weather, location and time, built on `data/asia_air_pollution_cleaned.xlsx`
(24 Apr – 30 Oct 2026, about one reading per city per day). The model follows `Data_Modelling.ipynb`.

## Run

```bash
cd AeroPredict_Asia
pip install -r requirements.txt
streamlit run app.py
```

Trained results ship in `.cache/`, so the app starts in seconds. If the dataset changes, the first
launch retrains (several minutes: 14 notebook models plus the 5-fold nowcast) and caches the result.

## Pages

| Page | What it shows |
|---|---|
| **Nowcast · Current AQI** | KPI tiles (population-weighted current scale, cities under a health alert, model accuracy, match against the reported class), a city map with health-alert rings, a nowcast matrix checked against the reported class, same-day guidance for the public, sensitive groups, schools and outdoor workers, and an alert-trigger trade-off chart |
| **Model Diagnostics** | Pick any of the notebook's 14 models (or the production nowcast) and optionally a second model to compare: KPIs, leaderboard, confusion matrix, feature importance, per-class report, ROC / precision–recall curves, the health-alert trade-off, and the nowcast against a previous-reading baseline |
| **Spatial Telemetry** | All cities in the region coloured by nowcast or reported class, the regional mix of AQI classes over time, and pollutant and weather readings per city |

## Method

* **Task:** estimate each city's AQI class *now* from its weather, location, time and the previous day's readings. Today's pollutant readings are excluded, so the estimate does not depend on the reading it replaces. Covers only the 150 cities in the dataset.
* **Features:** the `Data_Modelling.ipynb` recipe: one-day lag features (yesterday's AQI class and pollutants, -1 plus a flag when there is no reading from exactly one day earlier), same-day pollutants and leakage columns dropped, cyclical hour and month, VIF-redundant columns dropped, label-encoded categoricals.
* **Model:** the notebook's best model by weighted F1, Tuned LightGBM (`PROD_MODEL` in `pipeline.py`).
* **Validation:** 5-fold cross-validation over all 27,519 city-days. Every estimate shown in the app comes from the fold model that did not train on that row (the tuned model scores 100 % on its own training rows).
* **Result:** 76.8 % accuracy, 0.767 weighted F1 and 97.8 % within ±1 class, against 69.1 % for showing the city's previous reading.
* **Health alert:** a precautionary alert fires when P(class ≥ Poor) ≥ 0.30. It catches 85.3 % of Poor-or-worse city-days with 87.6 % precision.
* **Notebook replication** (stratified 80/20 random split, test accuracy): Tuned LightGBM 77.9 %, Tuned XGBoost 77.5 %, Random Forest 76.7 %, XGBoost 75.5 %, Pruned LightGBM 74.6 %, Pruned Random Forest 74.6 %, LightGBM 74.1 %, Pruned XGBoost 73.9 %, Tuned Random Forest 73.2 %, Pruned Decision Tree 70.5 %, Logistic Regression 70.2 % (tuned identical), Tuned Decision Tree 69.2 %, Decision Tree 68.5 %.

## Limitations

* One snapshot per city per day (about 19–23 UTC), so the daily cycle is not modelled.
* The model uses each city's location and identity, so it does not apply to places outside the dataset.
* Reported AQI classes come from OpenWeather. Estimates support, and do not replace, official advisories.
