# AeroPredict Asia — 1-Day Ahead AQI Predictive Intelligence

A Streamlit data product that forecasts **tomorrow's AQI class (1–5)** for 150 Asian cities,
built on `data/asia_air_pollution_cleaned.xlsx` (24 Apr – 30 Oct 2026, ~1 reading per city per day).

## Run

```bash
cd AeroPredict_Asia
pip install -r requirements.txt
streamlit run app.py
```

The first launch trains all models (about 1 minute) and caches them in `.cache/`. Later launches are instant.

## Pages

| Page | What it shows |
|---|---|
| **Overview & Forecast** | KPI tiles (regional T+1 scale, highest-risk city, regional mean, dispersion stagnation), a Folium map (satellite, dark or terrain basemap) with a T+24h dispersion halo, the T+24h predictive matrix sorted by risk (checked against what was actually observed when that is known), class probabilities, and a heatmap of the lookback window plus the forecast |
| **Model Diagnostics** | Out-of-sample leaderboard compared with a persistence baseline, confusion matrix, XGBoost feature importance, daily backtest accuracy, and a replication of the notebook's same-time nowcast models |
| **Spatial Telemetry** | All stations in the region (T+1 forecast or today's observation), the regional mix of AQI classes over time, and pollutant and weather readings per station |

## Method

* **Task:** predict the next day's `target_aqi_class` from information available today: weather, pollutant readings, 3- and 7-day rolling AQI and PM2.5, pressure tendency, and season.
* **Split:** chronological. The models train on data before 15 Sep 2026 and are tested from 15 Sep to 30 Oct (6,525 city-days never seen in training).
* **Production model:** an equal-weight soft vote of Logistic Regression, Decision Tree, Random Forest and XGBoost, blended with a persistence prior (α = 0.2). α was chosen on a 21-day validation window inside the training period.
* **Result:** 69.0 % accuracy and 0.689 weighted F1, against 67.9 % and 0.679 for the persistence baseline ("tomorrow = today"). Each of the four models alone scores below persistence (64.7–67.5 %); only the blended ensemble beats it. Air quality persists strongly from day to day, so the ML gain is real but modest. Persistence still has slightly better recall on high-risk days (≥ Poor): 82.9 % against 81.2 %.
* **PM2.5 T+1:** an XGBoost regressor on log PM2.5 (MAE 8.6 µg/m³).
* **Notebook replication:** the `Data_Modelling.ipynb` baseline nowcasts are reproduced (random split, same-time weather → AQI): Logistic Regression 63.7 %, Decision Tree 65.7 %, Random Forest 74.8 %, XGBoost 73.2 %.

The "Forecast issued on" slider runs the model as if it were that day. Dates before 15 Sep fall in the training period and are flagged *in-sample*.
