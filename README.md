# AeroPredict Asia — 1-Day Ahead AQI Predictive Intelligence

A Streamlit data product that forecasts **tomorrow's AQI class (1–5)** for 150 Asian cities,
built on `data/asia_air_pollution_cleaned.xlsx` (24 Apr – 30 Oct 2026, ~1 reading per city per day).

## Run

```bash
cd AeroPredict_Asia
pip install -r requirements.txt
streamlit run app.py
```

Trained models ship in `.cache/`, so the app starts in seconds. If the dataset changes, the first launch retrains (about 1.5 minutes) and caches the result.

## Pages

| Page | What it shows |
|---|---|
| **Overview & Forecast** | KPI tiles (regional T+1 scale, highest-risk city, regional mean, dispersion stagnation), a Folium map (satellite, dark or terrain basemap) with a T+24h dispersion halo, the T+24h predictive matrix sorted by risk (checked against what was actually observed when that is known), class probabilities, and a heatmap of the lookback window plus the forecast |
| **Nowcast · Unmonitored Areas** | Same-day estimate of the *current* AQI class anywhere within a chosen radius of the monitoring network: a gridded nowcast surface, click-to-inspect location estimates with editable weather inputs (what-if or a local reading), a precautionary health alert with same-day guidance for the public, sensitive groups, schools and outdoor workers, a monitor-outage simulator, and reliability-by-distance and alert-trigger charts |
| **Model Diagnostics** | Out-of-sample leaderboard compared with a persistence baseline, confusion matrix, XGBoost feature importance, daily backtest accuracy, and a replication of the notebook's same-time nowcast models |
| **Spatial Telemetry** | All stations in the region (T+1 forecast or today's observation), the regional mix of AQI classes over time, and pollutant and weather readings per station |

## Method

* **Task:** predict the next day's `target_aqi_class` from information available today: weather, pollutant readings, 3- and 7-day rolling AQI and PM2.5, pressure tendency, and season.
* **Split:** chronological. The models train on data before 15 Sep 2026 and are tested from 15 Sep to 30 Oct (6,525 city-days never seen in training).
* **Production model:** an equal-weight soft vote of Logistic Regression, Decision Tree, Random Forest and XGBoost, blended with a persistence prior (α = 0.2). α was chosen on a 21-day validation window inside the training period.
* **Result:** 69.0 % accuracy and 0.689 weighted F1, against 67.9 % and 0.679 for the persistence baseline ("tomorrow = today"). Each of the four models alone scores below persistence (64.7–67.5 %); only the blended ensemble beats it. Air quality persists strongly from day to day, so the ML gain is real but modest. Persistence still has slightly better recall on high-risk days (≥ Poor): 82.9 % against 81.2 %.
* **PM2.5 T+1:** an XGBoost regressor on log PM2.5 (MAE 8.6 µg/m³).
* **Notebook replication:** the `Data_Modelling.ipynb` baseline nowcasts are reproduced (random split, same-time weather → AQI): Logistic Regression 63.7 %, Decision Tree 65.7 %, Random Forest 74.8 %, XGBoost 73.2 %.

### Same-day nowcast for unmonitored areas

* **Task:** estimate the AQI class *now* at a place with no monitor, from its weather (temperature, humidity, pressure, wind, cloud, rain, visibility, condition), elevation proxy, location, season, and the same day's AQI and PM2.5 at the 8 nearest *other* monitors with their distances. The place's own pollutant readings and history are never used.
* **Validation:** 5-fold cross-validation grouped by city, so every score comes from cities the model never saw (27,519 city-days, 150 cities).
* **Model:** XGBoost on all inputs, blended with a weather-and-location-only XGBoost as the nearest monitor gets farther away (weather-only share rises from 0 at 200 km to 1 at 600 km).
* **Result:** 74.9 % accuracy, 0.748 weighted F1 and 96.2 % within ±1 class, against 73.7 % for copying the nearest monitor and 61.1 % for weather alone. Near the network (< 100 km) both reach about 86 %. The gain is largest far from monitors: 54.2 % vs 49.6 % at 200–400 km and 42.6 % vs 38.3 % beyond 400 km.
* **Health alert:** a precautionary alert fires when P(class ≥ Poor) ≥ 0.30. On held-out cities it catches 81.5 % of Poor-or-worse days with 81.2 % precision; copying the nearest monitor catches 78.9 % at 82.4 %.
* **Limitations:** grid-cell weather is interpolated from stations (a gridded weather product would make off-network estimates fully independent); data are one snapshot per day (≈19–23 UTC), so the daily cycle is not modelled.

The "Forecast issued on" slider runs the model as if it were that day. Dates before 15 Sep fall in the training period and are flagged *in-sample*.
