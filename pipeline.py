"""
AeroPredict Asia - data + modelling pipeline.

Two model families are built from asia_air_pollution_cleaned.xlsx:

1. NOWCAST (replicates Data_Modelling.ipynb): classify the AQI class (1-5) from
   weather / location / time observed at the same moment. Random-split, same
   feature recipe as the notebook (pollutants dropped, cyclical hour/month,
   label-encoded categoricals).

2. T+1 FORECAST (the data product): each city has ~1 observation per day, so we
   predict TOMORROW's AQI class from what is known TODAY (today's weather,
   today's pollutant readings, recent AQI history). Split is chronological
   (train before CUTOFF, test after) so the backtest is genuinely out-of-sample.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_FILE = "asia_air_pollution_cleaned.xlsx"
_REPO_DATA = os.path.join(HERE, "data", _DATA_FILE)  # shipped with the repo (used when deployed)
DATA_PATH = os.environ.get(
    "AEROPREDICT_DATA",
    _REPO_DATA if os.path.exists(_REPO_DATA) else os.path.join(HERE, "..", _DATA_FILE),
)
CACHE_DIR = os.path.join(HERE, ".cache")
ARTIFACT_VERSION = "v3.0.0"
CUTOFF = pd.Timestamp("2026-09-15")  # forecast train < cutoff <= forecast test
CLASSES = [1, 2, 3, 4, 5]

AQI_META = {
    1: dict(label="Good", color="#10b981", advice="Air quality is satisfactory"),
    2: dict(label="Fair", color="#3b82f6", advice="Acceptable for most people"),
    3: dict(label="Moderate", color="#ca8a04", advice="Unhealthy for sensitive groups"),
    4: dict(label="Poor", color="#e11d48", advice="Unhealthy - limit outdoor exertion"),
    5: dict(label="Very Poor", color="#a855f7", advice="Very unhealthy - avoid outdoor activity"),
}

REGIONS = {
    "Southeast Asia (ASEAN)": ["Brunei", "Cambodia", "Indonesia", "Laos", "Malaysia",
                               "Myanmar", "Philippines", "Singapore", "Thailand", "Vietnam"],
    "South Asia": ["Afghanistan", "Bangladesh", "Bhutan", "India", "Maldives", "Nepal",
                   "Pakistan", "Sri Lanka"],
    "East Asia": ["China", "Hong Kong", "Japan", "Macao", "Mongolia", "North Korea",
                  "South Korea", "Taiwan"],
    "Central Asia": ["Kazakhstan", "Kyrgyzstan", "Tajikistan", "Turkmenistan", "Uzbekistan"],
    "West Asia & Caucasus": ["Armenia", "Azerbaijan", "Bahrain", "Georgia", "Iran", "Iraq",
                             "Israel", "Jordan", "Kuwait", "Lebanon", "Oman",
                             "Palestinian Territory", "Qatar", "Saudi Arabia", "Syria",
                             "Turkey", "United Arab Emirates", "Yemen"],
}
DEFAULT_STATIONS = {
    "Southeast Asia (ASEAN)": ["Bangkok", "Jakarta", "Kuala Lumpur", "Singapore",
                               "Quezon City", "Hanoi"],
}

# ----------------------------------------------------------------------------- data

def _fix_mojibake(s: str) -> str:
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    df["city_name"] = df["city_name"].map(_fix_mojibake)
    df["date"] = df["collection_time_utc"].dt.normalize()
    region_of = {c: r for r, cs in REGIONS.items() for c in cs}
    df["region"] = df["country_name"].map(region_of).fillna("Other")
    # one observation per city per day (keep the latest if duplicated)
    df = (df.sort_values("collection_time_utc")
            .drop_duplicates(["city_name", "date"], keep="last")
            .reset_index(drop=True))
    return df


# ----------------------------------------------------------------------------- nowcast (notebook replica)

NB_DROP = ["target_pm10", "target_pm25", "collection_time_utc", "sunrise_utc", "sunset_utc",
           "aqi", "aqi_label", "pm25_category", "pm2_5", "pm10", "co", "no", "no2", "o3",
           "so2", "nh3", "wind_pm25_interaction", "year", "rain_3h", "snow_3h",
           "date", "region"]


def nowcast_matrix(df: pd.DataFrame, encode: bool = True):
    """encode=True label-encodes categoricals (tree models); encode=False keeps the
    raw strings so Logistic Regression can one-hot them, as in the notebook."""
    d = df.drop(columns=[c for c in NB_DROP if c in df.columns]).copy()
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    X = d.drop(columns=["target_aqi_class"])
    y = d["target_aqi_class"]
    for c in X.select_dtypes(include="object").columns:
        X[c] = (LabelEncoder().fit_transform(X[c].astype(str)) if encode
                else X[c].astype(str))
    return X, y


# ----------------------------------------------------------------------------- T+1 forecast features

WEATHER_NUM = ["temp", "temp_min", "temp_max", "feels_like", "humidity", "pressure",
               "grnd_level", "sea_level", "visibility", "clouds_all", "wind_speed",
               "wind_deg", "rain_1h", "has_rain", "comfort_proxy",
               "pressure_temp_interaction", "temp_humidity_interaction"]
POLLUTANTS = ["pm2_5", "pm10", "co", "no", "no2", "o3", "so2", "nh3"]
GEO = ["geo_lat", "geo_lon", "city_population", "country_population"]
CAT = ["weather_main", "wind_compass"]


def build_forecast_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (city, day) with today's features and tomorrow's target."""
    d = df.sort_values(["city_name", "date"]).copy()
    g = d.groupby("city_name", group_keys=False)

    d["aqi_today"] = d["target_aqi_class"]
    d["aqi_lag1"] = g["target_aqi_class"].shift(1)
    d["aqi_roll3"] = g["target_aqi_class"].transform(lambda s: s.rolling(3, 1).mean())
    d["aqi_roll7"] = g["target_aqi_class"].transform(lambda s: s.rolling(7, 1).mean())
    d["aqi_max7"] = g["target_aqi_class"].transform(lambda s: s.rolling(7, 1).max())
    d["pm25_roll3"] = g["pm2_5"].transform(lambda s: s.rolling(3, 1).mean())
    d["pm25_roll7"] = g["pm2_5"].transform(lambda s: s.rolling(7, 1).mean())
    d["wind_roll3"] = g["wind_speed"].transform(lambda s: s.rolling(3, 1).mean())
    d["humidity_roll3"] = g["humidity"].transform(lambda s: s.rolling(3, 1).mean())
    d["aqi_trend"] = d["aqi_today"] - d["aqi_lag1"]
    d["pressure_tend"] = d["pressure"] - g["pressure"].shift(1)
    d["city_mean_aqi"] = g["target_aqi_class"].transform(
        lambda s: s.expanding().mean())  # only past + today -> no look-ahead

    tgt_date = d["date"] + pd.Timedelta(days=1)
    d["tgt_dow"] = tgt_date.dt.dayofweek
    d["tgt_doy_sin"] = np.sin(2 * np.pi * tgt_date.dt.dayofyear / 365.25)
    d["tgt_doy_cos"] = np.cos(2 * np.pi * tgt_date.dt.dayofyear / 365.25)

    nxt_date = g["date"].shift(-1)
    gap_ok = (nxt_date - d["date"]) == pd.Timedelta(days=1)
    d["y_next"] = g["target_aqi_class"].shift(-1).where(gap_ok)
    d["pm25_next"] = g["pm2_5"].shift(-1).where(gap_ok)

    for c in CAT:
        d[c + "_code"] = d[c].astype("category").cat.codes
    return d


FORECAST_FEATURES = (WEATHER_NUM + POLLUTANTS + GEO +
                     ["aqi_today", "aqi_lag1", "aqi_roll3", "aqi_roll7", "aqi_max7",
                      "pm25_roll3", "pm25_roll7", "wind_roll3", "humidity_roll3",
                      "aqi_trend", "pressure_tend", "city_mean_aqi",
                      "tgt_dow", "tgt_doy_sin", "tgt_doy_cos"] +
                     [c + "_code" for c in CAT])

# boosted / single-tree models use a reduced set: city-identifying columns let deep
# trees memorise individual cities and overfit the chronological split
TREE_FEATURES = [f for f in FORECAST_FEATURES
                 if f not in ("city_population", "country_population", "geo_lon")]
VAL_DAYS = 21
ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

FRIENDLY = {
    "aqi_today": "AQI class today", "aqi_lag1": "AQI class yesterday",
    "aqi_roll3": "AQI 3-day mean", "aqi_roll7": "AQI 7-day mean", "aqi_max7": "AQI 7-day max",
    "pm25_roll3": "PM2.5 3-day mean", "pm25_roll7": "PM2.5 7-day mean",
    "wind_roll3": "Wind 3-day mean", "humidity_roll3": "Humidity 3-day mean",
    "aqi_trend": "AQI day-on-day change", "pressure_tend": "Pressure tendency",
    "city_mean_aqi": "City historical mean AQI", "tgt_dow": "Target day-of-week",
    "tgt_doy_sin": "Season (sin)", "tgt_doy_cos": "Season (cos)",
    "pm2_5": "PM2.5 today", "pm10": "PM10 today", "o3": "O3 today", "co": "CO today",
    "no2": "NO2 today", "so2": "SO2 today", "nh3": "NH3 today", "no": "NO today",
    "geo_lat": "Latitude", "geo_lon": "Longitude", "grnd_level": "Ground-level pressure",
    "weather_main_code": "Weather condition", "wind_compass_code": "Wind direction",
}


# ----------------------------------------------------------------------------- artefacts

@dataclass
class Artifacts:
    frame: pd.DataFrame                    # full feature frame (all rows)
    models: dict                           # name -> fitted classifier (T+1)
    pm25_model: XGBRegressor
    leaderboard: pd.DataFrame              # T+1 test metrics
    confusion: dict                        # name -> confusion matrix (T+1 test)
    daily_acc: pd.DataFrame                # date x model accuracy on test
    importance: pd.DataFrame
    nowcast_board: pd.DataFrame            # notebook-replica metrics
    nowcast_confusion: np.ndarray
    pm25_mae: float
    meta: dict = field(default_factory=dict)


def _metrics(y, p):
    return dict(
        Accuracy=accuracy_score(y, p),
        **{"Weighted F1": f1_score(y, p, average="weighted"),
           "Macro F1": f1_score(y, p, average="macro"),
           "Within ±1 class": float(np.mean(np.abs(np.asarray(y) - np.asarray(p)) <= 1)),
           "High-risk recall (≥4)": float(np.mean(np.asarray(p)[np.asarray(y) >= 4] >= 4))
           if (np.asarray(y) >= 4).any() else np.nan},
    )


class EnsembleClassifier:
    """Soft-vote of members, optionally blended with a persistence prior:
    p = alpha * onehot(today's class) + (1 - alpha) * sum(w_i * p_i)."""

    def __init__(self, members, weights, alpha=0.0):
        self.members, self.weights, self.alpha = members, weights, alpha
        self.classes_ = np.asarray(CLASSES)

    def predict_proba(self, X):
        p = sum(w * m.predict_proba(X) for m, w in zip(self.members, self.weights))
        if self.alpha:
            p = self.alpha * PersistenceClassifier().predict_proba(X) + (1 - self.alpha) * p
        return p

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class ColumnModel:
    """Wraps a sklearn-style classifier so every model in the ensemble takes the same
    feature frame and returns probabilities over CLASSES (1-5).

    cols       - fixed subset of columns the model sees (None = all)
    fill       - value for NaN inputs (lag features are NaN on a city's first day);
                 None leaves NaNs in place (XGBoost / imputing pipelines handle them)
    zero_based - the estimator wants labels 0-4 (XGBoost), so shift on fit/predict
    """

    def __init__(self, m, cols=None, fill=None, zero_based=False):
        self.m, self.cols, self.fill, self.zero_based = m, cols, fill, zero_based
        self.classes_ = np.asarray(CLASSES)

    def _x(self, X):
        X = X if self.cols is None else X[self.cols]
        return X if self.fill is None else X.fillna(self.fill)

    def fit(self, X, y):
        self.m.fit(self._x(X), np.asarray(y) - 1 if self.zero_based else y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self._x(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class PersistenceClassifier:
    """Baseline: tomorrow = today."""
    classes_ = np.array(CLASSES)

    def predict(self, X):
        return X["aqi_today"].to_numpy().astype(int)

    def predict_proba(self, X):
        p = np.full((len(X), 5), 0.0)
        p[np.arange(len(X)), X["aqi_today"].to_numpy().astype(int) - 1] = 1.0
        return p


def train_all(df: pd.DataFrame) -> Artifacts:
    # ---------- nowcast replica (notebook)
    Xn, yn = nowcast_matrix(df)
    Xn_raw, _ = nowcast_matrix(df, encode=False)
    Xtr, Xte, ytr, yte = train_test_split(Xn, yn, test_size=0.2, stratify=yn, random_state=42)
    Xtr_raw, Xte_raw = Xn_raw.loc[Xtr.index], Xn_raw.loc[Xte.index]  # same rows, for LR
    cat_cols = Xn_raw.select_dtypes(include="object").columns.tolist()
    num_cols = [c for c in Xn_raw.columns if c not in cat_cols]
    rows, now_cm = [], None
    for name, mdl, raw in [
        ("Logistic Regression (baseline)", Pipeline([
            ("preprocess", ColumnTransformer([
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42))]), True),
        ("Decision Tree (baseline)", DecisionTreeClassifier(random_state=42), False),
        ("Decision Tree (tuned)", DecisionTreeClassifier(max_depth=10, min_samples_split=20,
                                                         min_samples_leaf=10, random_state=42),
         False),
        ("Random Forest (baseline)", RandomForestClassifier(random_state=42, n_jobs=-1), False),
        ("Random Forest (tuned)", RandomForestClassifier(n_estimators=200, max_depth=15,
                                                         min_samples_split=20, min_samples_leaf=10,
                                                         random_state=42, n_jobs=-1), False),
        ("XGBoost (baseline)", ColumnModel(XGBClassifier(
            objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
            random_state=42, n_jobs=-1), zero_based=True), False),
    ]:
        a, b = (Xtr_raw, Xte_raw) if raw else (Xtr, Xte)
        mdl.fit(a, ytr)
        p = mdl.predict(b)
        rows.append(dict(Model=name, **{"Train Accuracy": accuracy_score(ytr, mdl.predict(a))},
                         **_metrics(yte, p)))
        if name == "Random Forest (baseline)":
            now_cm = confusion_matrix(yte, p, labels=CLASSES)
    nowcast_board = pd.DataFrame(rows)

    # ---------- T+1 forecast
    fr = build_forecast_frame(df)
    lab = fr.dropna(subset=["y_next"]).copy()
    lab["y_next"] = lab["y_next"].astype(int)
    tr, te = lab[lab["date"] < CUTOFF], lab[lab["date"] >= CUTOFF]
    Xtr, ytr, Xte, yte = tr[FORECAST_FEATURES], tr["y_next"], te[FORECAST_FEATURES], te["y_next"]

    def make_lr():
        # linear model: impute day-1 lag NaNs, standardise, multinomial LR
        return ColumnModel(make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=42)))

    def make_dt():
        # depth-limited: an unpruned tree memorises cities and overfits the time split
        return ColumnModel(DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=50, random_state=42), TREE_FEATURES, fill=-1)

    def make_rf():
        return ColumnModel(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, max_features="sqrt",
            random_state=42, n_jobs=-1), fill=-1)

    def make_xgb():
        # shallow, heavily regularised boosting; handles NaN natively
        return ColumnModel(XGBClassifier(
            objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
            n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0,
            random_state=42, n_jobs=-1), TREE_FEATURES, zero_based=True)

    makers = [make_lr, make_dt, make_rf, make_xgb]
    weights = [1 / len(makers)] * len(makers)

    # choose the persistence-prior weight on a validation window INSIDE the training period
    val_start = CUTOFF - pd.Timedelta(days=VAL_DAYS)
    itr, iva = tr[tr["date"] < val_start], tr[tr["date"] >= val_start]
    m0 = [mk().fit(itr[FORECAST_FEATURES], itr["y_next"]) for mk in makers]
    alpha_scores = {}
    for a in ALPHA_GRID:
        e = EnsembleClassifier(m0, weights, alpha=a)
        alpha_scores[a] = f1_score(iva["y_next"], e.predict(iva[FORECAST_FEATURES]),
                                   average="weighted")
    alpha = max(alpha_scores, key=alpha_scores.get)

    lr, dt, rf, xgb = [mk().fit(Xtr, ytr) for mk in makers]
    members = [lr, dt, rf, xgb]
    models = {
        "Hybrid Ensemble (LR + DT + RF + XGBoost + persistence prior)":
            EnsembleClassifier(members, weights, alpha=alpha),
        "Ensemble (LR + DT + RF + XGBoost)": EnsembleClassifier(members, weights),
        "Logistic Regression": lr,
        "Decision Tree": dt,
        "Random Forest": rf,
        "XGBoost": xgb,
        "Persistence baseline (tomorrow = today)": PersistenceClassifier(),
    }

    rows, cms, daily = [], {}, []
    for name, m in models.items():
        p = m.predict(Xte)
        rows.append(dict(Model=name, **{"Train Accuracy": accuracy_score(ytr, m.predict(Xtr))},
                         **_metrics(yte, p)))
        cms[name] = confusion_matrix(yte, p, labels=CLASSES)
        daily.append(pd.DataFrame({"date": te["date"] + pd.Timedelta(days=1), "model": name,
                                   "hit": (p == yte.to_numpy()).astype(float)}))
    leaderboard = pd.DataFrame(rows)
    daily_acc = (pd.concat(daily).groupby(["date", "model"])["hit"].mean()
                 .rename("accuracy").reset_index())

    # XGBoost total-gain importance (features never used in a split are absent -> 0)
    xgb_gain = xgb.m.get_booster().get_score(importance_type="total_gain")
    imp = pd.DataFrame({"feature": TREE_FEATURES,
                        "gain": [xgb_gain.get(f, 0.0) for f in TREE_FEATURES]})
    imp["gain"] = imp["gain"] / imp["gain"].sum()
    imp["label"] = imp["feature"].map(lambda f: FRIENDLY.get(f, f.replace("_", " ").capitalize()))
    imp = imp.sort_values("gain", ascending=False)

    # PM2.5 next-day regressor (log space)
    labp = lab.dropna(subset=["pm25_next"])
    trp, tep = labp[labp["date"] < CUTOFF], labp[labp["date"] >= CUTOFF]
    pm = XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=5,
                      min_child_weight=30, subsample=0.8, colsample_bytree=0.8,
                      tree_method="hist", random_state=42, n_jobs=-1)
    pm.fit(trp[FORECAST_FEATURES], np.log1p(trp["pm25_next"]))
    pm_mae = mean_absolute_error(tep["pm25_next"], np.expm1(pm.predict(tep[FORECAST_FEATURES])))

    return Artifacts(
        frame=fr, models=models, pm25_model=pm, leaderboard=leaderboard, confusion=cms,
        daily_acc=daily_acc, importance=imp, nowcast_board=nowcast_board,
        nowcast_confusion=now_cm, pm25_mae=pm_mae,
        meta=dict(n_train=len(tr), n_test=len(te), cutoff=CUTOFF,
                  first_date=df["date"].min(), last_date=df["date"].max(),
                  n_cities=df["city_name"].nunique(), n_rows=len(df),
                  trained_at=pd.Timestamp.now(), alpha=alpha,
                  alpha_scores=alpha_scores, val_start=val_start),
    )


def load_artifacts(path: str = DATA_PATH) -> Artifacts:
    """Train once, then reuse a disk cache keyed by the data file's mtime."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = f"{int(os.path.getmtime(path))}_{ARTIFACT_VERSION}"
    cache = os.path.join(CACHE_DIR, f"artifacts_{key}.joblib")
    if os.path.exists(cache):
        try:
            return joblib.load(cache)
        except Exception:
            pass
    art = train_all(load_raw(path))
    joblib.dump(art, cache, compress=3)
    return art


# ----------------------------------------------------------------------------- inference

def run_inference(art: Artifacts, model_name: str, cities: list[str], as_of: pd.Timestamp
                  ) -> pd.DataFrame:
    fr = art.frame
    today = fr[(fr["date"] == as_of) & (fr["city_name"].isin(cities))].copy()
    if today.empty:
        return today
    X = today[FORECAST_FEATURES]
    m = art.models[model_name]
    proba = m.predict_proba(X)
    today["pred"] = np.asarray(CLASSES)[proba.argmax(1)]
    today["confidence"] = proba.max(1)
    today["expected"] = proba @ np.asarray(CLASSES)
    for i, c in enumerate(CLASSES):
        today[f"p{c}"] = proba[:, i]
    today["pm25_pred"] = np.expm1(art.pm25_model.predict(X))
    today["delta"] = today["pred"] - today["aqi_today"]
    today["actual_next"] = today["y_next"]
    today["out_of_sample"] = as_of >= art.meta["cutoff"]
    return today.sort_values(["pred", "expected"], ascending=False)


def stagnation(row) -> tuple[str, str, float]:
    """Simple dispersion-stagnation index (0-1) from wind, humidity and rain."""
    wind = float(row["wind_speed"])          # m/s
    rh = float(row["humidity"])
    calm = np.clip((3.0 - wind) / 3.0, 0, 1)
    moist = np.clip((rh - 60) / 35.0, 0, 1)
    dry = 0.0 if row["has_rain"] else 1.0
    idx = float(0.55 * calm + 0.30 * moist + 0.15 * dry)
    if idx >= 0.6:
        return "Wind Stagnation & Humidity Trap", "Calm layer", idx
    if idx >= 0.35:
        return "Weak Ventilation", "Limited mixing", idx
    return "Good Dispersion", "Well-mixed", idx
