"""
AeroPredict Asia - data + modelling pipeline (same-day AQI nowcast).

Estimates each dataset city's CURRENT AQI class (1-5) from its weather, location, time and
the city's previous-day readings (lag features), following AQI_Nowcasting_Final.ipynb: same-day
pollutant readings dropped, cyclical hour/month, VIF-redundant columns dropped,
label-encoded categoricals.

* Chronological evaluation: every model is trained on city-days before CUTOFF (15 Sep 2026)
  and tested on the city-days from CUTOFF onwards, which the models have never seen. This is
  how the nowcast would be used: built on past data, then applied to new days.
* Notebook models: the notebook's 14 models, with the settings chosen in AQI_Nowcasting_Final.ipynb,
  refit on the chronological training period.
* Production nowcast: PROD_MODEL (Tuned Random Forest), the most accurate model on the unseen days.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_FILE = "asia_air_pollution_cleaned.xlsx"
_REPO_DATA = os.path.join(HERE, "data", _DATA_FILE)  # shipped with the repo (used when deployed)
DATA_PATH = os.environ.get(
    "AEROPREDICT_DATA",
    _REPO_DATA if os.path.exists(_REPO_DATA) else os.path.join(HERE, "..", _DATA_FILE),
)
CACHE_DIR = os.path.join(HERE, ".cache")
ARTIFACT_VERSION = "v6.2.0"   # tuned XGBoost / LightGBM = AQI_Nowcasting_Final.ipynb's 15-candidate search results
PROD_MODEL = "Tuned Random Forest"        # nowcast model: best accuracy and PR AUC on the unseen days
CUTOFF = pd.Timestamp("2026-09-15")       # train on days before, test on days from this date
VAL_SHARE = 0.15                          # latest share of the training days used for early stopping
CLASSES = [1, 2, 3, 4, 5]
NC_ALERT_DEFAULT = 0.30                   # P(class >= Poor) that triggers a precautionary alert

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
    df["_row"] = np.arange(len(df))         # links back to notebook_matrix_v2 rows
    df["city_name"] = df["city_name"].map(_fix_mojibake)
    df["date"] = df["collection_time_utc"].dt.normalize()
    region_of = {c: r for r, cs in REGIONS.items() for c in cs}
    df["region"] = df["country_name"].map(region_of).fillna("Other")
    # one observation per city per day (keep the latest if duplicated)
    df = (df.sort_values("collection_time_utc")
            .drop_duplicates(["city_name", "date"], keep="last")
            .reset_index(drop=True))
    return df


# ----------------------------------------------------------------------------- notebook recipe

FRIENDLY = {
    "geo_lat": "Latitude", "geo_lon": "Longitude", "grnd_level": "Ground-level pressure",
    "temp_min": "Temp min", "temp_max": "Temp max", "feels_like": "Feels-like temp",
    "comfort_proxy": "Comfort proxy", "temp_humidity_interaction": "Temp × humidity",
    "pressure_temp_interaction": "Pressure × temp", "city_population": "City population",
    "country_population": "Country population", "hour_sin": "Hour (sin)", "hour_cos": "Hour (cos)",
    "month_sin": "Month (sin)", "month_cos": "Month (cos)", "clouds_all": "Cloud cover",
    "wind_speed": "Wind speed", "wind_deg": "Wind direction", "sea_level": "Sea-level pressure",
    "aqi_lag1": "Yesterday's AQI class", "pm2_5_lag1": "Yesterday's PM2.5", "pm10_lag1": "Yesterday's PM10",
    "co_lag1": "Yesterday's CO", "no2_lag1": "Yesterday's NO₂", "o3_lag1": "Yesterday's O₃",
    "so2_lag1": "Yesterday's SO₂", "lag_missing": "No reading yesterday", "country_code": "Country",
    "city_name": "City",
}

# same-day public-health guidance per AQI class (OpenWeather 1–5 scale)
HEALTH_ADVICE = {
    1: {"General public": "Ideal for outdoor activity.",
        "Sensitive groups": "No precautions needed.",
        "Schools & outdoor events": "Normal outdoor schedule.",
        "Outdoor workers": "Normal work."},
    2: {"General public": "Outdoor activity is fine.",
        "Sensitive groups": "Unusually sensitive people should watch for symptoms.",
        "Schools & outdoor events": "Normal outdoor schedule.",
        "Outdoor workers": "Normal work."},
    3: {"General public": "Fine for most people; consider shortening intense exercise.",
        "Sensitive groups": "Reduce prolonged or heavy outdoor exertion; keep reliever medication at hand.",
        "Schools & outdoor events": "Move strenuous PE indoors for pupils with asthma.",
        "Outdoor workers": "Schedule heavy tasks for cleaner hours and take regular breaks."},
    4: {"General public": "Reduce prolonged outdoor exertion.",
        "Sensitive groups": "Avoid outdoor exertion; stay indoors with windows closed.",
        "Schools & outdoor events": "Hold PE and recess indoors; postpone outdoor events.",
        "Outdoor workers": "Rotate tasks and provide well-fitted N95/FFP2 masks."},
    5: {"General public": "Avoid outdoor exertion; wear a well-fitted N95 mask outdoors.",
        "Sensitive groups": "Remain indoors, use an air purifier, seek care if symptoms appear.",
        "Schools & outdoor events": "Cancel outdoor activities; follow local authority guidance.",
        "Outdoor workers": "Limit outdoor work; respirators and frequent indoor breaks."},
}



# ----------------------------------------------------------------------------- modelling

def _metrics(y, p):
    return dict(
        Accuracy=accuracy_score(y, p),
        **{"Weighted F1": f1_score(y, p, average="weighted"),
           "Macro F1": f1_score(y, p, average="macro"),
           "Within ±1 class": float(np.mean(np.abs(np.asarray(y) - np.asarray(p)) <= 1)),
           "High-risk recall (≥4)": float(np.mean(np.asarray(p)[np.asarray(y) >= 4] >= 4))
           if (np.asarray(y) >= 4).any() else np.nan},
    )


# ----------------------------------------------------------------------------- notebook models (current)

NB_LAG_SOURCE = ["pm2_5", "pm10", "co", "no2", "o3", "so2"]
NB_DROP_V2 = ["target_pm10", "target_pm25", "collection_time_utc", "sunrise_utc", "sunset_utc",
              "aqi", "aqi_label", "pm25_category", "pm2_5", "pm10", "co", "no", "no2", "o3",
              "so2", "nh3", "wind_pm25_interaction"]
NB_REDUNDANT = ["temp_min", "temp_max", "feels_like", "pressure_temp_interaction", "comfort_proxy",
                "sea_level", "country_name", "aqi_roll3", "pm2_5_roll3", "month", "hour"]


def notebook_matrix_v2(path: str = DATA_PATH):
    """AQI_Nowcasting_Final.ipynb feature recipe, step for step: one-day lag features (only when the
    previous reading is exactly one day earlier, else -1 plus a lag_missing flag), pollutant /
    leakage columns dropped, cyclical hour & month, constant and VIF-redundant columns dropped.
    Returns (X label-encoded for tree models, X with raw categoricals for Logistic Regression, y,
    the date of each row)."""
    df = pd.read_excel(path)
    df["date"] = df["collection_time_utc"].dt.normalize()
    s = df.sort_values(["city_name", "date"])
    g = s.groupby("city_name")
    prev_is_yesterday = (s["date"] - g["date"].shift(1)) == pd.Timedelta(days=1)
    for c in NB_LAG_SOURCE:
        df[f"{c}_lag1"] = g[c].shift(1).where(prev_is_yesterday)
    df["aqi_lag1"] = g["target_aqi_class"].shift(1).where(prev_is_yesterday)
    df["pm2_5_roll3"] = g["pm2_5"].transform(lambda v: v.shift(1).rolling(3, min_periods=1).mean())
    df["aqi_roll3"] = g["target_aqi_class"].transform(lambda v: v.shift(1).rolling(3, min_periods=1).mean())
    lag_cols = [f"{c}_lag1" for c in NB_LAG_SOURCE] + ["aqi_lag1", "pm2_5_roll3", "aqi_roll3"]
    df["lag_missing"] = df["aqi_lag1"].isna().astype(int)
    df[lag_cols] = df[lag_cols].fillna(-1)
    dates = df["date"].copy()
    df = df.drop(columns=["date"] + NB_DROP_V2)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df = df.drop(columns=[c for c in df.columns if df[c].nunique() == 1])
    df = df.drop(columns=[c for c in NB_REDUNDANT if c in df.columns])
    y = df["target_aqi_class"]
    X_raw = df.drop(columns=["target_aqi_class"])
    X = X_raw.copy()
    for c in X.select_dtypes(include="object").columns:
        X[c] = LabelEncoder().fit_transform(X[c])
    return X, X_raw, y, dates


FAMILY_COLORS = {"Decision Tree": "#f59e0b", "Random Forest": "#10b981", "Logistic Regression": "#94a3b8",
                 "XGBoost": "#38bdf8", "LightGBM": "#a78bfa", "Production": "#f472b6"}


def _xgb(**kw):
    return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                         random_state=42, n_jobs=-1, **kw)


def notebook_models_v2(num_cols, cat_cols):
    """The 14 models of AQI_Nowcasting_Final.ipynb's final comparison (tuned = the notebook's best
    search parameters; pruned = its regularised / early-stopped versions).
    Each entry: (name, family, kind, estimator, settings text). kind: 'tree' | 'lr' | 'xgb' | 'lgbm'."""
    from lightgbm import LGBMClassifier

    def lr(C=1.0):
        return Pipeline([("preprocess", ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])),
            ("classifier", LogisticRegression(C=C, max_iter=2000, random_state=42))])

    return [
        ("Baseline Decision Tree", "Decision Tree", "tree", DecisionTreeClassifier(random_state=42),
         "default (unpruned)"),
        ("Tuned Decision Tree", "Decision Tree", "tree",
         DecisionTreeClassifier(max_depth=10, min_samples_split=20, min_samples_leaf=10, random_state=42),
         "max_depth=10 · min_samples_split=20 · min_samples_leaf=10"),
        ("Pruned Decision Tree", "Decision Tree", "tree",
         DecisionTreeClassifier(ccp_alpha=0.0002581597059562721, random_state=42),  # unrounded search value
         "cost-complexity pruning · ccp_alpha≈0.000258 (5-fold CV)"),
        ("Random Forest", "Random Forest", "tree", RandomForestClassifier(random_state=42, n_jobs=-1),
         "default · 100 trees"),
        ("Tuned Random Forest", "Random Forest", "tree",
         RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=20, min_samples_leaf=10,
                                random_state=42, n_jobs=-1),
         "200 trees · max_depth=15 · min_samples_split=20 · min_samples_leaf=10"),
        ("Pruned Random Forest", "Random Forest", "tree",
         RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_leaf=5, max_features="sqrt",
                                random_state=42, n_jobs=-1),
         "300 trees · max_depth=15 · min_samples_leaf=5 · max_features=sqrt"),
        ("Logistic Regression", "Logistic Regression", "lr", lr(), "C=1 · scaled numerics + one-hot categoricals"),
        ("Tuned Logistic Regression", "Logistic Regression", "lr", lr(1.0),
         "GridSearch best: C=1 · class_weight=None (same as baseline)"),
        ("XGBoost", "XGBoost", "xgb", _xgb(), "default · hist"),
        ("Tuned XGBoost", "XGBoost", "xgb",
         XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                       random_state=42, n_jobs=1, n_estimators=200, max_depth=7, learning_rate=0.05,
                       min_child_weight=3, subsample=1.0, colsample_bytree=0.8, reg_lambda=1),
         "RandomizedSearch best: 200 trees · depth 7 · lr 0.05 · min_child_weight 3 · colsample 0.8 · λ=1"),
        ("Pruned XGBoost", "XGBoost", "xgb",
         _xgb(n_estimators=2000, learning_rate=0.05, max_depth=5, min_child_weight=10, gamma=1,
              subsample=0.8, colsample_bytree=0.7, reg_lambda=10, early_stopping_rounds=50),
         "depth 5 · gamma 1 · λ=10 · lr 0.05 · early stopping on the latest 15% of training days"),
        ("LightGBM", "LightGBM", "lgbm",
         LGBMClassifier(objective="multiclass", random_state=42, n_jobs=-1, verbose=-1), "default"),
        ("Tuned LightGBM", "LightGBM", "lgbm",
         LGBMClassifier(objective="multiclass", subsample_freq=1, random_state=42, n_jobs=1, verbose=-1,
                        n_estimators=200, num_leaves=31, max_depth=8, learning_rate=0.1, min_child_samples=10,
                        subsample=1.0, colsample_bytree=1.0, reg_lambda=1),
         "RandomizedSearch best: 200 trees · 31 leaves · depth 8 · lr 0.1 · min_child_samples 10 · λ=1"),
        ("Pruned LightGBM", "LightGBM", "lgbm",
         LGBMClassifier(objective="multiclass", n_estimators=3000, learning_rate=0.05, num_leaves=15,
                        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                        reg_lambda=10, random_state=42, n_jobs=-1, verbose=-1),
         "15 leaves · min_child_samples 100 · λ=10 · lr 0.05 · early stopping on the latest 15% of training days"),
    ]


def _importance(kind, est, columns):
    """Normalised importance per input column (sums to 1)."""
    if kind == "lr":
        pre, clf = est.named_steps["preprocess"], est.named_steps["classifier"]
        coef = pd.Series(np.abs(clf.coef_).mean(0), index=pre.get_feature_names_out())
        # one value per original column: numeric -> its |coef|, categorical -> strongest level
        orig = {}
        for name, v in coef.items():
            part, rest = name.split("__", 1)
            col = rest if part == "num" else next(c for c in columns if rest.startswith(c + "_"))
            orig[col] = max(orig.get(col, 0.0), v)
        raw = pd.Series(orig).reindex(columns).fillna(0.0)
    elif kind == "lgbm":
        raw = pd.Series(est.booster_.feature_importance("gain"), index=columns)
    else:
        raw = pd.Series(est.feature_importances_, index=columns)
    raw = raw / raw.sum() if raw.sum() > 0 else raw
    imp = raw.rename("gain").rename_axis("feature").reset_index()
    imp["label"] = imp["feature"].map(lambda f: FRIENDLY.get(f, f.replace("_", " ").capitalize()))
    return imp.sort_values("gain", ascending=False).reset_index(drop=True)


def train_notebook_models(path: str = DATA_PATH, log=print):
    """Fit the notebook's 14 models on the city-days before CUTOFF and keep their probabilities for
    the city-days from CUTOFF onwards, so the app can compute any diagnostic for any model."""
    X, X_raw, y, dates = notebook_matrix_v2(path)
    tr = (dates < CUTOFF).to_numpy()
    Xtr, Xte, ytr, yte = X[tr], X[~tr], y[tr], y[~tr]
    Xtr_raw, Xte_raw = X_raw.loc[Xtr.index], X_raw.loc[Xte.index]
    cat_cols = X_raw.select_dtypes(include="object").columns.tolist()
    num_cols = [c for c in X_raw.columns if c not in cat_cols]
    # early stopping watches the latest training days, so it also never sees the test period
    order = dates[tr].sort_values(kind="stable").index
    n_val = int(round(VAL_SHARE * len(order)))
    Xfit, Xval, yfit, yval = X.loc[order[:-n_val]], X.loc[order[-n_val:]], y.loc[order[:-n_val]], y.loc[order[-n_val:]]

    models, fitted_lr = [], None
    for name, family, kind, est, settings in notebook_models_v2(num_cols, cat_cols):
        log(f"  training {name}…")
        extra = ""
        if kind == "lr":
            if fitted_lr is None:          # tuned LR == baseline LR (GridSearch picked C=1, no weights)
                fitted_lr = est.fit(Xtr_raw, ytr)
            est = fitted_lr
            p_tr, proba = est.predict(Xtr_raw), est.predict_proba(Xte_raw)
        elif kind == "xgb":
            if name.startswith("Pruned"):
                est.fit(Xfit, yfit - 1, eval_set=[(Xval, yval - 1)], verbose=False)
                extra = f"{est.best_iteration + 1} trees kept"
            else:
                est.fit(Xtr, ytr - 1)
            p_tr, proba = est.predict(Xtr) + 1, est.predict_proba(Xte)
        elif kind == "lgbm" and name.startswith("Pruned"):
            from lightgbm import early_stopping
            est.fit(Xfit, yfit, eval_set=[(Xval, yval)], callbacks=[early_stopping(50, verbose=False)])
            extra = f"{est.best_iteration_} trees kept"
            p_tr, proba = est.predict(Xtr), est.predict_proba(Xte)
        else:
            est.fit(Xtr, ytr)
            p_tr, proba = est.predict(Xtr), est.predict_proba(Xte)
            if name == "Pruned Decision Tree":
                extra = f"{est.get_n_leaves()} leaves · depth {est.get_depth()}"
        models.append(dict(name=name, family=family, settings=settings + (f" · {extra}" if extra else ""),
                           train_acc=float(accuracy_score(ytr, p_tr)), proba=proba.astype(np.float32),
                           importance=_importance(kind, est, list(X.columns))))
        del est
    return dict(models=models, y_test=yte.to_numpy(), n_train=len(Xtr), n_test=len(Xte),
                n_features=X.shape[1], features=list(X.columns), cutoff=CUTOFF)


def summarise(y, proba, train_acc=None) -> dict:
    """Headline metrics for one model from its probabilities."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import label_binarize
    y = np.asarray(y)
    pred = np.asarray(CLASSES)[np.asarray(proba).argmax(1)]
    yb = label_binarize(y, classes=CLASSES)
    out = {"Train Accuracy": train_acc if train_acc is not None else np.nan,
           "Test Accuracy": accuracy_score(y, pred)}
    m = _metrics(y, pred)
    m.pop("Accuracy")
    out.update(m)
    out["ROC AUC (macro OvR)"] = roc_auc_score(yb, proba, average="macro")
    out["PR AUC (macro)"] = average_precision_score(yb, proba, average="macro")
    out["Gap (pts)"] = (train_acc - out["Test Accuracy"]) * 100 if train_acc is not None else np.nan
    return out


FRAME_COLS = ["date", "city_name", "country_name", "region", "geo_lat", "geo_lon", "city_population",
              "temp", "humidity", "pressure", "clouds_all", "wind_speed", "wind_compass", "has_rain",
              "weather_main", "pm2_5", "pm10", "o3", "no2", "so2", "co"]


@dataclass
class Artifacts:
    frame: pd.DataFrame                    # one row per city-day: observations (+ nowcast on the test days)
    board: pd.DataFrame                    # test days: production nowcast vs yesterday's-class baseline
    notebook_board: pd.DataFrame           # the 14 notebook models on the chronological split
    confusion: np.ndarray                  # production nowcast, test days
    alerts: pd.DataFrame                   # alert threshold -> recall / precision (test days)
    importance: pd.DataFrame
    daily_acc: pd.DataFrame                # date x method accuracy (test days)
    nb: dict = field(default_factory=dict) # per-model test probabilities / importance (train_notebook_models)
    meta: dict = field(default_factory=dict)


def train_all(df: pd.DataFrame, path: str = DATA_PATH) -> Artifacts:
    Xn, _, yn, dn = notebook_matrix_v2(path)
    X = Xn.iloc[df["_row"].to_numpy()].reset_index(drop=True)   # notebook features, aligned to df rows
    y = df["target_aqi_class"].reset_index(drop=True)
    yv = y.to_numpy()
    test = (df["date"] >= CUTOFF).to_numpy()

    # ---------- the 14 notebook models on the chronological split
    nb = train_notebook_models(path)
    notebook_board = (pd.DataFrame([dict(Model=m["name"], **summarise(nb["y_test"], m["proba"], m["train_acc"]))
                                    for m in nb["models"]])
                      .sort_values("Weighted F1", ascending=False).reset_index(drop=True))

    # ---------- production nowcast: PROD_MODEL trained on the days before CUTOFF, applied to the rest
    from sklearn.base import clone
    spec = next(m for m in notebook_models_v2([], []) if m[0] == PROD_MODEL)
    tr_n = (dn < CUTOFF).to_numpy()
    mdl = clone(spec[3])
    off = 1 if spec[2] == "xgb" else 0
    mdl.fit(Xn[tr_n], yn[tr_n] - off)
    proba = np.full((len(X), 5), np.nan)
    proba[test] = mdl.predict_proba(X[test])
    imp = _importance(spec[2], mdl, list(X.columns))
    del mdl

    fr = df[FRAME_COLS].copy()
    fr["observed"] = yv
    fr["in_test"] = test
    fr["has_lag"] = X["lag_missing"].to_numpy() == 0
    fr["pred"] = np.where(test, np.asarray(CLASSES)[np.nan_to_num(proba).argmax(1)], np.nan)
    fr["confidence"] = proba.max(1)
    fr["p_high"] = proba[:, 3:].sum(1)
    for i, c in enumerate(CLASSES):
        fr[f"p{c}"] = proba[:, i]
    # baseline: yesterday's AQI class, only when the previous reading is exactly one day earlier
    fr["prev_observed"] = np.where(fr["has_lag"], X["aqi_lag1"].to_numpy(), np.nan)
    fr = fr.sort_values(["city_name", "date"]).reset_index(drop=True)

    ts = fr[fr["in_test"]]
    ok = ts["prev_observed"].notna()
    board = pd.DataFrame([
        dict(Model=f"Nowcast: {PROD_MODEL} (trained before {CUTOFF:%d %b})",
             **_metrics(ts["observed"], ts["pred"].astype(int))),
        dict(Model="Baseline: yesterday's AQI class",
             **_metrics(ts.loc[ok, "observed"], ts.loc[ok, "prev_observed"].astype(int))),
    ])

    hi_true, p_hi = ts["observed"].to_numpy() >= 4, ts["p_high"].to_numpy()
    alerts = pd.DataFrame([dict(threshold=t, recall=float((p_hi >= t)[hi_true].mean()),
                                precision=float(hi_true[p_hi >= t].mean()) if (p_hi >= t).any() else np.nan,
                                flagged=float((p_hi >= t).mean()))
                           for t in np.round(np.arange(0.10, 0.71, 0.05), 2)])

    daily_acc = pd.concat([
        pd.DataFrame({"date": ts["date"], "model": "Nowcast", "hit": ts["pred"] == ts["observed"]}),
        pd.DataFrame({"date": ts.loc[ok, "date"], "model": "Previous reading",
                      "hit": ts.loc[ok, "prev_observed"] == ts.loc[ok, "observed"]}),
    ]).groupby(["date", "model"])["hit"].mean().rename("accuracy").reset_index()

    return Artifacts(
        frame=fr, board=board, notebook_board=notebook_board,
        confusion=confusion_matrix(ts["observed"], ts["pred"].astype(int), labels=CLASSES),
        alerts=alerts, importance=imp, daily_acc=daily_acc, nb=nb,
        meta=dict(n_rows=len(fr), n_cities=fr["city_name"].nunique(), n_train=int((~test).sum()),
                  n_test=int(test.sum()), cutoff=CUTOFF,
                  first_date=fr["date"].min(), last_date=fr["date"].max(),
                  trained_at=pd.Timestamp.now()),
    )


def data_digest(path: str = DATA_PATH) -> str:
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()[:12]


def load_artifacts(path: str = DATA_PATH) -> Artifacts:
    """Train once, then reuse a disk cache keyed by the data file's content."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"artifacts_{data_digest(path)}_{ARTIFACT_VERSION}.joblib")
    if os.path.exists(cache):
        try:
            return joblib.load(cache)
        except Exception:
            pass
    art = train_all(load_raw(path), path)
    joblib.dump(art, cache, compress=3)
    return art


# ----------------------------------------------------------------------------- helpers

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
