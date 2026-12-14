"""
AeroPredict Asia - 1-Day Ahead AQI Predictive Intelligence (Streamlit data product)

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""
from __future__ import annotations

import datetime as dt

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import Fullscreen, MousePosition
from streamlit_folium import st_folium

import pipeline as P

st.set_page_config(page_title="AeroPredict Asia", page_icon="🌏", layout="wide",
                   initial_sidebar_state="expanded")

SURFACE, CARD, BORDER = "#0b1220", "#111827", "#1f2a3c"
TEXT, MUTED, ACCENT = "#e2e8f0", "#94a3b8", "#38bdf8"
META = P.AQI_META

# ============================================================================ styling
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 70% -10%, #13233d 0%, {SURFACE} 55%); }}
.block-container {{ padding-top: 2.6rem; padding-bottom: 2rem; max-width: 1500px; }}
section[data-testid="stSidebar"] {{ background: #0d1525; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
.mono {{ font-family: 'JetBrains Mono', monospace; }}
.sb-title {{ font-family:'JetBrains Mono',monospace; font-size:.72rem; letter-spacing:.12em;
            color:{MUTED}; font-weight:700; margin:.2rem 0 .8rem 0; }}
.sb-label {{ font-family:'JetBrains Mono',monospace; font-size:.68rem; letter-spacing:.1em;
            color:{MUTED}; font-weight:700; margin:1.1rem 0 .35rem 0; display:flex;
            justify-content:space-between; align-items:center; }}
.sb-card {{ background:#0f1a2e; border:1px solid {BORDER}; border-radius:10px; padding:.65rem .8rem;
           font-size:.82rem; color:{TEXT}; }}
.sb-card .row {{ display:flex; justify-content:space-between; margin:.15rem 0; }}
.sb-card .k {{ color:{MUTED}; }}
.badge-active {{ background:#052e2b; color:#34d399; border:1px solid #065f46; border-radius:6px;
                padding:1px 8px; font-size:.65rem; letter-spacing:.05em; }}
div[data-testid="stSidebar"] div[role="radiogroup"] label {{ padding:.45rem .6rem; border-radius:8px;
            width:100%; }}
div[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background:#132038; }}
div[data-testid="stSidebar"] .stButton button {{ background:{ACCENT}; color:#04121f; font-weight:700;
            border:0; height:3rem; border-radius:10px; }}
div[data-testid="stSidebar"] .stButton button:hover {{ background:#7dd3fc; color:#04121f; }}

.topbar {{ display:flex; align-items:center; gap:.75rem; margin-bottom:1rem; }}
.topbar .logo {{ width:38px; height:38px; border-radius:9px; background:#16243b; display:flex;
                align-items:center; justify-content:center; font-size:1.2rem; border:1px solid {BORDER}; }}
.topbar .name {{ font-size:1.35rem; font-weight:700; color:{TEXT}; }}
.chip {{ font-family:'JetBrains Mono',monospace; font-size:.68rem; letter-spacing:.06em; border-radius:6px;
        padding:2px 8px; display:inline-block; white-space:nowrap; border:1px solid {BORDER}; background:#16243b; color:{MUTED}; }}
.chip.ok {{ background:#052e2b; color:#34d399; border-color:#065f46; }}
.chip.warn {{ background:#2d2306; color:#facc15; border-color:#713f12; }}
.chip.info {{ background:#0c2a40; color:{ACCENT}; border-color:#075985; }}

.card {{ background:linear-gradient(180deg,#121c2e 0%, {CARD} 100%); border:1px solid {BORDER};
        border-radius:14px; padding:1.05rem 1.15rem; height:100%; }}
.hero h1 {{ font-size:1.85rem; font-weight:800; margin:0 0 .6rem 0; color:{TEXT}; padding:0; }}
.hero .meta {{ color:{MUTED}; font-size:.85rem; margin-top:.55rem; }}
.hero .meta b {{ color:{TEXT}; font-weight:600; }}
.hero .meta .g {{ color:#34d399; font-weight:600; }}
.hero .meta .c {{ color:{ACCENT}; }}

.kpi {{ min-height:212px; display:flex; flex-direction:column; justify-content:space-between; }}
.kpi .lbl {{ font-family:'JetBrains Mono',monospace; font-size:.68rem; letter-spacing:.1em; color:{MUTED};
            font-weight:700; display:flex; justify-content:space-between; align-items:flex-start; gap:.5rem; }}
.kpi .big {{ font-size:2.3rem; font-weight:800; color:{TEXT}; line-height:1.05; margin:.35rem 0 .15rem 0; }}
.kpi .mid {{ font-size:1.25rem; font-weight:700; color:{TEXT}; margin:.6rem 0 .25rem 0; }}
.kpi .sub {{ color:{MUTED}; font-size:.82rem; }}
.kpi .foot {{ display:flex; justify-content:space-between; align-items:flex-end; margin-top:.6rem;
             font-family:'JetBrains Mono',monospace; font-size:.74rem; }}
.pill {{ display:inline-block; border-radius:6px; padding:2px 8px; font-weight:700; font-size:.78rem;
        font-family:'JetBrains Mono',monospace; color:#fff; white-space:nowrap; }}
.up {{ color:#fb7185; }} .down {{ color:#34d399; }} .flat {{ color:{MUTED}; }}

.sec-title {{ display:flex; align-items:center; gap:.6rem; font-size:1.15rem; font-weight:700; color:{TEXT}; }}
.sec-sub {{ font-family:'JetBrains Mono',monospace; font-size:.74rem; color:{MUTED}; margin:.2rem 0 .7rem 0; }}

.mx-row {{ display:grid; grid-template-columns: 14px 1.3fr .9fr .9fr .6fr; align-items:center; gap:.55rem;
          padding:.7rem .6rem; border-bottom:1px solid {BORDER}; border-radius:8px; }}
.mx-row.hot {{ background:linear-gradient(90deg, rgba(225,29,72,.22), rgba(225,29,72,.05)); }}
.mx-row .city {{ font-weight:600; color:{TEXT}; font-size:.9rem; }}
.mx-row .h {{ font-family:'JetBrains Mono',monospace; font-size:.6rem; color:{MUTED}; letter-spacing:.08em; }}
.mx-row .conf {{ font-family:'JetBrains Mono',monospace; font-size:.66rem; color:{MUTED}; }}
.dot {{ width:10px; height:10px; border-radius:50%; display:inline-block; }}
.risk {{ background:#e11d48; color:#fff; font-size:.58rem; font-weight:800; padding:1px 5px; border-radius:4px;
        margin-left:6px; letter-spacing:.05em; }}
.legend {{ display:flex; flex-wrap:wrap; gap:.9rem; font-family:'JetBrains Mono',monospace; font-size:.72rem;
          color:{MUTED}; margin-top:.5rem; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius:14px; }}
iframe {{ border-radius:10px; }}
</style>
""", unsafe_allow_html=True)


def html(s: str):
    """Render HTML; strip indentation so Markdown never turns it into a code block."""
    st.markdown("\n".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def pill(c: int, prefix="Scale ") -> str:
    c = int(c)
    return f'<span class="pill" style="background:{META[c]["color"]}">{prefix}{c}</span>'


def label_pill(c: int) -> str:
    c = int(c)
    return (f'<span class="pill" style="background:{META[c]["color"]}22;color:{TEXT};'
            f'border:1px solid {META[c]["color"]}">{META[c]["label"]}</span>')


def spark(values, color=ACCENT, w=120, h=34, last_dashed=False) -> str:
    v = np.asarray([x for x in values if pd.notna(x)], dtype=float)
    if len(v) < 2:
        return ""
    lo, hi = v.min(), v.max()
    rng = hi - lo if hi > lo else 1.0
    xs = np.linspace(2, w - 4, len(v))
    ys = h - 4 - (v - lo) / rng * (h - 8)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    dash = ""
    if last_dashed:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs[:-1], ys[:-1]))
        dash = (f'<line x1="{xs[-2]:.1f}" y1="{ys[-2]:.1f}" x2="{xs[-1]:.1f}" y2="{ys[-1]:.1f}" '
                f'stroke="{color}" stroke-width="2" stroke-dasharray="3 3"/>')
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" '
            f'stroke-linecap="round" points="{pts}"/>{dash}'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3" fill="{color}" '
            f'stroke="{CARD}" stroke-width="2"/></svg>')


def delta_html(d: float, unit="", good_down=True, fmt="{:+.0f}") -> str:
    if abs(float(fmt.format(d))) < 1e-9:
        return f'<span class="flat">— 0{unit}</span>'
    up = d > 0
    cls = ("up" if up else "down") if good_down else ("down" if up else "up")
    arrow = "↑" if up else "↓"
    return f'<span class="{cls}">{arrow} {fmt.format(d)}{unit}</span>'


def plotly_base(fig: go.Figure, h=320) -> go.Figure:
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color=TEXT, size=12),
        hoverlabel=dict(bgcolor="#0f172a", bordercolor=BORDER, font=dict(color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#1b2638", zerolinecolor="#1b2638", linecolor=BORDER)
    fig.update_yaxes(gridcolor="#1b2638", zerolinecolor="#1b2638", linecolor=BORDER)
    return fig


PLOTLY_CFG = {"displayModeBar": False}


# ============================================================================ data / models
@st.cache_resource(show_spinner="Training forecasting models on first launch (≈1 min, cached afterwards)…")
def get_artifacts():
    return P.load_artifacts()


art = get_artifacts()
FR = art.frame
DATES = sorted(FR["date"].dropna().unique())
CITY_INFO = (FR.groupby("city_name")
             .agg(country=("country_name", "first"), region=("region", "first"),
                  pop=("city_population", "first"), lat=("geo_lat", "first"),
                  lon=("geo_lon", "first"))
             .sort_values("pop", ascending=False))
MODEL_NAMES = list(art.models.keys())
PROD_MODEL = MODEL_NAMES[0]

# ============================================================================ sidebar
with st.sidebar:
    html('<div class="sb-title">☷&nbsp; PARAMETERS &amp; CONFIG</div>')
    page = st.radio("Navigation", ["Overview & Forecast", "Model Diagnostics", "Spatial Telemetry"],
                    label_visibility="collapsed")

    html('<div class="sb-label">TARGET REGION</div>')
    region_opts = list(P.REGIONS.keys()) + ["All Asia"]
    region = st.selectbox("Target region", region_opts, label_visibility="collapsed")
    pool = CITY_INFO if region == "All Asia" else CITY_INFO[CITY_INFO["region"] == region]
    default_st = [c for c in P.DEFAULT_STATIONS.get(region, []) if c in pool.index] or \
        list(pool.index[:6])

    html('<div class="sb-label">OBSERVATION STATIONS</div>')
    stations = st.multiselect("Stations", list(pool.index), default=default_st,
                              key=f"stations::{region}", label_visibility="collapsed",
                              max_selections=12)

    html('<div class="sb-label">PRODUCTION MODEL <span class="badge-active">● Active</span></div>')
    model_name = st.selectbox("Model", MODEL_NAMES, index=0, label_visibility="collapsed")
    lb_row = art.leaderboard.set_index("Model").loc[model_name]
    html(f'''<div class="sb-card">
    <div class="row"><span>✓ Locked &amp; Deployed</span><span class="mono" style="color:{ACCENT}">{P.ARTIFACT_VERSION}</span></div>
    <div class="row"><span class="k">Backtest accuracy</span><span class="mono">{lb_row["Accuracy"]:.1%}</span></div>
    <div class="row"><span class="k">Weighted F1</span><span class="mono">{lb_row["Weighted F1"]:.3f}</span></div>
    </div>''')

    html('<div class="sb-label">TRAINING WINDOW &amp; TARGET</div>')
    as_of = st.select_slider("Forecast issued on (data as-of)", options=DATES, value=DATES[-1],
                             format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y"))
    lookback = st.slider("Lookback (days)", 7, 30, 14)
    html(f'''<div class="sb-card">
    <div class="row"><span class="k">Lookback</span><span>Past {lookback} Days</span></div>
    <div class="row"><span class="k">Target Horizon</span><span style="color:#34d399">Tomorrow (T+24h)</span></div>
    </div>''')
    st.write("")
    run = st.button("▷  Run Inference / Predict", use_container_width=True)

params = dict(region=region, stations=tuple(stations), model=model_name,
              as_of=pd.Timestamp(as_of), lookback=lookback)
if "committed" not in st.session_state or run:
    st.session_state.committed = params
    st.session_state.ran_at = dt.datetime.now()
    if run:
        st.toast(f"Inference complete for {len(stations)} station(s) · {model_name}", icon="✅")
C = st.session_state.committed
stale = C != params

# ============================================================================ inference
res = P.run_inference(art, C["model"], list(C["stations"]), C["as_of"])
target_day = C["as_of"] + pd.Timedelta(days=1)
win_start = C["as_of"] - pd.Timedelta(days=C["lookback"] - 1)
hist = FR[(FR["city_name"].isin(C["stations"])) & (FR["date"].between(win_start, C["as_of"]))]

mins_ago = int((dt.datetime.now() - st.session_state.ran_at).total_seconds() // 60)
oos = C["as_of"] >= art.meta["cutoff"]

# ============================================================================ header
html(f'''<div class="topbar"><div class="logo">🌏</div><div class="name">AeroPredict Asia</div>
<span class="chip">ST.INFERENCE</span>
{'<span class="chip warn">⚠ PARAMETERS CHANGED — PRESS RUN INFERENCE</span>' if stale else ''}
</div>''')

sync_chip = ('<span class="chip ok">● BACKTEST · OUT-OF-SAMPLE</span>' if oos else
             '<span class="chip warn">● IN-SAMPLE · TRAINING PERIOD</span>')
html(f'''<div class="card hero">
<h1>🛰️ AeroPredict Asia: 1-Day Ahead AQI Predictive Intelligence</h1>
{sync_chip}&nbsp; <span class="chip">ISSUED {C["as_of"]:%d %b %Y} → VALID {target_day:%d %b %Y}</span>
<div class="meta">Production ML Model: <b>{C["model"]}</b> &nbsp;•&nbsp; Target Window:
<span class="g">24h Ahead (T+1)</span> &nbsp;•&nbsp; Coverage: <b>{art.meta["n_cities"]} cities · {art.meta["n_rows"]:,} obs</b>
&nbsp;•&nbsp; <span class="c">Inference executed {"just now" if mins_ago == 0 else f"{mins_ago} min ago"}</span></div>
</div>''')
st.write("")

if res.empty:
    st.warning("No observations for the selected stations on this date. Pick other stations or another date.")
    st.stop()

# ---------------------------------------------------------------- helpers on results
w = res["city_population"].astype(float)
daily_mean = hist.groupby("date")["target_aqi_class"].mean()
daily_wmean = hist.groupby("date").apply(
    lambda g: np.average(g["target_aqi_class"], weights=g["city_population"]), include_groups=False)


def legend_html():
    return '<div class="legend">' + "".join(
        f'<span><span class="dot" style="background:{META[c]["color"]}"></span>&nbsp;'
        f'Scale {c} ({META[c]["label"]})</span>' for c in P.CLASSES) + "</div>"


# ============================================================================ map builder
def build_map(points: pd.DataFrame, basemap: str, cls_col: str, overlay=True, labels=True,
              height=520):
    m = folium.Map(location=[points["geo_lat"].mean(), points["geo_lon"].mean()], zoom_start=5,
                   tiles=None, control_scale=True, prefer_canvas=True)
    if basemap == "Satellite Hybrid":
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri World Imagery", name="Satellite").add_to(m)
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri", name="Labels", overlay=True, opacity=.8).add_to(m)
    elif basemap == "Dark Canvas":
        esri = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
        folium.TileLayer(esri + "World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri, HERE, Garmin, © OpenStreetMap contributors", name="Dark Canvas",
                         max_zoom=16).add_to(m)
        folium.TileLayer(esri + "World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri", name="Dark labels", overlay=True, max_zoom=16).add_to(m)
    else:
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri World Topo", name="Terrain").add_to(m)

    for _, r in points.iterrows():
        c = int(r[cls_col])
        col = META[c]["color"]
        tip = (f"<b>{r['city_name']}</b>, {r['country_name']}<br>"
               f"Today: Scale {int(r['aqi_today'])} ({META[int(r['aqi_today'])]['label']})<br>"
               + (f"T+1: <b>Scale {int(r['pred'])} ({META[int(r['pred'])]['label']})</b> · "
                  f"conf {r['confidence']:.0%}<br>Est. PM2.5 {r['pm25_pred']:.1f} µg/m³<br>"
                  if "pred" in r else "")
               + f"PM2.5 today {r['pm2_5']:.1f} µg/m³ · Wind {r['wind_speed'] * 3.6:.1f} km/h · RH {r['humidity']:.0f}%")
        if overlay and "pm25_pred" in r:
            folium.Circle([r["geo_lat"], r["geo_lon"]], radius=25000 + float(r["pm25_pred"]) * 2500,
                          color=col, weight=1, fill=True, fill_color=col, fill_opacity=.18,
                          opacity=.5).add_to(m)
        folium.CircleMarker([r["geo_lat"], r["geo_lon"]], radius=7 if labels else 6, color="#ffffff",
                            weight=2, fill=True, fill_color=col, fill_opacity=1,
                            tooltip=folium.Tooltip(tip)).add_to(m)
        if labels:
            folium.Marker([r["geo_lat"], r["geo_lon"]], icon=folium.DivIcon(
                icon_size=(190, 26), icon_anchor=(-10, 30),
                html=(f'<div style="display:inline-flex;align-items:center;gap:6px;background:rgba(15,23,42,.88);'
                      f'border:1px solid #334155;border-radius:14px;padding:3px 9px;font:600 12px Inter,sans-serif;'
                      f'color:#e2e8f0;white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,.4)">'
                      f'<span style="width:8px;height:8px;border-radius:50%;background:{col}"></span>'
                      f'{r["city_name"]}<span style="background:{col};color:#fff;border-radius:4px;'
                      f'padding:0 6px;font:700 11px JetBrains Mono,monospace">Scale {c}</span></div>'))).add_to(m)
    sw = [points["geo_lat"].min() - 2, points["geo_lon"].min() - 2]
    ne = [points["geo_lat"].max() + 2, points["geo_lon"].max() + 2]
    m.fit_bounds([sw, ne])
    Fullscreen(position="topright").add_to(m)
    MousePosition(position="topleft", separator=" · ", num_digits=2, prefix="", empty_string="").add_to(m)
    return st_folium(m, height=height, use_container_width=True, returned_objects=[],
                     key=f"map::{basemap}::{cls_col}::{len(points)}")


# ============================================================================ PAGE: OVERVIEW
if page == "Overview & Forecast":
    # ------------------------------------------------ KPI row
    reg_pred = int(np.clip(np.rint(np.average(res["expected"], weights=w)), 1, 5))
    reg_today = int(np.clip(np.rint(np.average(res["aqi_today"], weights=w)), 1, 5))
    reg_conf = np.average(res["confidence"], weights=w)
    top = res.iloc[0]
    mean_exp = res["expected"].mean()
    mean_today = res["aqi_today"].mean()
    mean_cls = int(np.clip(np.rint(mean_exp), 1, 5))
    stag = [(P.stagnation(r), r) for _, r in res.iterrows()]
    (stag_title, stag_tag, stag_idx), stag_row = max(stag, key=lambda t: t[0][2])
    top_hist = hist[hist["city_name"] == top["city_name"]].sort_values("date")
    pm_chg = (top["pm25_pred"] / max(top["pm2_5"], .1) - 1) * 100

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        html(f'''<div class="card kpi"><div>
        <div class="lbl"><span>TOMORROW'S PREDICTED<br>SCALE</span>
        <span class="chip info">Conf. {reg_conf:.1%}</span></div>
        <div style="display:flex;align-items:center;justify-content:space-between">
        <div class="big">Scale {reg_pred}</div>{label_pill(reg_pred)}</div>
        <div class="sub">{META[reg_pred]["advice"]} · population-weighted</div></div>
        <div class="foot"><div>{delta_html(reg_pred - reg_today)} vs today</div>
        {spark(list(daily_wmean.values) + [np.average(res["expected"], weights=w)], META[reg_pred]["color"], last_dashed=True)}</div>
        </div>''')
    with k2:
        tp = int(top["pred"])
        html(f'''<div class="card kpi"><div>
        <div class="lbl"><span>HIGHEST RISK NODE (T+1)</span><span>{"⚠️" if tp >= 4 else "◎"}</span></div>
        <div class="mid">{top["city_name"]} &nbsp;{pill(tp)}</div>
        <div class="sub mono">Est. PM2.5: <span style="color:{TEXT}">{top["pm25_pred"]:.1f} µg/m³</span>
        &nbsp;·&nbsp; conf {top["confidence"]:.0%}</div>
        <div class="sub">{top["country_name"]} · {META[tp]["label"]} air expected</div></div>
        <div class="foot"><div>{delta_html(pm_chg, "%", fmt="{:+.0f}")} PM2.5</div>
        {spark(list(top_hist["pm2_5"]) + [top["pm25_pred"]], META[tp]["color"], last_dashed=True)}</div>
        </div>''')
    with k3:
        html(f'''<div class="card kpi"><div>
        <div class="lbl"><span>REGIONAL AVERAGE 24H</span><span>✺</span></div>
        <div style="display:flex;align-items:center;justify-content:space-between">
        <div class="big">Scale {mean_exp:.1f}</div>{label_pill(mean_cls)}</div>
        <div class="sub">Mean expected class over {len(res)} station{"s" if len(res) != 1 else ""}</div></div>
        <div class="foot"><div>{delta_html(mean_exp - mean_today, fmt="{:+.1f}")} regional</div>
        {spark(list(daily_mean.values) + [mean_exp], ACCENT, last_dashed=True)}</div>
        </div>''')
    with k4:
        html(f'''<div class="card kpi"><div>
        <div class="lbl"><span>DISPERSION STAGNATION<br>FACTOR</span><span>≋</span></div>
        <div class="mid" style="font-size:1.05rem">{stag_title}</div>
        <div class="sub mono" style="color:{ACCENT}">{stag_row["city_name"]} · Index {stag_idx:.2f} · RH {stag_row["humidity"]:.0f}%</div>
        </div>
        <div class="foot"><span>Wind: {stag_row["wind_speed"] * 3.6:.1f} km/h {stag_row["wind_compass"]}</span>
        <span class="chip">{stag_tag}</span></div>
        </div>''')
    st.write("")

    # ------------------------------------------------ map + matrix
    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        with st.container(border=True):
            html(f'''<div class="sec-title">🛰 Pan-Asia Geospatial AQI Telemetry <span class="chip info">streamlit-folium</span></div>
            <div class="sec-sub">Basemap · T+24h predictive dispersion overlay (halo radius ∝ forecast PM2.5)</div>''')
            basemap = st.segmented_control("Basemap", ["Satellite Hybrid", "Dark Canvas", "Terrain"],
                                           default="Satellite Hybrid", label_visibility="collapsed") \
                or "Satellite Hybrid"
            build_map(res, basemap, "pred")
            html(legend_html())

    with right:
        with st.container(border=True, height=668):
            html(f'''<div class="sec-title">📊 T+24h Predictive Matrix <span class="chip info">Sorted by Risk</span></div>
            <div class="sec-sub">Today → forecast for {target_day:%d %b} · ✓/✗ = check against observed (backtest)</div>''')
            rows = []
            for _, r in res.iterrows():
                p_, t_ = int(r["pred"]), int(r["aqi_today"])
                d_ = p_ - t_
                arrow = (f'<span class="up">↑ +{d_}</span>' if d_ > 0 else
                         f'<span class="down">↓ {d_}</span>' if d_ < 0 else '<span class="flat">— 0</span>')
                if pd.notna(r["actual_next"]):
                    a_ = int(r["actual_next"])
                    chk = (f'<span style="color:#34d399">✓ obs {a_}</span>' if a_ == p_ else
                           f'<span style="color:#fb7185">✗ obs {a_}</span>')
                else:
                    chk = '<span class="flat">obs pending</span>'
                rows.append(f'''<div class="mx-row {"hot" if p_ >= 4 else ""}">
                <span class="dot" style="background:{META[p_]["color"]}"></span>
                <div><div class="city">{r["city_name"]}{'<span class="risk">HIGH RISK</span>' if p_ >= 4 else ''}</div>
                <div class="conf">conf {r["confidence"]:.0%} · {chk}</div></div>
                <div><div class="h">CURRENT</div>{pill(t_)}</div>
                <div><div class="h">PREDICTED</div>{pill(p_)}</div>
                <div class="mono" style="text-align:right">{arrow}</div></div>''')
            html("".join(rows))

    st.write("")
    # ------------------------------------------------ probability + history
    a, b = st.columns([1, 1.25], gap="medium")
    with a:
        with st.container(border=True):
            html('''<div class="sec-title">🎯 Forecast Probability Distribution</div>
            <div class="sec-sub">P(class) for tomorrow per station — wider dominant band = higher confidence</div>''')
            r2 = res.iloc[::-1]
            fig = go.Figure()
            for c in P.CLASSES:
                fig.add_bar(y=r2["city_name"], x=r2[f"p{c}"], orientation="h",
                            name=f"{c} · {META[c]['label']}", marker_color=META[c]["color"],
                            marker_line=dict(color=CARD, width=2),
                            hovertemplate="%{y}<br>Scale " + str(c) + f" ({META[c]['label']}): " +
                                          "%{x:.1%}<extra></extra>")
            fig.update_layout(barmode="stack", bargap=.35, legend_traceorder="normal")
            fig.update_xaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(plotly_base(fig, 300 + 18 * len(res)), use_container_width=True,
                            config=PLOTLY_CFG)
    with b:
        with st.container(border=True):
            html(f'''<div class="sec-title">🗓 Lookback Window & T+1 Forecast</div>
            <div class="sec-sub">Observed AQI class, past {C["lookback"]} days → forecast column (★)</div>''')
            piv = hist.pivot_table(index="city_name", columns="date", values="target_aqi_class")
            piv = piv.reindex(res["city_name"])
            piv[target_day] = res.set_index("city_name")["pred"]
            xlab = [f"{d:%d %b}" for d in piv.columns[:-1]] + [f"★ {target_day:%d %b}"]
            cs = []
            for i, c in enumerate(P.CLASSES):
                cs += [[i / 5, META[c]["color"]], [(i + 1) / 5, META[c]["color"]]]
            fig = go.Figure(go.Heatmap(
                z=piv.values, x=xlab, y=piv.index, zmin=.5, zmax=5.5, colorscale=cs, showscale=False,
                xgap=2, ygap=2, text=piv.values, texttemplate="%{text:.0f}",
                textfont=dict(color="#ffffff", size=11),
                hovertemplate="%{y} · %{x}<br>Scale %{z:.0f}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(plotly_base(fig, 300 + 18 * len(res)), use_container_width=True,
                            config=PLOTLY_CFG)

    with st.expander("Data table — forecast for selected stations"):
        out = res[["city_name", "country_name", "aqi_today", "pred", "confidence", "expected",
                   "pm2_5", "pm25_pred", "actual_next", "wind_speed", "humidity"]].rename(columns={
            "city_name": "City", "country_name": "Country", "aqi_today": "Today (class)",
            "pred": "T+1 predicted", "confidence": "Confidence", "expected": "Expected class",
            "pm2_5": "PM2.5 today", "pm25_pred": "PM2.5 T+1 (est.)", "actual_next": "T+1 observed",
            "wind_speed": "Wind (m/s)", "humidity": "RH (%)"})
        st.dataframe(out.style.format({"Confidence": "{:.1%}", "Expected class": "{:.2f}",
                                       "PM2.5 today": "{:.1f}", "PM2.5 T+1 (est.)": "{:.1f}",
                                       "T+1 observed": "{:.0f}", "Wind (m/s)": "{:.1f}"}),
                     use_container_width=True, hide_index=True)
        st.download_button("Download forecast CSV", out.to_csv(index=False).encode(),
                           file_name=f"aeropredict_T+1_{target_day:%Y%m%d}.csv", mime="text/csv")

# ============================================================================ PAGE: DIAGNOSTICS
elif page == "Model Diagnostics":
    lb = art.leaderboard.set_index("Model")
    prod, pers = lb.loc[C["model"]], lb.loc["Persistence baseline (tomorrow = today)"]
    meta = art.meta
    html(f'''<div class="sec-sub">Chronological backtest · train {meta["first_date"]:%d %b} – {meta["cutoff"] - pd.Timedelta(days=1):%d %b %Y}
    ({meta["n_train"]:,} city-days) · test {meta["cutoff"]:%d %b} – {meta["last_date"]:%d %b %Y} ({meta["n_test"]:,} city-days) ·
    persistence-prior weight α = {meta["alpha"]:.1f} chosen on a {P.VAL_DAYS}-day validation window inside training</div>''')

    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val, sub in [
        (c1, "BACKTEST ACCURACY", f"{prod['Accuracy']:.1%}", f"{(prod['Accuracy'] - pers['Accuracy']) * 100:+.1f} pts vs persistence"),
        (c2, "WEIGHTED F1", f"{prod['Weighted F1']:.3f}", f"persistence {pers['Weighted F1']:.3f}"),
        (c3, "WITHIN ±1 CLASS", f"{prod['Within ±1 class']:.1%}", "ordinal near-miss tolerance"),
        (c4, "PM2.5 T+1 MAE", f"{art.pm25_mae:.1f} µg/m³", "XGBoost regressor (log-target)"),
    ]:
        with col:
            html(f'''<div class="card kpi" style="min-height:130px"><div class="lbl">{lbl}</div>
            <div class="big" style="font-size:2rem">{val}</div><div class="sub">{sub}</div></div>''')
    st.write("")

    with st.container(border=True):
        html('<div class="sec-title">🏁 T+1 Model Leaderboard (out-of-sample)</div>'
             '<div class="sec-sub">Train accuracy shown to expose overfitting · persistence is the bar to beat</div>')
        st.dataframe(art.leaderboard.style.format({c: "{:.3f}" for c in art.leaderboard.columns if c != "Model"})
                     .highlight_max(subset=["Accuracy", "Weighted F1", "Macro F1"], color="#0c4a6e"),
                     use_container_width=True, hide_index=True)

    a, b = st.columns(2, gap="medium")
    with a:
        with st.container(border=True):
            diag_model = st.selectbox("Confusion matrix for", MODEL_NAMES,
                                      index=MODEL_NAMES.index(C["model"]))
            cm = art.confusion[diag_model]
            cmn = cm / cm.sum(1, keepdims=True)
            labels = [f"{c} {META[c]['label']}" for c in P.CLASSES]
            fig = go.Figure(go.Heatmap(
                z=cmn, x=labels, y=labels, colorscale=[[0, "#0f1a2e"], [1, "#0284c7"]], zmin=0, zmax=1,
                xgap=2, ygap=2, customdata=cm, text=[[f"{v:.0%}<br>{n}" for v, n in zip(rr, nn)]
                                                    for rr, nn in zip(cmn, cm)],
                texttemplate="%{text}", textfont=dict(color=TEXT, size=11),
                hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:.1%} (n=%{customdata})<extra></extra>",
                colorbar=dict(tickformat=".0%", thickness=10)))
            fig.update_yaxes(autorange="reversed", title="Actual (T+1)")
            fig.update_xaxes(title="Predicted")
            st.plotly_chart(plotly_base(fig, 400), use_container_width=True, config=PLOTLY_CFG)
    with b:
        with st.container(border=True):
            html('<div class="sec-title">🔍 Feature Importance (XGBoost total gain)</div>'
                 '<div class="sec-sub">Top 15 drivers of tomorrow\'s AQI class</div>')
            imp = art.importance.head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp["gain"], y=imp["label"], orientation="h", marker_color=ACCENT,
                                   marker_line=dict(color=CARD, width=2),
                                   hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
            fig.update_xaxes(tickformat=".0%")
            st.plotly_chart(plotly_base(fig, 400), use_container_width=True, config=PLOTLY_CFG)

    with st.container(border=True):
        html('<div class="sec-title">📈 Daily Backtest Accuracy (7-day rolling)</div>'
             '<div class="sec-sub">Share of cities whose T+1 class was predicted exactly, by valid date</div>')
        da = art.daily_acc
        fig = go.Figure()
        for name, color in [(C["model"], ACCENT), ("Persistence baseline (tomorrow = today)", "#94a3b8")]:
            s = da[da["model"] == name].set_index("date")["accuracy"].rolling(7, 1).mean()
            short = "Persistence" if name.startswith("Persistence") else name.split(" (")[0]
            fig.add_scatter(x=s.index, y=s.values, mode="lines", name=short,
                            line=dict(color=color, width=2, dash="dot" if short == "Persistence" else None),
                            hovertemplate=short + " · %{x|%d %b}: %{y:.1%}<extra></extra>")
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(plotly_base(fig, 300), use_container_width=True, config=PLOTLY_CFG)

    with st.expander("Notebook replication — same-time AQI nowcast (Data_Modelling.ipynb recipe)"):
        st.caption("Pollutants dropped · cyclical hour/month · label-encoded categoricals · stratified 80/20 "
                   "random split (random_state=42). This classifies the *current* AQI class from weather; the "
                   "dashboard's production task above is the harder *next-day* forecast with a chronological split.")
        nb = art.nowcast_board
        st.dataframe(nb.style.format({c: "{:.4f}" for c in nb.columns if c != "Model"}),
                     use_container_width=True, hide_index=True)
    with st.expander("Persistence-prior weight selection (validation window)"):
        st.dataframe(pd.DataFrame({"alpha": list(art.meta["alpha_scores"].keys()),
                                   "Validation weighted F1": list(art.meta["alpha_scores"].values())})
                     .style.format({"Validation weighted F1": "{:.4f}"}), hide_index=True)

# ============================================================================ PAGE: SPATIAL
else:
    region_cities = list(pool.index)
    allres = P.run_inference(art, C["model"], region_cities, C["as_of"])
    view = st.segmented_control("Layer", ["T+1 forecast", "Observed today"], default="T+1 forecast") \
        or "T+1 forecast"
    with st.container(border=True):
        html(f'''<div class="sec-title">🗺 Spatial Telemetry · {region}</div>
        <div class="sec-sub">{len(allres)} stations · {"forecast valid " + f"{target_day:%d %b %Y}" if view == "T+1 forecast" else f"observed {C['as_of']:%d %b %Y}"} · hover a station for details</div>''')
        build_map(allres, "Dark Canvas", "pred" if view == "T+1 forecast" else "aqi_today",
                  overlay=False, labels=len(allres) <= 15, height=560)
        html(legend_html())

    a, b = st.columns([1.2, 1], gap="medium")
    with a:
        with st.container(border=True):
            html(f'''<div class="sec-title">📊 Regional AQI Class Mix</div>
            <div class="sec-sub">Share of {region} stations in each class, past {C["lookback"]} days</div>''')
            rh = FR[(FR["city_name"].isin(region_cities)) & (FR["date"].between(win_start, C["as_of"]))]
            mix = (rh.groupby(["date", "target_aqi_class"]).size().unstack(fill_value=0)
                   .reindex(columns=P.CLASSES, fill_value=0))
            mix = mix.div(mix.sum(1), axis=0)
            fig = go.Figure()
            for c in P.CLASSES:
                fig.add_bar(x=mix.index, y=mix[c], name=f"{c} · {META[c]['label']}",
                            marker_color=META[c]["color"], marker_line=dict(color=CARD, width=1.5),
                            hovertemplate="%{x|%d %b}<br>" + f"Scale {c}: " + "%{y:.0%}<extra></extra>")
            fig.update_layout(barmode="stack", bargap=.15)
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(plotly_base(fig, 340), use_container_width=True, config=PLOTLY_CFG)
    with b:
        with st.container(border=True):
            html('<div class="sec-title">🌬 Station Telemetry (today)</div>'
                 '<div class="sec-sub">Pollutants (µg/m³) and meteorology for selected stations</div>')
            tel = res.copy()
            tel["Stagnation"] = [P.stagnation(r)[2] for _, r in tel.iterrows()]
            tel = tel[["city_name", "aqi_today", "pm2_5", "pm10", "o3", "no2", "so2", "co",
                       "wind_speed", "humidity", "Stagnation"]].rename(columns={
                "city_name": "City", "aqi_today": "AQI", "pm2_5": "PM2.5", "pm10": "PM10", "o3": "O₃",
                "no2": "NO₂", "so2": "SO₂", "co": "CO", "wind_speed": "Wind m/s", "humidity": "RH %"})
            st.dataframe(tel.style.format(precision=1).background_gradient(
                subset=["Stagnation"], cmap="Blues", vmin=0, vmax=1),
                use_container_width=True, hide_index=True)

html(f'''<div class="sec-sub" style="margin-top:1.5rem;text-align:center">
AeroPredict Asia {P.ARTIFACT_VERSION} · WQD7003 Data Analytics · source: asia_air_pollution_cleaned.xlsx
({art.meta["first_date"]:%d %b} – {art.meta["last_date"]:%d %b %Y}) · AQI scale 1–5 (OpenWeather) · forecasts are
model estimates, not official advisories</div>''')
