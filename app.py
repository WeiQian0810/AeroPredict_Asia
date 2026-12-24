"""
AeroPredict Asia - same-day AQI nowcast for 150 Asian cities (Streamlit data product)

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

import importlib

import pipeline as P

# Streamlit reruns app.py after a redeploy but keeps imported modules in memory, so a stale
# pipeline (with an older ARTIFACT_VERSION and older artifacts) could pair with a newer app.py.
# Reloading keeps the two in step; it is cheap because the heavy libraries stay imported.
P = importlib.reload(P)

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

.dlbl {{ font-family:'JetBrains Mono',monospace; font-size:.68rem; letter-spacing:.1em; color:{MUTED}; font-weight:700; }}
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


def legend_html():
    return '<div class="legend">' + "".join(
        f'<span><span class="dot" style="background:{META[c]["color"]}"></span>&nbsp;'
        f'Scale {c} ({META[c]["label"]})</span>' for c in P.CLASSES) + "</div>"


def add_basemap(m: folium.Map, basemap: str):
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


# ============================================================================ data / models
@st.cache_resource(show_spinner="Training the models on first launch (several minutes, cached afterwards)…")
def get_artifacts(version: str):
    # keyed on the artifact version so a running server reloads when the models change
    return P.load_artifacts()


art = get_artifacts(P.ARTIFACT_VERSION)
FR = art.frame
DATES = sorted(FR["date"].dropna().unique())                       # every reported day
TEST_DATES = sorted(FR.loc[FR["in_test"], "date"].dropna().unique())  # days with a nowcast (unseen by the model)
CUTOFF = pd.Timestamp(art.meta["cutoff"])
CITY_INFO = (FR.groupby("city_name")
             .agg(country=("country_name", "first"), region=("region", "first"),
                  pop=("city_population", "first"), lat=("geo_lat", "first"),
                  lon=("geo_lon", "first"))
             .sort_values("pop", ascending=False))
NOWCAST_PAGE = "Nowcast · Current AQI"


def footer():
    html(f'''<div class="sec-sub" style="margin-top:1.5rem;text-align:center">
    AeroPredict Asia {P.ARTIFACT_VERSION} · WQD7003 Data Analytics · source: asia_air_pollution_cleaned.xlsx
    ({art.meta["first_date"]:%d %b} – {art.meta["last_date"]:%d %b %Y}) · AQI scale 1–5 (OpenWeather) · nowcasts are
    model estimates, not official advisories</div>''')


def topbar(tag):
    html(f'''<div class="topbar"><div class="logo">🌏</div><div class="name">AeroPredict Asia</div>
    <span class="chip">{tag}</span></div>''')


# ============================================================================ nowcast page
BASEMAPS = ["Satellite Hybrid", "Dark Canvas", "Terrain"]


def basemap_picker(key: str) -> str:
    return st.segmented_control("Basemap", BASEMAPS, default=BASEMAPS[0], key=key,
                                label_visibility="collapsed") or BASEMAPS[0]


def nc_city_map(rows: pd.DataFrame, alert: float, labels: bool, cls_col="pred", height=540,
                basemap="Satellite Hybrid"):
    m = folium.Map(location=[rows["geo_lat"].mean(), rows["geo_lon"].mean()], zoom_start=5,
                   tiles=None, control_scale=True, prefer_canvas=True)
    add_basemap(m, basemap)
    for _, r in rows.iterrows():
        o = int(r["observed"])
        has_nc = pd.notna(r["pred"])
        col = META[int(r[cls_col])]["color"]
        hot = has_nc and r["p_high"] >= alert
        nc_txt = (f"Nowcast: <b>Scale {int(r['pred'])} ({META[int(r['pred'])]['label']})</b> · conf {r['confidence']:.0%}<br>"
                  f"P(≥ Poor) {r['p_high']:.0%}{' · ⚠ ALERT' if hot else ''}<br>" if has_nc else
                  "Nowcast: — (training period)<br>")
        tip = (f"<b>{r['city_name']}</b>, {r['country_name']}<br>" + nc_txt +
               f"Reported: Scale {o} ({META[o]['label']})<br>"
               f"{r['temp']:.1f} °C · RH {r['humidity']:.0f}% · wind {r['wind_speed'] * 3.6:.1f} km/h · {r['weather_main']}")
        if hot:
            folium.CircleMarker([r["geo_lat"], r["geo_lon"]], radius=13, color="#fb7185", weight=2,
                                fill=False, dash_array="3 3").add_to(m)
        folium.CircleMarker([r["geo_lat"], r["geo_lon"]], radius=7, color="#ffffff", weight=2, fill=True,
                            fill_color=col, fill_opacity=1, tooltip=folium.Tooltip(tip)).add_to(m)
        if labels:
            folium.Marker([r["geo_lat"], r["geo_lon"]], icon=folium.DivIcon(
                icon_size=(190, 26), icon_anchor=(-10, 30),
                html=(f'<div style="display:inline-flex;align-items:center;gap:6px;background:rgba(15,23,42,.88);'
                      f'border:1px solid #334155;border-radius:14px;padding:3px 9px;font:600 12px Inter,sans-serif;'
                      f'color:#e2e8f0;white-space:nowrap">{r["city_name"]}<span style="background:{col};color:#fff;'
                      f'border-radius:4px;padding:0 6px;font:700 11px JetBrains Mono,monospace">Scale {int(r[cls_col])}</span></div>'))).add_to(m)
    m.fit_bounds([[rows["geo_lat"].min() - 2, rows["geo_lon"].min() - 2],
                  [rows["geo_lat"].max() + 2, rows["geo_lon"].max() + 2]])
    Fullscreen(position="topright").add_to(m)
    return st_folium(m, height=height, use_container_width=True, returned_objects=[],
                     key=f"ncmap::{basemap}::{cls_col}::{len(rows)}::{labels}")


def render_nowcast(region, cities, date, alert):
    date = pd.Timestamp(date)
    day = FR[FR["date"] == date]
    sel = day[day["city_name"].isin(cities)].sort_values(["pred", "p_high"], ascending=False)
    reg = day[day["city_name"].isin(CITY_INFO.index if region == "All Asia" else
                                    CITY_INFO.index[CITY_INFO["region"] == region])]
    board = art.board.set_index("Model")
    ncm, base = board.iloc[0], board.iloc[1]
    rec = art.alerts.set_index("threshold")
    at = rec.iloc[(rec.index - alert).to_series().abs().argsort().iloc[0]]

    topbar("ST.NOWCAST")
    html(f'''<div class="card hero">
    <h1>📡 Same-Day AQI Nowcast for Dataset Cities</h1>
    <span class="chip ok">● UNSEEN DAYS · TRAINED BEFORE {CUTOFF:%d %b}</span>&nbsp; <span class="chip">AS OF {date:%d %b %Y}</span>
    <div class="meta">Estimates each city's <b>current</b> AQI class from its <b>weather, location, time and
    yesterday's readings</b> (today's pollutant readings excluded) with the <b>AQI_Nowcasting_Final.ipynb {P.PROD_MODEL}</b>,
    trained only on days before {CUTOFF:%d %b %Y}
    · Region: <b>{region}</b>
    &nbsp;•&nbsp; <span class="g">{len(reg)} cities reporting on this date</span></div></div>''')
    st.write("")
    if sel.empty:
        st.warning("None of the selected cities has data on this date. Pick other cities or another date.")
        return

    reg_alert = int((reg["p_high"] >= alert).sum())
    hits = int((sel["pred"] == sel["observed"]).sum())
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        w = sel["city_population"].astype(float)
        pw = int(np.clip(np.rint(np.average(sel["pred"], weights=w)), 1, 5))
        html(f'''<div class="card kpi"><div><div class="lbl"><span>CURRENT ESTIMATED SCALE</span>
        <span class="chip info">{len(sel)} cities</span></div>
        <div style="display:flex;align-items:center;justify-content:space-between">
        <div class="big">Scale {pw}</div>{label_pill(pw)}</div>
        <div class="sub">{META[pw]["advice"]} · population-weighted</div></div><div class="foot"></div></div>''')
    with k2:
        html(f'''<div class="card kpi"><div><div class="lbl"><span>CITIES UNDER HEALTH ALERT</span>
        <span>{"⚠️" if reg_alert else "◎"}</span></div>
        <div class="big">{reg_alert} <span style="font-size:1.1rem;color:{MUTED}">/ {len(reg)}</span></div>
        <div class="sub">in {region} with P(≥ Poor) ≥ {alert:.0%}</div></div>
        <div class="foot"><span>catches {at["recall"]:.0%} of Poor+ days · {at["precision"]:.0%} precise</span></div></div>''')
    with k3:
        html(f'''<div class="card kpi"><div><div class="lbl"><span>NOWCAST ACCURACY</span><span>✓</span></div>
        <div class="big">{ncm["Accuracy"]:.1%}</div>
        <div class="sub">exact class on {art.meta["n_test"]:,} unseen city-days from {CUTOFF:%d %b}</div></div>
        <div class="foot"><span>{delta_html((ncm["Accuracy"] - base["Accuracy"]) * 100, " pts", good_down=False, fmt="{:+.1f}")}
        vs yesterday's class</span><span>±1 class {ncm["Within ±1 class"]:.0%}</span></div></div>''')
    with k4:
        html(f'''<div class="card kpi"><div><div class="lbl"><span>CHECK VS REPORTED</span><span>⊙</span></div>
        <div class="big">{hits}/{len(sel)}</div>
        <div class="sub">selected cities estimated in the exact reported class on {date:%d %b}</div></div>
        <div class="foot"><span>within ±1 class: {(abs(sel["pred"] - sel["observed"]) <= 1).mean():.0%}</span></div></div>''')
    st.write("")

    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        with st.container(border=True):
            html('''<div class="sec-title">🛰 Current AQI by City <span class="chip info">nowcast</span></div>
            <div class="sec-sub">Dot colour = estimated class now · dashed red ring = health alert · hover for weather and reported class</div>''')
            nc_city_map(sel, alert, labels=len(sel) <= 15, basemap=basemap_picker("nc_basemap"))
            html(legend_html())
    with right:
        with st.container(border=True, height=650):
            html(f'''<div class="sec-title">📊 Nowcast Matrix <span class="chip info">Sorted by Risk</span></div>
            <div class="sec-sub">Estimated now vs reported on {date:%d %b} · ✓/✗ = exact match</div>''')
            rows = []
            for _, r in sel.iterrows():
                p_, o_ = int(r["pred"]), int(r["observed"])
                hot = r["p_high"] >= alert
                chk = (f'<span style="color:#34d399">✓ match</span>' if p_ == o_ else
                       f'<span style="color:#fb7185">✗ off by {p_ - o_:+d}</span>')
                rows.append(f'''<div class="mx-row {"hot" if hot else ""}">
                <span class="dot" style="background:{META[p_]["color"]}"></span>
                <div><div class="city">{r["city_name"]}{'<span class="risk">ALERT</span>' if hot else ''}</div>
                <div class="conf">P(≥ Poor) {r["p_high"]:.0%} · {chk}</div></div>
                <div><div class="h">NOWCAST</div>{pill(p_)}</div>
                <div><div class="h">REPORTED</div>{pill(o_)}</div>
                <div class="mono" style="text-align:right;font-size:.72rem;color:{MUTED}">{r["temp"]:.0f}°C<br>{r["humidity"]:.0f}%</div></div>''')
            html("".join(rows))
    st.write("")

    a, b = st.columns([1, 1.1], gap="medium")
    with a:
        with st.container(border=True):
            html('<div class="sec-title">🩺 Same-Day Health Guidance</div>'
                 '<div class="sec-sub">Pick a city · advice escalates to the Poor level when the alert triggers</div>')
            city = st.selectbox("City", list(sel["city_name"]), label_visibility="collapsed", key="nc_city")
            r = sel.set_index("city_name").loc[city]
            c = int(r["pred"])
            is_alert = r["p_high"] >= alert
            adv = max(c, 4) if is_alert else c
            html(f'''<div style="display:flex;align-items:center;justify-content:space-between;margin:.3rem 0">
            <div style="font-size:1.6rem;font-weight:800;color:{TEXT}">Scale {c}</div>{label_pill(c)}</div>
            <div class="sub" style="color:{MUTED};font-size:.82rem">Confidence {r["confidence"]:.0%} ·
            P(≥ Poor) <b style="color:{TEXT}">{r["p_high"]:.0%}</b> · {r["weather_main"]}, {r["temp"]:.1f} °C</div>''')
            fig = go.Figure()
            for cc in P.CLASSES:
                fig.add_bar(y=[""], x=[r[f"p{cc}"]], orientation="h", name=f"{cc} · {META[cc]['label']}",
                            marker_color=META[cc]["color"], marker_line=dict(color=CARD, width=2),
                            hovertemplate=f"Scale {cc} ({META[cc]['label']}): " + "%{x:.1%}<extra></extra>")
            fig.update_layout(barmode="stack", showlegend=False)
            fig.update_xaxes(range=[0, 1], showticklabels=False, showgrid=False)
            fig.update_yaxes(showticklabels=False)
            st.plotly_chart(plotly_base(fig, 54), use_container_width=True, config=PLOTLY_CFG)
            if is_alert:
                html(f'''<div style="background:linear-gradient(90deg,rgba(225,29,72,.28),rgba(225,29,72,.08));
                border:1px solid #9f1239;border-radius:10px;padding:.6rem .8rem;margin-bottom:.4rem;color:{TEXT};font-size:.85rem">
                ⚠️ <b>Precautionary health alert</b> — P(≥ Poor) {r["p_high"]:.0%} ≥ trigger {alert:.0%}.</div>''')
            html("".join(
                f'<div class="mx-row" style="grid-template-columns:1fr 2fr;padding:.45rem .4rem">'
                f'<div class="h" style="font-size:.66rem">{g.upper()}</div>'
                f'<div style="font-size:.84rem;color:{TEXT}">{t}</div></div>'
                for g, t in P.HEALTH_ADVICE[adv].items()))
    with b:
        with st.container(border=True):
            html('<div class="sec-title">🚨 Health-Alert Trigger Trade-off</div>'
                 '<div class="sec-sub">Lower trigger = more Poor+ days caught, more false alarms (unseen days from '
                 f'{CUTOFF:%d %b})</div>')
            fig = go.Figure()
            fig.add_scatter(x=rec.index, y=rec["recall"], name="Poor+ days caught (recall)", mode="lines+markers",
                            line=dict(color="#fb7185", width=2), hovertemplate="trigger %{x:.2f}: %{y:.1%}<extra></extra>")
            fig.add_scatter(x=rec.index, y=rec["precision"], name="Alerts that were right (precision)",
                            mode="lines+markers", line=dict(color=ACCENT, width=2),
                            hovertemplate="trigger %{x:.2f}: %{y:.1%}<extra></extra>")
            fig.add_vline(x=alert, line=dict(color=TEXT, dash="dot", width=1))
            fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
            fig.update_xaxes(title="Trigger: P(≥ Poor)")
            st.plotly_chart(plotly_base(fig, 380), use_container_width=True, config=PLOTLY_CFG)

    with st.expander("Method & limitations"):
        st.markdown(f"""
* **Model:** the **{P.PROD_MODEL}** from `AQI_Nowcasting_Final.ipynb` (best accuracy, weighted F1 and PR AUC of its 14
  models on unseen days) with the
  same features: weather, location, time (cyclical hour and month), label-encoded categoricals and the city's
  **previous-day readings** (yesterday's AQI class, PM2.5, PM10, CO, NO₂, O₃, SO₂). Today's pollutant readings are
  excluded, so the estimate does not depend on the reading it replaces.
* **Honest estimates (chronological split):** the model is trained only on the {art.meta["n_train"]:,} city-days
  before {CUTOFF:%d %b %Y} and estimates the {art.meta["n_test"]:,} city-days from that date to
  {art.meta["last_date"]:%d %b %Y}, which it has never seen. This mirrors real use: build on past data, apply to
  new days. Earlier dates are the training period, so they have no nowcast.
* **Baseline:** simply repeating yesterday's AQI class is {base["Accuracy"]:.1%} accurate on these days against
  {ncm["Accuracy"]:.1%} for the model, because air quality persists from day to day. The model's value is its
  probabilities: they rank cities by risk and drive the health alert.
* **Missing history:** when a city has no reading from exactly one day earlier ({(~FR["has_lag"]).sum()} of
  {len(FR):,} city-days), lag features are set to -1 and flagged, and estimates are less reliable.
* **Scope:** only the {art.meta["n_cities"]} cities in the dataset. The model knows each city's location and
  identity, so it does not apply to places outside the dataset.
* **Limitations:** one snapshot per city per day (≈19–23 UTC), so the daily cycle is not modelled. The reported
  classes come from OpenWeather. Estimates support, and do not replace, official advisories.
""")


# ============================================================================ sidebar
with st.sidebar:
    html('<div class="sb-title">☷&nbsp; PARAMETERS &amp; CONFIG</div>')
    page = st.radio("Navigation", [NOWCAST_PAGE, "Model Diagnostics", "Spatial Telemetry"],
                    label_visibility="collapsed")

    html('<div class="sb-label">TARGET REGION</div>')
    region_opts = list(P.REGIONS.keys()) + ["All Asia"]
    region = st.selectbox("Target region", region_opts, label_visibility="collapsed")
    pool = CITY_INFO if region == "All Asia" else CITY_INFO[CITY_INFO["region"] == region]

    html('<div class="sb-label">CITIES</div>')
    nc_default = [c for c in P.DEFAULT_STATIONS.get(region, []) if c in pool.index] or list(pool.index[:8])
    cities = st.multiselect("Cities", list(pool.index), default=nc_default, key=f"nc_cities::{region}",
                            label_visibility="collapsed", max_selections=20)

    html('<div class="sb-label">AS-OF DATE</div>')
    date_opts = TEST_DATES if page == NOWCAST_PAGE else DATES
    as_of = pd.Timestamp(st.select_slider("Nowcast date", options=date_opts, value=date_opts[-1],
                                          key=f"nc_date::{page == NOWCAST_PAGE}",
                                          format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y")))
    if page == NOWCAST_PAGE:
        st.caption(f"Nowcasts cover {pd.Timestamp(TEST_DATES[0]):%d %b} – {pd.Timestamp(TEST_DATES[-1]):%d %b}: "
                   f"days after the training period.")
    html('<div class="sb-label">HEALTH-ALERT TRIGGER</div>')
    alert = st.slider("Alert when P(≥ Poor) is at least", 0.10, 0.70, P.NC_ALERT_DEFAULT, 0.05)
    if page == "Spatial Telemetry":
        lookback = st.slider("Lookback (days)", 7, 30, 14)
    html(f'''<div class="sb-card">
    <div class="row"><span class="k">Model</span><span>{P.PROD_MODEL} (notebook)</span></div>
    <div class="row"><span class="k">Trained on</span><span>days before {CUTOFF:%d %b}</span></div>
    <div class="row"><span class="k">Inputs</span><span>Weather · place · time · lags</span></div>
    <div class="row"><span class="k">Horizon</span><span style="color:#34d399">Now (same day)</span></div>
    </div>''')

# ============================================================================ PAGE: NOWCAST
if page == NOWCAST_PAGE:
    render_nowcast(region, cities, as_of, alert)

# ============================================================================ PAGE: DIAGNOSTICS
elif page == "Model Diagnostics":
    from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve,
                                 precision_recall_fscore_support, roc_curve)

    topbar("ST.DIAGNOSTICS")
    NB_BY_NAME = {m["name"]: m for m in art.nb["models"]}
    # emphasis palette (validated on the card surface): selected / compared / every other model
    SEL_COL, CMP_COL, REST_COL = "#338ced", "#e24d8b", "#64748b"
    # feature-group palette: reference categorical slots 1-4, dark steps (validated, adjacent pairs)
    GROUPS = {"Yesterday's readings": "#338ced", "Weather": "#e76624", "Location": "#00a888", "Time": "#d28e05"}
    METRICS = {  # key -> (short label, format, higher is better)
        "Weighted F1": ("Weighted F1", "{:.3f}", True),
        "Test Accuracy": ("Accuracy", "{:.1%}", True),
        "ROC AUC (macro OvR)": ("ROC AUC", "{:.3f}", True),
        "PR AUC (macro)": ("PR AUC", "{:.3f}", True),
        "High-risk recall (≥4)": ("Poor+ recall", "{:.1%}", True),
        "Gap (pts)": ("Train–test gap", "{:.1f} pts", False),
    }

    def bundle(name: str) -> dict:
        """y_true, probabilities and metadata for one model on the test days (chronological split)."""
        m = NB_BY_NAME[name]
        return dict(y=art.nb["y_test"], proba=m["proba"].astype(float), train_acc=m["train_acc"],
                    importance=m["importance"], family=m["family"], settings=m["settings"],
                    split=f"trained before {CUTOFF:%d %b} ({art.nb['n_train']:,} rows) · tested on "
                          f"{art.nb['n_test']:,} later rows")

    @st.cache_data(show_spinner=False)
    def _summary(name: str, version: str) -> dict:   # version: recompute when the models change
        b = bundle(name)
        return P.summarise(b["y"], b["proba"], b["train_acc"])

    def summary(name: str) -> dict:
        return _summary(name, P.ARTIFACT_VERSION)

    @st.cache_data(show_spinner=False)
    def _paired_gap(a: str, b: str, version: str, n_boot: int = 300) -> tuple[float, float, float]:
        """Weighted-F1 difference a − b on the same test rows, with a 95% paired-bootstrap interval."""
        y = art.nb["y_test"]
        pa = np.asarray(P.CLASSES)[NB_BY_NAME[a]["proba"].argmax(1)]
        pb = np.asarray(P.CLASSES)[NB_BY_NAME[b]["proba"].argmax(1)]
        rng = np.random.default_rng(42)
        diffs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            diffs.append(f1_score(y[i], pa[i], average="weighted") - f1_score(y[i], pb[i], average="weighted"))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return (f1_score(y, pa, average="weighted") - f1_score(y, pb, average="weighted"), float(lo), float(hi))

    def feature_group(f: str) -> str:
        if f.endswith("_lag1") or f == "lag_missing":
            return "Yesterday's readings"
        if f in ("country_code", "country_name", "city_name", "city_population", "country_population",
                 "geo_lat", "geo_lon", "geonames_feature_code"):
            return "Location"
        if f in ("day", "day_of_week", "season", "is_weekend", "is_daytime", "hour_sin", "hour_cos",
                 "month_sin", "month_cos", "hour", "month"):
            return "Time"
        return "Weather"

    names = list(art.notebook_board["Model"])                   # best weighted F1 first
    leader = art.notebook_board["Model"].iloc[0]

    # ---------- header
    html(f'''<div class="card hero">
    <h1>🧪 Model Diagnostics</h1>
    <span class="chip info">{len(art.nb["models"])} NOTEBOOK MODELS</span>&nbsp;
    <span class="chip">TEST FROM {CUTOFF:%d %b} · {art.nb["n_test"]:,} ROWS</span>&nbsp;
    <span class="chip">{art.nb["n_features"]} FEATURES</span>
    <div class="meta">Every model from <b>AQI_Nowcasting_Final.ipynb</b> trained on the city-days before
    <b>{CUTOFF:%d %b %Y}</b> and scored on the later days it has never seen (chronological split). The production
    nowcast is <b>{P.PROD_MODEL}</b> (★). Pick a model, optionally a second to compare, and every panel below
    follows.</div></div>''')
    st.write("")

    # ---------- one control row scoping the whole page
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.25, 1.25, 1], gap="medium")
        with c1:
            html(f'<div class="sb-label" style="margin-top:0"><span><span class="dot" style="background:{SEL_COL}">'
                 f'</span>&nbsp; MODEL</span></div>')
            sel = st.selectbox("Model", names, index=0, key="diag_model", label_visibility="collapsed",
                               format_func=lambda n: f"#{names.index(n) + 1}  {n}"
                               + ("  ★ production" if n == P.PROD_MODEL else ""))
        with c2:
            html(f'<div class="sb-label" style="margin-top:0"><span><span class="dot" style="background:{CMP_COL}">'
                 f'</span>&nbsp; COMPARE WITH</span></div>')
            cmp_ = st.selectbox("Compare with", [None] + [n for n in names if n != sel], index=0, key="diag_cmp",
                                label_visibility="collapsed", format_func=lambda n: "— none —" if n is None else n)
        with c3:
            html('<div class="sb-label" style="margin-top:0">RANK MODELS BY</div>')
            metric = st.selectbox("Rank by", list(METRICS), index=0, key="diag_metric",
                                  label_visibility="collapsed", format_func=lambda k: METRICS[k][0])
    B, S = bundle(sel), summary(sel)
    BC, SC = (bundle(cmp_), summary(cmp_)) if cmp_ else (None, None)
    ALL = pd.DataFrame([dict(Model=n, **summary(n)) for n in names])

    # ---------- profile card with an automatic verdict
    if sel == leader:
        runner = art.notebook_board["Model"].iloc[1]
        d, lo, hi = _paired_gap(sel, runner, P.ARTIFACT_VERSION)
        verdict = (("chip ok", "BEST MODEL", f"Highest weighted F1, and ahead of {runner} by {d:+.3f} "
                    f"(95% CI {lo:+.3f} to {hi:+.3f}): a clear lead.") if lo > 0 else
                   ("chip warn", "TOP · TIED", f"Highest weighted F1, but only {d:+.3f} ahead of {runner} "
                    f"(95% CI {lo:+.3f} to {hi:+.3f}): statistically a tie."))
    else:
        d, lo, hi = _paired_gap(sel, leader, P.ARTIFACT_VERSION)
        verdict = (("chip warn", "TIED WITH LEADER", f"{d:+.3f} weighted F1 vs {leader} (95% CI {lo:+.3f} to "
                    f"{hi:+.3f}): the gap is within noise.") if hi >= 0 else
                   ("chip", "BEHIND LEADER", f"{d:+.3f} weighted F1 vs {leader} (95% CI {lo:+.3f} to {hi:+.3f}): "
                    f"clearly weaker on the unseen days."))
    rank = names.index(sel) + 1
    fam_col = P.FAMILY_COLORS.get(B["family"], SEL_COL)
    html(f'''<div class="card" style="padding:1rem 1.2rem;margin:.9rem 0 .9rem 0;border-left:4px solid {SEL_COL}">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap">
      <div><div style="font-size:1.45rem;font-weight:800;color:{TEXT}">{sel}</div>
      <div class="sec-sub" style="margin:.35rem 0 0 0">
        <span class="dot" style="background:{fam_col}"></span>&nbsp;{B["family"]} &nbsp;·&nbsp; ⚙ {B["settings"]}
        &nbsp;·&nbsp; 🧪 {B["split"]}</div></div>
      <div style="text-align:right"><div class="mono" style="font-size:1.9rem;font-weight:800;color:{TEXT};line-height:1">
        #{rank}<span style="font-size:.9rem;color:{MUTED}"> / {len(names)}</span></div>
        <div class="sec-sub" style="margin:.2rem 0 0 0">by weighted F1</div></div>
    </div>
    <div style="margin-top:.7rem;display:flex;gap:.6rem;align-items:center;flex-wrap:wrap">
      <span class="{verdict[0]}">{verdict[1]}</span><span style="color:{TEXT};font-size:.86rem">{verdict[2]}</span></div>
    {"" if not cmp_ else f'<div class="sec-sub" style="margin:.55rem 0 0 0"><span class="dot" style="background:{CMP_COL}"></span>&nbsp; compared with <b style="color:{TEXT}">{cmp_}</b> · {BC["split"]}</div>'}
    </div>''')

    # ---------- KPI tiles: value, delta vs compared model, and a meter showing where it sits among all models
    def kpi(col, key, note):
        lbl, fmt, up = METRICS[key]
        v, vals = S[key], ALL[key].dropna()
        with col:
            if np.isnan(v):
                body, meter = '<div class="big" style="font-size:1.7rem;color:#64748b">n/a</div>', ""
                note = "not defined for this model"
            else:
                body = f'<div class="big" style="font-size:1.7rem">{fmt.format(v)}</div>'
                lo_, hi_ = vals.min(), vals.max()
                pos = 0.5 if hi_ == lo_ else (v - lo_) / (hi_ - lo_)
                pos = pos if up else 1 - pos
                better = int((vals > v).sum() if up else (vals < v).sum()) + 1
                meter = (f'<div style="height:4px;background:#1f2a3c;border-radius:4px;margin:.55rem 0 .3rem 0">'
                         f'<div style="width:{max(pos, .03):.0%};height:4px;background:{SEL_COL};border-radius:4px"></div></div>'
                         f'<div class="mono" style="font-size:.66rem;color:{MUTED}">rank {better} of {len(vals)} '
                         f'· {"higher" if up else "lower"} is better</div>')
                if cmp_ and not np.isnan(SC[key]):
                    pts = key in ("Test Accuracy", "High-risk recall (≥4)")
                    d = (v - SC[key]) * (100 if pts else 1)
                    note = (delta_html(d, " pts" if pts else "", good_down=not up,
                                       fmt="{:+.1f}" if (pts or key == "Gap (pts)") else "{:+.3f}")
                            + f' <span style="color:{MUTED}">vs compared</span>')
            html(f'''<div class="card" style="padding:.85rem 1rem"><div class="dlbl">{lbl.upper()}</div>
            {body}<div class="sub" style="color:{MUTED};font-size:.78rem;min-height:1.2rem">{note}</div>{meter}</div>''')

    k = st.columns(6)
    for col, (key, note) in zip(k, [("Weighted F1", f"macro F1 {S['Macro F1']:.3f}"),
                                    ("Test Accuracy", f"±1 class {S['Within ±1 class']:.1%}"),
                                    ("ROC AUC (macro OvR)", "ranking quality"),
                                    ("PR AUC (macro)", "precision–recall"),
                                    ("High-risk recall (≥4)", "Poor+ days caught"),
                                    ("Gap (pts)", "overfitting gauge")]):
        kpi(col, key, note)
    st.write("")

    labels = [f"{c} {META[c]['label']}" for c in P.CLASSES]

    def emph(n):
        return SEL_COL if n == sel else CMP_COL if n == cmp_ else REST_COL

    t_lb, t_err, t_drv, t_cur, t_prod = st.tabs(["🏁 Leaderboard", "🧮 Errors", "🔍 Drivers",
                                                 "📉 Curves & alerts", "📡 Production vs baseline"])

    # ---------- TAB: leaderboard
    with t_lb:
        a, b = st.columns([1.15, 1], gap="medium")
        lbl, fmt, up = METRICS[metric]
        with a:
            with st.container(border=True):
                html(f'<div class="sec-title">Ranked by {lbl}</div>'
                     f'<div class="sec-sub">{"higher" if up else "lower"} is better · selected and compared models highlighted</div>')
                lb = ALL.dropna(subset=[metric]).sort_values(metric, ascending=not up)
                vals = lb[metric]
                txt = [fmt.format(v) if n in (sel, cmp_) else "" for n, v in zip(lb["Model"], vals)]
                fig = go.Figure(go.Bar(x=vals, y=lb["Model"], orientation="h", marker_color=[emph(n) for n in lb["Model"]],
                                       marker_line=dict(color=CARD, width=2), text=txt, textposition="outside",
                                       textfont=dict(color=TEXT), cliponaxis=False,
                                       hovertemplate="%{y}: " + ("%{x:.1f} pts" if metric == "Gap (pts)" else "%{x:.3f}")
                                       + "<extra></extra>"))
                fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
                if metric != "Gap (pts)":
                    fig.update_xaxes(range=[max(0.0, float(vals.min()) - .04), min(1.0, float(vals.max()) + .03)],
                                     tickformat=".0%" if "%" in fmt else ".2f")
                fig.update_layout(barcornerradius=4, bargap=.45)
                st.plotly_chart(plotly_base(fig, 30 * len(lb) + 40), use_container_width=True, config=PLOTLY_CFG)
        with b:
            with st.container(border=True):
                html('<div class="sec-title">Accuracy vs Overfitting</div>'
                     '<div class="sec-sub">top-left is best: high test accuracy, small train–test gap</div>')
                sc = ALL.dropna(subset=["Gap (pts)"])
                fig = go.Figure()
                rest = sc[~sc["Model"].isin([sel, cmp_])]
                fig.add_scatter(x=rest["Gap (pts)"], y=rest["Test Accuracy"], mode="markers", name="Other models",
                                marker=dict(size=10, color=REST_COL, line=dict(color=CARD, width=2)),
                                customdata=rest["Model"],
                                hovertemplate="%{customdata}<br>gap %{x:.1f} pts · accuracy %{y:.1%}<extra></extra>")
                for n, colr in [(sel, SEL_COL), (cmp_, CMP_COL)]:
                    r = sc[sc["Model"] == n]
                    if n and not r.empty:
                        fig.add_scatter(x=r["Gap (pts)"], y=r["Test Accuracy"], mode="markers+text", name=n,
                                        text=[n], textposition="top center", textfont=dict(color=TEXT, size=11),
                                        marker=dict(size=15, color=colr, line=dict(color=CARD, width=2)),
                                        hovertemplate=n + "<br>gap %{x:.1f} pts · accuracy %{y:.1%}<extra></extra>")
                fig.update_xaxes(title="Train–test gap (pts) → more overfit", rangemode="tozero")
                fig.update_yaxes(title="Test accuracy", tickformat=".0%")
                fig.update_layout(showlegend=False)
                st.plotly_chart(plotly_base(fig, 30 * len(names) + 40), use_container_width=True, config=PLOTLY_CFG)
        with st.expander("Full results table"):
            tbl = ALL.sort_values("Weighted F1", ascending=False)
            num = [c for c in tbl.columns if c != "Model"]
            st.dataframe(tbl.style.format({c: ("{:.1f}" if c == "Gap (pts)" else "{:.3f}") for c in num}, na_rep="—")
                         .apply(lambda r: [f"background-color:{'#12345a' if r['Model'] == sel else '#4a1d34' if r['Model'] == cmp_ else ''}"] * len(r), axis=1),
                         use_container_width=True, hide_index=True)

    # ---------- TAB: errors
    def confusion_fig(bb, colr):
        pred = np.asarray(P.CLASSES)[bb["proba"].argmax(1)]
        cm = confusion_matrix(bb["y"], pred, labels=P.CLASSES)
        cmn = cm / cm.sum(1, keepdims=True)
        fig = go.Figure(go.Heatmap(
            z=cmn, x=labels, y=labels, colorscale=[[0, "#0f1a2e"], [1, colr]], zmin=0, zmax=1, xgap=2, ygap=2,
            customdata=cm, text=[[f"{v:.0%}" for v in rr] for rr in cmn], texttemplate="%{text}",
            textfont=dict(color=TEXT, size=12), showscale=False,
            hovertemplate="Reported %{y}<br>Predicted %{x}<br>%{z:.1%} of row (n=%{customdata})<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title="Reported")
        fig.update_xaxes(title="Predicted")
        return plotly_base(fig, 380)

    def per_class(bb):
        pred = np.asarray(P.CLASSES)[bb["proba"].argmax(1)]
        p, r, f, n = precision_recall_fscore_support(bb["y"], pred, labels=P.CLASSES, zero_division=0)
        return pd.DataFrame({"Class": labels, "Precision": p, "Recall": r, "F1": f, "Support": n})

    with t_err:
        pairs = [(sel, B, SEL_COL)] + ([(cmp_, BC, CMP_COL)] if cmp_ else [])
        cols = st.columns(len(pairs), gap="medium")
        for col, (n, bb, colr) in zip(cols, pairs):
            with col:
                with st.container(border=True):
                    html(f'<div class="sec-title"><span class="dot" style="background:{colr}"></span>{n}</div>'
                         '<div class="sec-sub">confusion matrix · share of each reported class (rows sum to 100%) · '
                         'diagonal = correct</div>')
                    st.plotly_chart(confusion_fig(bb, colr), use_container_width=True, config=PLOTLY_CFG)
        with st.container(border=True):
            html('<div class="sec-title">Per-Class Recall</div>'
                 '<div class="sec-sub">share of each AQI class the model labels correctly · the Poor and Very Poor '
                 'classes matter most for health alerts</div>')
            fig = go.Figure()
            for n, bb, colr in pairs:
                pc = per_class(bb)
                fig.add_bar(x=pc["Class"], y=pc["Recall"], name=n, marker_color=colr,
                            marker_line=dict(color=CARD, width=2), text=[f"{v:.0%}" for v in pc["Recall"]],
                            textposition="outside", textfont=dict(color=TEXT, size=11), cliponaxis=False,
                            hovertemplate="%{x}: recall %{y:.1%}<extra>" + n + "</extra>")
            fig.update_layout(barmode="group", barcornerradius=4, bargap=.3 if cmp_ else .55, bargroupgap=.08,
                              showlegend=bool(cmp_))
            fig.update_yaxes(range=[0, 1.1], tickformat=".0%")
            st.plotly_chart(plotly_base(fig, 300), use_container_width=True, config=PLOTLY_CFG)
            st.dataframe(per_class(B).style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}",
                                                    "Support": "{:,}"}),
                         use_container_width=True, hide_index=True)

    # ---------- TAB: drivers
    with t_drv:
        with st.container(border=True):
            html('<div class="sec-title">What the Model Relies On</div>'
                 '<div class="sec-sub">share of total importance by feature group</div>')
            fig = go.Figure()
            rows_ = [(sel, B)] + ([(cmp_, BC)] if cmp_ else [])
            for g, colr in GROUPS.items():
                xs = []
                for n, bb in rows_:
                    imp_ = bb["importance"]
                    xs.append(float(imp_.loc[imp_["feature"].map(feature_group) == g, "gain"].sum()
                                    / max(imp_["gain"].sum(), 1e-12)))
                fig.add_bar(y=[n for n, _ in rows_], x=xs, name=g, orientation="h", marker_color=colr,
                            marker_line=dict(color=CARD, width=2), text=[f"{g} {v:.0%}" if v >= .12 else "" for v in xs],
                            textposition="inside", insidetextanchor="middle", textfont=dict(color="#ffffff", size=12),
                            hovertemplate=g + ": %{x:.1%}<extra>%{y}</extra>")
            fig.update_layout(barmode="stack", bargap=.35, legend=dict(traceorder="normal"))
            fig.update_xaxes(range=[0, 1], tickformat=".0%")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(plotly_base(fig, 90 + 60 * len(rows_)), use_container_width=True, config=PLOTLY_CFG)
        with st.container(border=True):
            kind = ("mean |coefficient|, strongest level for categoricals" if B["family"] == "Logistic Regression"
                    else "gain, normalised" if B["family"] in ("LightGBM", "XGBoost", "Production")
                    else "mean impurity decrease")
            html(f'<div class="sec-title">Top 15 Features</div>'
                 f'<div class="sec-sub">{sel} · {kind} · bar colour = feature group</div>')
            imp = B["importance"].head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp["gain"], y=imp["label"], orientation="h", name=sel,
                                   marker_color=[GROUPS[feature_group(f)] for f in imp["feature"]],
                                   marker_line=dict(color=CARD, width=2),
                                   customdata=[feature_group(f) for f in imp["feature"]],
                                   hovertemplate="%{y} (%{customdata}): %{x:.1%}<extra>" + sel + "</extra>"))
            if cmp_:
                ci = BC["importance"].set_index("feature")["gain"].reindex(imp["feature"]).fillna(0)
                fig.add_scatter(x=ci.values, y=imp["label"], mode="markers", name=f"{cmp_}",
                                marker=dict(symbol="line-ns", size=16, line=dict(color=CMP_COL, width=3)),
                                hovertemplate="%{y}: %{x:.1%}<extra>" + cmp_ + "</extra>")
            fig.update_layout(barcornerradius=4, bargap=.3, showlegend=bool(cmp_))
            fig.update_xaxes(tickformat=".0%")
            st.plotly_chart(plotly_base(fig, 470), use_container_width=True, config=PLOTLY_CFG)
            html('<div class="legend">' + "".join(f'<span><span class="dot" style="background:{c}"></span>&nbsp;{g}</span>'
                                                  for g, c in GROUPS.items())
                 + (f'<span><span style="color:{CMP_COL};font-weight:800">|</span>&nbsp;{cmp_}</span>' if cmp_ else "")
                 + "</div>")

    # ---------- TAB: curves & alerts
    def alert_curve(bb):
        hi, ph = np.asarray(bb["y"]) >= 4, bb["proba"][:, 3:].sum(1)
        ts = np.round(np.arange(0.10, 0.71, 0.05), 2)
        return pd.DataFrame(dict(threshold=ts, recall=[(ph >= t)[hi].mean() for t in ts],
                                 precision=[hi[ph >= t].mean() if (ph >= t).any() else np.nan for t in ts]))

    with t_cur:
        a, b = st.columns(2, gap="medium")
        with a:
            with st.container(border=True):
                html(f'<div class="sec-title">Per-Class Curves</div>'
                     f'<div class="sec-sub">{sel} · one-vs-rest per AQI class · dotted = chance level</div>')
                curve = st.segmented_control("Curve", ["ROC", "Precision–Recall"], default="ROC", key="diag_curve",
                                             label_visibility="collapsed") or "ROC"
                fig = go.Figure()
                yv = np.asarray(B["y"])
                for i, c in enumerate(P.CLASSES):
                    yt, s_ = (yv == c).astype(int), B["proba"][:, i]
                    if curve == "ROC":
                        xs, ys, _ = roc_curve(yt, s_)
                    else:
                        ys, xs, _ = precision_recall_curve(yt, s_)
                    step = max(1, len(xs) // 300)
                    fig.add_scatter(x=xs[::step], y=ys[::step], mode="lines", name=labels[i],
                                    line=dict(color=META[c]["color"], width=2),
                                    hovertemplate=labels[i] + ": (%{x:.2f}, %{y:.2f})<extra></extra>")
                    if curve != "ROC":
                        fig.add_hline(y=yt.mean(), line=dict(color=META[c]["color"], dash="dot", width=1))
                if curve == "ROC":
                    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
                                    line=dict(color=MUTED, dash="dot", width=1), hoverinfo="skip")
                    fig.update_xaxes(title="False positive rate", range=[0, 1])
                    fig.update_yaxes(title="True positive rate", range=[0, 1.02])
                else:
                    fig.update_xaxes(title="Recall", range=[0, 1])
                    fig.update_yaxes(title="Precision", range=[0, 1.02])
                st.plotly_chart(plotly_base(fig, 420), use_container_width=True, config=PLOTLY_CFG)
        with b:
            with st.container(border=True):
                html('<div class="sec-title">Health-Alert Trade-off</div>'
                     '<div class="sec-sub">alert when P(class ≥ Poor) ≥ trigger · solid = recall, dotted = precision · '
                     'vertical line = sidebar trigger</div>')
                fig = go.Figure()
                for n, bb, colr in [(sel, B, SEL_COL)] + ([(cmp_, BC, CMP_COL)] if cmp_ else []):
                    ac = alert_curve(bb)
                    fig.add_scatter(x=ac["threshold"], y=ac["recall"], mode="lines+markers", name=f"{n} · recall",
                                    line=dict(color=colr, width=2), marker=dict(size=8, line=dict(color=CARD, width=2)),
                                    hovertemplate="trigger %{x:.2f}: recall %{y:.1%}<extra>" + n + "</extra>")
                    fig.add_scatter(x=ac["threshold"], y=ac["precision"], mode="lines+markers", name=f"{n} · precision",
                                    line=dict(color=colr, width=2, dash="dot"),
                                    marker=dict(size=8, symbol="diamond", line=dict(color=CARD, width=2)),
                                    hovertemplate="trigger %{x:.2f}: precision %{y:.1%}<extra>" + n + "</extra>")
                fig.add_vline(x=alert, line=dict(color=TEXT, width=1))
                fig.update_yaxes(tickformat=".0%")
                fig.update_xaxes(title="Trigger: P(≥ Poor)")
                fig = plotly_base(fig, 420)
                fig.update_layout(legend=dict(orientation="h", y=-0.22, yanchor="top", x=0), margin=dict(b=10))
                st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG)
                ac = alert_curve(B)
                at_ = ac.iloc[(ac["threshold"] - alert).abs().argsort().iloc[0]]
                html(f'<div class="sec-sub" style="margin:0">At trigger {alert:.2f}, {sel} catches '
                     f'<b style="color:{TEXT}">{at_["recall"]:.0%}</b> of Poor+ days and '
                     f'<b style="color:{TEXT}">{at_["precision"]:.0%}</b> of its alerts are right.</div>')

    # ---------- TAB: production nowcast vs naive baseline
    with t_prod:
        board = art.board.set_index("Model")
        prod_, base_ = board.iloc[0], board.iloc[1]
        c = st.columns(3)
        for col, lbl, v, bv, f_ in [(c[0], "ACCURACY", prod_["Accuracy"], base_["Accuracy"], "{:.1%}"),
                                    (c[1], "WEIGHTED F1", prod_["Weighted F1"], base_["Weighted F1"], "{:.3f}"),
                                    (c[2], "WITHIN ±1 CLASS", prod_["Within ±1 class"], base_["Within ±1 class"], "{:.1%}")]:
            with col:
                html(f'''<div class="card" style="padding:.85rem 1rem"><div class="dlbl">{lbl}</div>
                <div class="big" style="font-size:1.7rem">{f_.format(v)}</div>
                <div class="sub" style="color:{MUTED};font-size:.8rem">yesterday's class {f_.format(bv)} ·
                {delta_html((v - bv) * 100, " pts", good_down=False, fmt="{:+.1f}")}</div></div>''')
        st.write("")
        with st.container(border=True):
            html(f'<div class="sec-title">Daily Accuracy, 7-day Rolling</div>'
                 f'<div class="sec-sub">{P.PROD_MODEL} nowcast on unseen days vs simply repeating yesterday\'s AQI class</div>')
            fig = go.Figure()
            for name, colr in [("Nowcast", SEL_COL), ("Previous reading", REST_COL)]:
                s_ = art.daily_acc[art.daily_acc["model"] == name].set_index("date")["accuracy"].rolling(7, 1).mean()
                fig.add_scatter(x=s_.index, y=s_.values, mode="lines", name=name, line=dict(color=colr, width=2),
                                hovertemplate=name + " · %{x|%d %b}: %{y:.1%}<extra></extra>")
                fig.add_annotation(x=s_.index[-1], y=s_.values[-1], text=f" {name}", showarrow=False,
                                   xanchor="left", font=dict(color=TEXT, size=11))
            fig.update_yaxes(tickformat=".0%")
            fig = plotly_base(fig, 300)
            fig.update_layout(hovermode="x unified", showlegend=False, margin=dict(l=10, r=120, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG)
            st.dataframe(art.board.style.format({c: "{:.3f}" for c in art.board.columns if c != "Model"}),
                         use_container_width=True, hide_index=True)

# ============================================================================ PAGE: SPATIAL
else:
    topbar("ST.TELEMETRY")
    region_cities = list(pool.index)
    day = FR[(FR["date"] == as_of) & (FR["city_name"].isin(region_cities))]
    if as_of < CUTOFF:   # training period: the model learned from these days, so no nowcast is shown
        view = "Reported"
        st.caption(f"ℹ️ {as_of:%d %b} is in the training period (before {CUTOFF:%d %b}), so only reported classes "
                   f"are shown. Nowcasts start on {CUTOFF:%d %b}.")
    else:
        view = st.segmented_control("Layer", ["Nowcast", "Reported"], default="Nowcast") or "Nowcast"
    with st.container(border=True):
        html(f'''<div class="sec-title">🗺 Spatial Telemetry · {region}</div>
        <div class="sec-sub">{len(day)} cities · {view.lower()} class on {as_of:%d %b %Y} · hover a city for details</div>''')
        if day.empty:
            st.info("No data for this region on this date.")
        else:
            nc_city_map(day, alert, labels=len(day) <= 15, cls_col="pred" if view == "Nowcast" else "observed",
                        height=560, basemap=basemap_picker("tel_basemap"))
        html(legend_html())

    win_start = as_of - pd.Timedelta(days=lookback - 1)
    a, b = st.columns([1.2, 1], gap="medium")
    with a:
        with st.container(border=True):
            html(f'''<div class="sec-title">📊 Regional AQI Class Mix</div>
            <div class="sec-sub">Share of {region} cities in each reported class, past {lookback} days</div>''')
            rh = FR[(FR["city_name"].isin(region_cities)) & (FR["date"].between(win_start, as_of))]
            mix = (rh.groupby(["date", "observed"]).size().unstack(fill_value=0)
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
            html('<div class="sec-title">🌬 City Telemetry</div>'
                 f'<div class="sec-sub">Pollutants (µg/m³) and meteorology for selected cities on {as_of:%d %b}</div>')
            tel = FR[(FR["date"] == as_of) & (FR["city_name"].isin(cities))].copy()
            tel["Stagnation"] = [P.stagnation(r)[2] for _, r in tel.iterrows()]
            tel = tel[["city_name", "observed", "pred", "pm2_5", "pm10", "o3", "no2", "so2", "co",
                       "wind_speed", "humidity", "Stagnation"]].rename(columns={
                "city_name": "City", "observed": "AQI", "pred": "Nowcast", "pm2_5": "PM2.5", "pm10": "PM10",
                "o3": "O₃", "no2": "NO₂", "so2": "SO₂", "co": "CO", "wind_speed": "Wind m/s", "humidity": "RH %"})
            st.dataframe(tel.style.format(precision=1, na_rep="—").background_gradient(
                subset=["Stagnation"], cmap="Blues", vmin=0, vmax=1),
                use_container_width=True, hide_index=True)

footer()
