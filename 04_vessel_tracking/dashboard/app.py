"""Dashboard geoespacial de monitoramento marítimo (Streamlit + pydeck).

    streamlit run 04_vessel_tracking/dashboard/app.py

Lê os resultados de outputs/ (padrão) ou do PostGIS (variável MARITIME_DB_URL).
"""
from __future__ import annotations

import hashlib
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap import load_config, resolve  # noqa: E402
from data_access import load_from_files, load_from_postgis  # noqa: E402

EVENT_STYLE = {
    "turn":      {"label": "Mudança de rumo", "color": [255, 149, 0]},
    "stop":      {"label": "Parada",          "color": [90, 120, 160]},
    "loitering": {"label": "Loitering",       "color": [175, 82, 222]},
    "ais_gap":   {"label": "Lacuna de AIS",   "color": [255, 59, 48]},
    "encounter": {"label": "Encontro",        "color": [255, 45, 146]},
}
DET_STYLE = {"matched": [52, 199, 89], "dark_candidate": [255, 59, 48], "unmatched": [255, 204, 0]}

st.set_page_config(page_title="Monitoramento Marítimo Rio Grande", page_icon="🛰️", layout="wide")


# --------------------------------------------------------------------------- helpers
def vessel_color(mmsi: int) -> list[int]:
    h = int(hashlib.md5(str(mmsi).encode()).hexdigest()[:6], 16)
    hue = (h % 360) / 360
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.85)
    return [int(r * 255), int(g * 255), int(b * 255)]


def fmt_time(ts) -> str:
    return pd.Timestamp(ts).strftime("%d/%m %H:%M") if pd.notna(ts) else "—"


@st.cache_data(show_spinner="Carregando dados…")
def get_data(source: str, outputs: str, ports: str, land: str, url: str):
    if source == "PostGIS":
        return load_from_postgis(url, Path(ports), Path(land))
    return load_from_files(Path(outputs), Path(ports), Path(land))


def fit_zoom(lons, lats, px: int = 420) -> float:
    span = max(np.ptp(lons), np.ptp(lats), 0.01) * 1.4
    return float(np.clip(np.log2(360 * px / (512 * span)), 6, 14))


def paths_from_points(pts: pd.DataFrame, names: dict) -> pd.DataFrame:
    rows = []
    for tid, g in pts.groupby("track_id", sort=False):
        if len(g) < 2:
            continue
        m = int(g["mmsi"].iloc[0])
        rows.append({"path": g[["lon", "lat"]].round(5).values.tolist(), "color": vessel_color(m),
                     "tooltip": f"<b>{names.get(m, m)}</b><br/>MMSI {m}<br/>{fmt_time(g['timestamp'].min())} → "
                                f"{fmt_time(g['timestamp'].max())}<br/>vel. média {g['sog_used'].mean():.1f} nós"})
    return pd.DataFrame(rows)


def base_layers(data, pts, events, dets, names, show):
    layers = []
    land = data.get("land")
    if show.get("land") and land is not None and len(land):
        polys = [p for g in land.geometry for p in (getattr(g, "geoms", None) or [g])]
        lp = pd.DataFrame({"polygon": [list(p.exterior.coords) for p in polys], "tooltip": "terra (máscara)"})
        layers.append(pdk.Layer("PolygonLayer", lp, get_polygon="polygon", get_fill_color=[200, 190, 170, 90],
                                get_line_color=[150, 140, 120, 200], line_width_min_pixels=1))
    ports = data["ports"]
    if show["ports"] and len(ports):
        zp = pd.DataFrame({
            "polygon": [list(g.exterior.coords) for g in ports.geometry],
            "tooltip": [f"<b>{n}</b><br/>{t}" for n, t in zip(ports.get("name", ""), ports.get("zone_type", ""))]})
        layers.append(pdk.Layer("PolygonLayer", zp, get_polygon="polygon", get_fill_color=[0, 122, 255, 25],
                                get_line_color=[0, 122, 255, 160], line_width_min_pixels=1, pickable=True))
    if show["tracks"] and len(pts):
        layers.append(pdk.Layer("PathLayer", paths_from_points(pts, names), get_path="path", get_color="color",
                                width_min_pixels=2, pickable=True))
    if show["detections"] and len(dets):
        d = pd.DataFrame({"lon": dets["lon"], "lat": dets["lat"],
                          "color": [DET_STYLE.get(s, [200, 200, 200]) for s in dets["status"]],
                          "tooltip": [f"<b>Detecção SAR #{i}</b><br/>{'AIS: ' + str(n) if s == 'matched' else 'SEM AIS — candidato a dark vessel'}"
                                      f"<br/>comprimento ≈ {length:.0f} m"
                                      for i, s, n, length in zip(dets["detection_id"], dets["status"],
                                                                 dets.get("name", [None] * len(dets)), dets["length_m"])]})
        layers.append(pdk.Layer("ScatterplotLayer", d, get_position=["lon", "lat"], get_fill_color="color",
                                get_line_color=[255, 255, 255], stroked=True, line_width_min_pixels=1,
                                get_radius=350, radius_min_pixels=5, pickable=True, opacity=0.85))
    if show["events"] and len(events):
        e = pd.DataFrame({"lon": events["lon"], "lat": events["lat"],
                          "color": [EVENT_STYLE.get(t, {"color": [0, 0, 0]})["color"] for t in events["event_type"]],
                          "tooltip": [f"<b>{EVENT_STYLE.get(t, {}).get('label', t)}</b><br/>{names.get(m, m)}<br/>"
                                      f"{fmt_time(a)} · {dur:.0f} min<br/>{desc}"
                                      for t, m, a, dur, desc in zip(events["event_type"], events["mmsi"],
                                                                    events["t_start"], events["duration_min"],
                                                                    events["description"])]})
        layers.append(pdk.Layer("ScatterplotLayer", e, get_position=["lon", "lat"], get_fill_color="color",
                                get_radius=500, radius_min_pixels=6, stroked=True, get_line_color=[0, 0, 0],
                                line_width_min_pixels=1, pickable=True, opacity=0.9))
    return layers


def deck(layers, bbox, zoom=9.6):
    view = pdk.ViewState(longitude=(bbox[0] + bbox[2]) / 2, latitude=(bbox[1] + bbox[3]) / 2, zoom=zoom)
    return pdk.Deck(layers=layers, initial_view_state=view, map_provider="carto", map_style="light",
                    tooltip={"html": "{tooltip}", "style": {"fontSize": "12px"}})


# --------------------------------------------------------------------------- dados
cfg = load_config()
bbox = cfg["aoi"]["bbox"]
st.sidebar.title("🛰️ Monitoramento Marítimo")
st.sidebar.caption(f"AOI: {cfg['aoi']['name']}")
source = st.sidebar.radio("Fonte de dados", ["Arquivos", "PostGIS"], horizontal=True)
try:
    data = get_data(source, str(resolve(cfg["paths"]["outputs"])), str(resolve(cfg["paths"]["port_polygons"])),
                    str(resolve(cfg["paths"]["land_polygons"])), cfg["database"]["url"])
except Exception as exc:  # noqa: BLE001
    st.error(f"Não foi possível carregar os dados de {source}: {exc}")
    st.stop()

points, events, dets = data["points"], data["events"], data["detections"]
if points.empty:
    st.warning("Nenhum resultado encontrado. Rode primeiro:  `python scripts/run_pipeline.py --synthetic`")
    st.stop()

names = points.dropna(subset=["name"]).groupby("mmsi")["name"].first().to_dict()

# --------------------------------------------------------------------------- filtros
t_min, t_max = points["timestamp"].min().to_pydatetime(), points["timestamp"].max().to_pydatetime()
t_range = st.sidebar.slider("Janela de tempo (UTC)", min_value=t_min, max_value=t_max, value=(t_min, t_max),
                            step=timedelta(minutes=5), format="DD/MM HH:mm")
labels = {m: f"{names.get(m, 'sem nome')} ({m})" for m in sorted(points["mmsi"].unique())}
sel = st.sidebar.multiselect("Navios", options=list(labels), format_func=labels.get,
                             placeholder="Todos os navios")
ev_types = st.sidebar.multiselect("Tipos de evento", options=list(EVENT_STYLE),
                                  default=list(EVENT_STYLE), format_func=lambda t: EVENT_STYLE[t]["label"])
st.sidebar.markdown("**Camadas**")
show = {"tracks": st.sidebar.checkbox("Trajetórias AIS", True),
        "events": st.sidebar.checkbox("Eventos", True),
        "detections": st.sidebar.checkbox("Detecções SAR", True),
        "ports": st.sidebar.checkbox("Zonas portuárias", True),
        "land": st.sidebar.checkbox("Máscara de terra", True)}
st.sidebar.caption(f"Fonte: {data['source']}")

t0, t1 = pd.Timestamp(t_range[0]), pd.Timestamp(t_range[1])
t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0
t1 = t1.tz_localize("UTC") if t1.tzinfo is None else t1
pts = points[(points["timestamp"] >= t0) & (points["timestamp"] <= t1)]
ev = events[(events["t_end"] >= t0) & (events["t_start"] <= t1) & events["event_type"].isin(ev_types)] \
    if len(events) else events
if sel:
    pts = pts[pts["mmsi"].isin(sel)]
    ev = ev[ev["mmsi"].isin(sel) | ev["mmsi_other"].isin(sel)] if len(ev) else ev

# --------------------------------------------------------------------------- cabeçalho
st.title("Monitoramento Marítimo — SAR + AIS")
st.caption("Monitoramento Marítimo Rio Grande · Sentinel-1 (CA-CFAR) integrado a trajetórias AIS")
k = st.columns(6)
k[0].metric("Navios (AIS)", pts["mmsi"].nunique())
k[1].metric("Posições AIS", f"{len(pts):,}".replace(",", "."))
k[2].metric("Eventos", len(ev))
k[3].metric("Detecções SAR", len(dets))
n_dark = int((dets["status"] == "dark_candidate").sum()) if len(dets) else 0
k[4].metric("Sem AIS (dark)", n_dark)
k[5].metric("Lacunas de AIS", int((ev["event_type"] == "ais_gap").sum()) if len(ev) else 0)

tab_map, tab_replay, tab_vessel, tab_events, tab_sar, tab_qa = st.tabs(
    ["🗺️ Mapa", "⏱️ Replay", "🚢 Navio", "⚠️ Eventos", "🛰️ SAR × AIS", "🧹 Qualidade dos dados"])

# --------------------------------------------------------------------------- mapa
with tab_map:
    st.pydeck_chart(deck(base_layers(data, pts, ev, dets, names, show), bbox), height=620)
    leg = " &nbsp; ".join(
        f"<span style='color:rgb{tuple(s['color'])}'>●</span> {s['label']}" for s in EVENT_STYLE.values())
    leg += " &nbsp;|&nbsp; <span style='color:rgb(52,199,89)'>●</span> SAR com AIS " \
           "&nbsp; <span style='color:rgb(255,59,48)'>●</span> SAR sem AIS"
    st.markdown(leg, unsafe_allow_html=True)

# --------------------------------------------------------------------------- replay
with tab_replay:
    st.caption("Reprodução temporal das trajetórias. Arraste o controle para avançar no tempo.")
    base = pts["timestamp"].min()
    total_min = int((pts["timestamp"].max() - base).total_seconds() // 60) if len(pts) else 0
    cur = st.slider("Minutos desde o início da janela", 0, max(total_min, 1), min(total_min, 160), step=5)
    trail = st.select_slider("Rastro", options=[10, 30, 60, 120], value=30, format_func=lambda m: f"{m} min")
    trips = []
    for tid, g in pts.groupby("track_id", sort=False):
        m = int(g["mmsi"].iloc[0])
        trips.append({"path": g[["lon", "lat"]].round(5).values.tolist(),
                      "timestamps": ((g["timestamp"] - base).dt.total_seconds() / 60).round(2).tolist(),
                      "color": vessel_color(m)})
    now = base + pd.Timedelta(minutes=cur)
    last = pts[(pts["timestamp"] <= now) & (pts["timestamp"] >= now - pd.Timedelta(minutes=10))] \
        .sort_values("timestamp").groupby("track_id").tail(1)
    cur_df = pd.DataFrame({"lon": last["lon"], "lat": last["lat"],
                           "color": [vessel_color(m) for m in last["mmsi"]],
                           "tooltip": [f"<b>{names.get(m, m)}</b><br/>{s:.1f} nós · rumo {c:.0f}°"
                                       for m, s, c in zip(last["mmsi"], last["sog_used"].fillna(0),
                                                          last["course_smooth"].fillna(0))]})
    layers = [pdk.Layer("TripsLayer", pd.DataFrame(trips), get_path="path", get_timestamps="timestamps",
                        get_color="color", width_min_pixels=3, trail_length=trail, current_time=cur, opacity=0.9),
              pdk.Layer("ScatterplotLayer", cur_df, get_position=["lon", "lat"], get_fill_color="color",
                        get_radius=300, radius_min_pixels=5, stroked=True, get_line_color=[0, 0, 0], pickable=True)]
    if len(dets) and dets["scene_time"].notna().any():
        st_time = dets["scene_time"].dropna().iloc[0]
        if abs((st_time - now).total_seconds()) <= 15 * 60:
            layers += base_layers(data, pts.iloc[0:0], ev.iloc[0:0], dets, names,
                                  {"tracks": False, "events": False, "detections": True, "ports": False})
            st.info(f"🛰️ Passagem do Sentinel-1 às {fmt_time(st_time)} — detecções SAR exibidas.")
    st.markdown(f"**{fmt_time(now)} UTC** · {len(cur_df)} navios transmitindo")
    st.pydeck_chart(deck(layers, bbox), height=560)

# --------------------------------------------------------------------------- navio
with tab_vessel:
    options = sel or list(labels)
    m = st.selectbox("Navio", options, format_func=labels.get)
    g = points[(points["mmsi"] == m) & (points["timestamp"] >= t0) & (points["timestamp"] <= t1)]
    if g.empty:
        st.info("Sem posições na janela de tempo selecionada.")
    else:
        c = st.columns(4)
        c[0].metric("Posições", len(g))
        c[1].metric("Distância", f"{np.nansum(g['dist_m']) / 1000:.1f} km")
        c[2].metric("Vel. média", f"{g['sog_used'].mean():.1f} nós")
        c[3].metric("Vel. máxima", f"{g['sog_used'].max():.1f} nós")
        left, right = st.columns([3, 2])
        with left:
            vel = g.rename(columns={"sog_used": "SOG (AIS)", "speed_kn": "calculada (posições)"})
            fig = px.line(vel, x="timestamp", y=["SOG (AIS)", "calculada (posições)"],
                          labels={"value": "nós", "timestamp": ""},
                          title="Velocidade: SOG reportada × calculada pelas posições")
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
            st.plotly_chart(fig, width="stretch")
            fig = px.scatter(g, x="timestamp", y="course_smooth", labels={"course_smooth": "rumo (°)", "timestamp": ""},
                             title="Rumo suavizado")
            vev = ev[(ev["mmsi"] == m) & (ev["event_type"] == "turn")] if len(ev) else ev
            for _, e in vev.iterrows():
                fig.add_vrect(x0=e["t_start"], x1=e["t_end"], fillcolor="orange", opacity=0.2, line_width=0)
            fig.update_traces(marker_size=4)
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), yaxis_range=[0, 360])
            st.plotly_chart(fig, width="stretch")
        with right:
            vev = ev[(ev["mmsi"] == m) | (ev["mmsi_other"] == m)] if len(ev) else ev
            layers = base_layers(data, g, vev, dets.iloc[0:0], names,
                                 {"tracks": True, "events": True, "detections": False, "ports": False})
            lon_c, lat_c = (g["lon"].min() + g["lon"].max()) / 2, (g["lat"].min() + g["lat"].max()) / 2
            view = pdk.ViewState(longitude=lon_c, latitude=lat_c, zoom=fit_zoom(g["lon"], g["lat"]))
            d = pdk.Deck(layers=layers, initial_view_state=view,
                         map_provider="carto", map_style="light", tooltip={"html": "{tooltip}"})
            st.pydeck_chart(d, height=340)
            st.markdown("**Eventos do navio**")
            if len(vev):
                st.dataframe(vev[["event_type", "t_start", "duration_min", "description"]], hide_index=True,
                             width="stretch")
            else:
                st.caption("Nenhum evento na janela.")

# --------------------------------------------------------------------------- eventos
with tab_events:
    if ev.empty:
        st.info("Nenhum evento com os filtros atuais.")
    else:
        c1, c2 = st.columns([1, 2])
        with c1:
            counts = ev["event_type"].map(lambda t: EVENT_STYLE[t]["label"]).value_counts().reset_index()
            counts.columns = ["evento", "quantidade"]
            fig = px.bar(counts, x="quantidade", y="evento", orientation="h", title="Eventos por tipo")
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch")
        with c2:
            tl = ev.assign(navio=ev["mmsi"].map(lambda x: names.get(x, str(x))),
                           tipo=ev["event_type"].map(lambda t: EVENT_STYLE[t]["label"]),
                           fim=ev["t_end"].where(ev["t_end"] > ev["t_start"], ev["t_start"] + pd.Timedelta(minutes=3)))
            fig = px.timeline(tl, x_start="t_start", x_end="fim", y="navio", color="tipo", hover_data=["description"],
                              title="Linha do tempo",
                              color_discrete_map={s["label"]: f"rgb{tuple(s['color'])}" for s in EVENT_STYLE.values()})
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
            st.plotly_chart(fig, width="stretch")
        table = ev.drop(columns=["geometry", "details"], errors="ignore").assign(
            navio=ev["mmsi"].map(lambda x: names.get(x, "")))
        st.dataframe(table[["event_id", "event_type", "navio", "mmsi", "mmsi_other", "t_start", "t_end",
                            "duration_min", "zone", "description"]], hide_index=True, width="stretch")
        st.download_button("⬇️ Baixar eventos (CSV)", table.to_csv(index=False).encode("utf-8"),
                           "eventos.csv", "text/csv")
    if len(data.get("cpa", [])):
        st.markdown("**Pontos de maior aproximação (PostGIS · ST_ClosestPointOfApproach)**")
        st.dataframe(data["cpa"], hide_index=True, width="stretch")

# --------------------------------------------------------------------------- SAR × AIS
with tab_sar:
    if dets.empty:
        st.info("Sem detecções SAR. Rode os módulos 01–03.")
    else:
        scene_t = dets["scene_time"].dropna().iloc[0] if "scene_time" in dets else None
        c = st.columns(4)
        c[0].metric("Cena Sentinel-1", fmt_time(scene_t))
        c[1].metric("Detecções", len(dets))
        c[2].metric("Associadas ao AIS", int((dets["status"] == "matched").sum()))
        c[3].metric("Candidatos a dark vessel", n_dark)
        left, right = st.columns([3, 2])
        with left:
            if data.get("quicklook"):
                st.image(data["quicklook"], caption="Cena SAR com detecções CA-CFAR (vermelho) e verdade (verde)",
                         width="stretch")
            else:
                st.pydeck_chart(deck(base_layers(data, pts.iloc[0:0], ev.iloc[0:0], dets, names, show), bbox))
        with right:
            st.markdown("**Candidatos a dark vessel**")
            dark = dets[dets["status"] == "dark_candidate"]
            st.dataframe(pd.DataFrame(dark.drop(columns="geometry"))[["detection_id", "lon", "lat", "length_m",
                                                                       "peak_db"]],
                         hide_index=True, width="stretch")
            st.caption("Detecções sem nenhuma posição AIS compatível no instante da passagem. "
                       "Podem ser navios com AIS desligado, embarcações sem obrigação de AIS, "
                       "plataformas fixas ou falsos alarmes — exigem verificação.")
            if len(data["ais_not_detected"]):
                st.markdown("**AIS sem detecção SAR**")
                st.dataframe(data["ais_not_detected"][["mmsi", "name", "method", "dt_s"]], hide_index=True)
        cols = [c for c in ["detection_id", "status", "mmsi", "name", "ship_type", "match_distance_m", "length_m",
                            "ais_length", "peak_db", "scr_db", "lon", "lat"] if c in dets.columns]
        st.dataframe(pd.DataFrame(dets.drop(columns="geometry"))[cols], hide_index=True, width="stretch")

# --------------------------------------------------------------------------- qualidade
with tab_qa:
    rep = data.get("cleaning_report")
    if rep:
        st.markdown("**Limpeza do AIS**")
        steps = {k: v for k, v in rep.items() if k not in ("input_rows", "output_rows", "vessels", "removed_pct")}
        c = st.columns(3)
        c[0].metric("Mensagens brutas", f"{rep['input_rows']:,}".replace(",", "."))
        c[1].metric("Após limpeza", f"{rep['output_rows']:,}".replace(",", "."))
        c[2].metric("Removidas", f"{rep['removed_pct']}%")
        fig = px.bar(x=list(steps.values()), y=list(steps.keys()), orientation="h",
                     labels={"x": "mensagens", "y": ""}, title="Mensagens removidas/ajustadas por regra")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    eval_ = data.get("evaluation")
    if eval_:
        st.markdown("**Desempenho do detector (contra a verdade sintética)**")
        c = st.columns(4)
        c[0].metric("Precisão", eval_["precision"])
        c[1].metric("Revocação", eval_["recall"])
        c[2].metric("F1", eval_["f1"])
        c[3].metric("Erro médio de posição", f"{eval_['mean_location_error_m']} m")
        if eval_.get("missed_targets"):
            st.caption("Não detectados: " + ", ".join(map(str, eval_["missed_targets"])))
    if not rep and not eval_:
        st.info("Relatórios de qualidade disponíveis apenas na fonte 'Arquivos'.")
