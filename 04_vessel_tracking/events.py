"""Detecção de eventos comportamentais a partir das trajetórias.

Eventos:
  turn        mudança de trajetória: variação do rumo suavizado maior que
              `turn_threshold_deg` dentro de `turn_window_min`, com o navio em movimento
  stop        navio parado (velocidade mediana < stop_speed_kn) por ≥ stop_min_duration_min;
              classificado pela zona: porto, fundeadouro ou no mar
  loitering   baixa velocidade (< loiter_speed_kn) por ≥ loiter_min_duration_min dentro de um
              raio ≤ loiter_max_radius_m, fora de zonas portuárias (padrão típico de pesca)
  ais_gap     lacuna de transmissão ≥ gap_event_min no mar (possível desligamento do AIS)
  encounter   dois navios a ≤ encounter_distance_m, ambos lentos, por ≥ encounter_min_duration_min
              fora do porto (possível transbordo ship-to-ship)
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Point

import bootstrap  # noqa: F401
from geo_utils import angle_diff_deg, haversine_m, to_lonlat, to_metric

EVENT_COLUMNS = ["event_id", "event_type", "mmsi", "mmsi_other", "track_id", "t_start", "t_end",
                 "duration_min", "lon", "lat", "zone", "description", "details", "geometry"]


# --------------------------------------------------------------------------- zonas
class Zones:
    def __init__(self, zones: gpd.GeoDataFrame | None):
        self.zones = zones.to_crs("EPSG:4326") if zones is not None and len(zones) else None

    def zone_of(self, lon, lat):
        lon, lat = np.atleast_1d(lon), np.atleast_1d(lat)
        out = np.full(lon.shape, None, dtype=object)
        if self.zones is None:
            return out
        for _, z in self.zones.iterrows():
            inside = shapely.contains_xy(z.geometry, lon, lat)
            out[inside & (out == None)] = z.get("zone_type", "port")  # noqa: E711
        return out


def _runs(mask: np.ndarray):
    """Intervalos [ini, fim] de valores True consecutivos."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def _event(**kw):
    kw.setdefault("mmsi_other", None)
    kw.setdefault("zone", None)
    if "duration_min" not in kw:
        kw["duration_min"] = round((kw["t_end"] - kw["t_start"]).total_seconds() / 60, 1)
    kw["details"] = json.dumps(kw.get("details", {}), default=float)
    kw["geometry"] = Point(kw["lon"], kw["lat"])
    return kw


# --------------------------------------------------------------------------- giros
def detect_turns(points: pd.DataFrame, cfg: dict) -> list[dict]:
    W = cfg["turn_window_min"] * 60
    thr = cfg["turn_threshold_deg"]
    events = []
    for tid, g in points.groupby("track_id", sort=False):
        t = g["t_s"].to_numpy()
        c = g["course_smooth"].to_numpy()
        sog = g["sog_used"].to_numpy()
        j = np.searchsorted(t, t - W, side="left")
        delta = angle_diff_deg(c, c[j])
        delta = np.where(np.isfinite(c) & np.isfinite(c[j]), delta, 0.0)
        moving = (sog >= cfg["turn_min_speed_kn"]) & (sog[j] >= cfg["turn_min_speed_kn"])
        flagged = (np.abs(delta) > thr) & moving
        for a, b in _runs(flagged):
            before, after = c[j[a]], c[b]
            total = float(angle_diff_deg(after, before))
            if abs(total) < thr:
                continue
            k = a + int(np.argmax(np.abs(delta[a:b + 1])))
            mid = int(j[k] + (k - j[k]) // 2)
            side = "boreste" if total > 0 else "bombordo"
            events.append(_event(
                event_type="turn", mmsi=int(g["mmsi"].iloc[0]), track_id=tid,
                t_start=g["timestamp"].iloc[j[a]], t_end=g["timestamp"].iloc[b],
                lon=float(g["lon"].iloc[mid]), lat=float(g["lat"].iloc[mid]),
                description=f"Mudança de rumo de {abs(total):.0f}° para {side} "
                            f"({before:.0f}° → {after:.0f}°)",
                details={"course_before": round(float(before), 1), "course_after": round(float(after), 1),
                         "change_deg": round(total, 1), "speed_kn": round(float(np.nanmean(sog[a:b + 1])), 1)}))
    return events


# --------------------------------------------------------------------------- paradas e loitering
def detect_low_speed(points: pd.DataFrame, cfg: dict, zones: Zones) -> list[dict]:
    events = []
    for tid, g in points.groupby("track_id", sort=False):
        sog = g["sog_used"].to_numpy()
        slow = np.nan_to_num(sog, nan=0.0) < cfg["loiter_speed_kn"]
        for a, b in _runs(slow):
            seg = g.iloc[a:b + 1]
            dur = (seg["t_s"].iloc[-1] - seg["t_s"].iloc[0]) / 60
            lat_c, lon_c = seg["lat"].mean(), seg["lon"].mean()
            radius = float(np.max(haversine_m(lat_c, lon_c, seg["lat"].values, seg["lon"].values)))
            med = float(np.nanmedian(seg["sog_used"]))
            zone = zones.zone_of(lon_c, lat_c)[0]
            base = dict(mmsi=int(g["mmsi"].iloc[0]), track_id=tid, t_start=seg["timestamp"].iloc[0],
                        t_end=seg["timestamp"].iloc[-1], duration_min=round(dur, 1),
                        lon=float(lon_c), lat=float(lat_c), zone=zone)
            if med < cfg["stop_speed_kn"] and dur >= cfg["stop_min_duration_min"]:
                where = {"port": "no porto", "anchorage": "no fundeadouro"}.get(zone, "no mar")
                events.append(_event(event_type="stop", **base,
                                     description=f"Parado por {dur:.0f} min {where}",
                                     details={"median_speed_kn": round(med, 2), "radius_m": round(radius)}))
            elif (dur >= cfg["loiter_min_duration_min"] and radius <= cfg["loiter_max_radius_m"]
                  and zone is None):
                events.append(_event(event_type="loitering", **base,
                                     description=f"Loitering por {dur:.0f} min num raio de {radius:.0f} m "
                                                 f"a {med:.1f} nós",
                                     details={"median_speed_kn": round(med, 2), "radius_m": round(radius)}))
    return events


# --------------------------------------------------------------------------- lacunas de AIS
def detect_ais_gaps(points: pd.DataFrame, cfg: dict, zones: Zones, bbox=None, edge_buffer_deg=0.02) -> list[dict]:
    events = []
    min_gap = cfg["gap_event_min"] * 60
    for mmsi, g in points.sort_values("t_s").groupby("mmsi", sort=False):
        t = g["t_s"].to_numpy()
        dt = np.diff(t)
        for i in np.where(dt >= min_gap)[0]:
            p0, p1 = g.iloc[i], g.iloc[i + 1]
            lons, lats = np.array([p0["lon"], p1["lon"]]), np.array([p0["lat"], p1["lat"]])
            if any(z is not None for z in zones.zone_of(lons, lats)):
                continue
            if bbox is not None:   # entrou/saiu da AOI: não é lacuna, é fora da área
                lon0, lat0, lon1, lat1 = bbox
                near_edge = ((lons - lon0 < edge_buffer_deg) | (lon1 - lons < edge_buffer_deg) |
                             (lats - lat0 < edge_buffer_deg) | (lat1 - lats < edge_buffer_deg))
                if near_edge.any():
                    continue
            dist = float(haversine_m(lats[0], lons[0], lats[1], lons[1]))
            dur = dt[i] / 60
            events.append(_event(
                event_type="ais_gap", mmsi=int(mmsi), track_id=p0["track_id"],
                t_start=p0["timestamp"], t_end=p1["timestamp"], duration_min=round(dur, 1),
                lon=float(lons.mean()), lat=float(lats.mean()),
                description=f"AIS sem transmissão por {dur:.0f} min; deslocou {dist / 1000:.1f} km "
                            f"({dist / dt[i] * 1.94384:.1f} nós implícitos)",
                details={"lon_start": float(lons[0]), "lat_start": float(lats[0]),
                         "lon_end": float(lons[1]), "lat_end": float(lats[1]),
                         "distance_km": round(dist / 1000, 2)}))
    return events


# --------------------------------------------------------------------------- encontros
def resample_tracks(points: pd.DataFrame, step_min: float, metric_crs: str) -> pd.DataFrame:
    step = step_min * 60
    x, y = to_metric(points["lon"].values, points["lat"].values, metric_crs)
    pts = points.assign(x=x, y=y)
    t_min = np.floor(pts["t_s"].min() / step) * step
    frames = []
    for tid, g in pts.groupby("track_id", sort=False):
        t = g["t_s"].to_numpy()
        grid = np.arange(np.ceil((t[0] - t_min) / step) * step + t_min, t[-1] + 1e-6, step)
        if len(grid) == 0:
            continue
        frames.append(pd.DataFrame({
            "track_id": tid, "mmsi": int(g["mmsi"].iloc[0]), "t_s": grid,
            "x": np.interp(grid, t, g["x"]), "y": np.interp(grid, t, g["y"]),
            "sog": np.interp(grid, t, np.nan_to_num(g["sog_used"].to_numpy(), nan=0.0)),
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def detect_encounters(points: pd.DataFrame, cfg: dict, zones: Zones, metric_crs: str) -> list[dict]:
    step = cfg["resample_min"] * 60
    rs = resample_tracks(points, cfg["resample_min"], metric_crs)
    if rs.empty:
        return []
    pair_hits: dict[tuple[int, int], list] = {}
    for t, frame in rs.groupby("t_s"):
        if len(frame) < 2:
            continue
        xy = frame[["x", "y"]].to_numpy()
        for i, j in cKDTree(xy).query_pairs(cfg["encounter_distance_m"]):
            a, b = frame.iloc[i], frame.iloc[j]
            if a["mmsi"] == b["mmsi"]:
                continue
            if max(a["sog"], b["sog"]) > cfg["encounter_max_speed_kn"]:
                continue
            key = tuple(sorted((int(a["mmsi"]), int(b["mmsi"]))))
            d = float(np.hypot(*(xy[i] - xy[j])))
            pair_hits.setdefault(key, []).append((t, d, (xy[i] + xy[j]) / 2))

    events = []
    for (m1, m2), hits in pair_hits.items():
        hits.sort(key=lambda h: h[0])
        times = np.array([h[0] for h in hits])
        breaks = np.where(np.diff(times) > step * 1.5)[0]
        for run in np.split(np.arange(len(hits)), breaks + 1):
            dur = (times[run[-1]] - times[run[0]] + step) / 60
            if dur < cfg["encounter_min_duration_min"]:
                continue
            mid = np.mean([hits[k][2] for k in run], axis=0)
            lon, lat = to_lonlat(mid[0], mid[1], metric_crs)
            lon, lat = float(lon), float(lat)
            if zones.zone_of(lon, lat)[0] is not None:
                continue
            dmin = min(hits[k][1] for k in run)
            events.append(_event(
                event_type="encounter", mmsi=m1, mmsi_other=m2, track_id=None,
                t_start=pd.Timestamp(times[run[0]], unit="s", tz="UTC"),
                t_end=pd.Timestamp(times[run[-1]], unit="s", tz="UTC"), duration_min=round(dur, 1),
                lon=lon, lat=lat,
                description=f"Encontro entre {m1} e {m2} por {dur:.0f} min "
                            f"(distância mínima {dmin:.0f} m) — possível transbordo",
                details={"min_distance_m": round(dmin, 1)}))
    return events


# --------------------------------------------------------------------------- tudo junto
def detect_all_events(points: gpd.GeoDataFrame, cfg_tr: dict, metric_crs: str,
                      zones_gdf: gpd.GeoDataFrame | None = None, bbox=None) -> gpd.GeoDataFrame:
    zones = Zones(zones_gdf)
    ev = (detect_turns(points, cfg_tr) + detect_low_speed(points, cfg_tr, zones) +
          detect_ais_gaps(points, cfg_tr, zones, bbox) + detect_encounters(points, cfg_tr, zones, metric_crs))
    if not ev:
        return gpd.GeoDataFrame(columns=EVENT_COLUMNS, geometry="geometry", crs="EPSG:4326")
    df = pd.DataFrame(ev)
    df["duration_min"] = df["duration_min"].fillna(
        (df["t_end"] - df["t_start"]).dt.total_seconds() / 60).round(1)
    df = df.sort_values("t_start").reset_index(drop=True)
    df["event_id"] = np.arange(1, len(df) + 1)
    df["mmsi_other"] = df["mmsi_other"].astype("Int64")
    return gpd.GeoDataFrame(df[EVENT_COLUMNS], geometry="geometry", crs="EPSG:4326")
