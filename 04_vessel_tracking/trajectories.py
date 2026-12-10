"""Construção de trajetórias a partir de posições AIS e cálculo de cinemática.

Para cada ponto (ordenado por MMSI e tempo):
  dt_s            intervalo para a mensagem anterior
  dist_m          distância geodésica percorrida (haversine)
  speed_kn        velocidade implícita (distância / tempo), em nós
  bearing_deg     rumo calculado entre posições consecutivas
  course_deg      rumo usado nas análises: COG reportado quando disponível e
                  confiável (navio em movimento), senão o rumo calculado
  course_smooth   rumo suavizado por média circular numa janela de tempo
  course_change   variação do rumo suavizado em relação ao ponto anterior
  turn_rate       taxa de giro (graus/min)

Segmentação: uma nova trajetória (segmento) começa quando há uma lacuna maior que
`gap_minutes` ou um salto de posição fisicamente impossível.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

import bootstrap  # noqa: F401
from geo_utils import MS_TO_KN, angle_diff_deg, epoch_seconds, haversine_m, initial_bearing_deg


def _circular_rolling(t_s: np.ndarray, ang_deg: np.ndarray, window_s: float) -> np.ndarray:
    """Média circular centrada numa janela temporal (ignora NaN)."""
    rad = np.radians(ang_deg)
    s = np.where(np.isfinite(rad), np.sin(rad), 0.0)
    c = np.where(np.isfinite(rad), np.cos(rad), 0.0)
    w = np.isfinite(rad).astype(float)
    cs, cc, cw = (np.concatenate([[0], np.cumsum(a)]) for a in (s, c, w))
    lo = np.searchsorted(t_s, t_s - window_s / 2, side="left")
    hi = np.searchsorted(t_s, t_s + window_s / 2, side="right")
    ss, sc, sw = cs[hi] - cs[lo], cc[hi] - cc[lo], cw[hi] - cw[lo]
    out = (np.degrees(np.arctan2(ss, sc)) + 360) % 360
    return np.where(sw > 0, out, np.nan)


def add_kinematics(df: pd.DataFrame, smoothing_min: float = 4.0, min_speed_for_cog: float = 1.0) -> pd.DataFrame:
    df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True).copy()
    df["t_s"] = epoch_seconds(df["timestamp"])
    same = df["mmsi"].eq(df["mmsi"].shift())
    lat0, lon0 = df["lat"].shift(), df["lon"].shift()
    df["dt_s"] = np.where(same, df["t_s"] - df["t_s"].shift(), np.nan)
    df["dist_m"] = np.where(same, haversine_m(lat0, lon0, df["lat"], df["lon"]), np.nan)
    df["speed_kn"] = np.where(df["dt_s"] > 0, df["dist_m"] / df["dt_s"] * MS_TO_KN, np.nan)
    df["bearing_deg"] = np.where(same & (df["dist_m"] > 1), initial_bearing_deg(lat0, lon0, df["lat"], df["lon"]), np.nan)

    sog = df["sog"].where(df["sog"].notna(), df["speed_kn"])
    df["sog_used"] = sog
    use_cog = df["cog"].notna() & (sog >= min_speed_for_cog)
    df["course_deg"] = np.where(use_cog, df["cog"], np.where(sog >= min_speed_for_cog, df["bearing_deg"], np.nan))
    return df


def segment_tracks(df: pd.DataFrame, gap_minutes: float = 30, max_jump_kn: float = 60) -> pd.DataFrame:
    df = df.copy()
    new = (~df["mmsi"].eq(df["mmsi"].shift())) | (df["dt_s"] > gap_minutes * 60) | (df["speed_kn"] > max_jump_kn)
    df["segment"] = new.groupby(df["mmsi"]).cumsum().astype(int)
    df["track_id"] = df["mmsi"].astype(str) + "_" + df["segment"].astype(str).str.zfill(3)
    # o primeiro ponto de cada segmento não tem "anterior" válido
    first = new.to_numpy()
    for c in ["dt_s", "dist_m", "speed_kn", "bearing_deg"]:
        df.loc[first, c] = np.nan
    return df


def smooth_courses(df: pd.DataFrame, smoothing_min: float = 4.0) -> pd.DataFrame:
    df = df.copy()
    df["course_smooth"] = np.nan
    for _, idx in df.groupby("track_id").groups.items():
        g = df.loc[idx]
        df.loc[idx, "course_smooth"] = _circular_rolling(g["t_s"].to_numpy(), g["course_deg"].to_numpy(),
                                                         smoothing_min * 60)
    prev = df.groupby("track_id")["course_smooth"].shift()
    df["course_change"] = angle_diff_deg(df["course_smooth"], prev)
    df.loc[prev.isna() | df["course_smooth"].isna(), "course_change"] = np.nan
    df["turn_rate_deg_min"] = df["course_change"] / (df["dt_s"] / 60)
    return df


def build_points(ais_clean: pd.DataFrame, cfg_tr: dict) -> gpd.GeoDataFrame:
    df = add_kinematics(ais_clean, cfg_tr.get("course_smoothing_min", 4))
    df = segment_tracks(df, cfg_tr["gap_minutes"])
    counts = df.groupby("track_id")["mmsi"].transform("size")
    df = df[counts >= cfg_tr["min_points"]].copy()
    df = smooth_courses(df, cfg_tr.get("course_smoothing_min", 4))
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")


def build_trajectories(points: pd.DataFrame) -> gpd.GeoDataFrame:
    """Uma LineString por segmento, com estatísticas."""
    rows = []
    for tid, g in points.groupby("track_id", sort=False):
        if len(g) < 2:
            continue
        rows.append({
            "track_id": tid,
            "mmsi": int(g["mmsi"].iloc[0]),
            "name": g["name"].dropna().iloc[0] if g["name"].notna().any() else None,
            "ship_type": g["ship_type"].dropna().iloc[0] if g["ship_type"].notna().any() else None,
            "t_start": g["timestamp"].min(),
            "t_end": g["timestamp"].max(),
            "duration_min": round((g["t_s"].max() - g["t_s"].min()) / 60, 1),
            "n_points": len(g),
            "length_km": round(np.nansum(g["dist_m"]) / 1000, 2),
            "mean_speed_kn": round(float(np.nanmean(g["sog_used"])), 2),
            "max_speed_kn": round(float(np.nanmax(g["sog_used"])), 2),
            "geometry": LineString(g[["lon", "lat"]].to_numpy()),
        })
    return gpd.GeoDataFrame(pd.DataFrame(rows), geometry="geometry", crs="EPSG:4326")
