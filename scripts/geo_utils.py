"""Funções geodésicas básicas usadas por todos os módulos (vetorizadas com NumPy)."""
from __future__ import annotations

import numpy as np
from pyproj import Transformer

EARTH_RADIUS_M = 6_371_008.8
MS_TO_KN = 1.0 / 0.514444
KN_TO_MS = 0.514444


def haversine_m(lat1, lon1, lat2, lon2):
    """Distância de grande círculo em metros."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def initial_bearing_deg(lat1, lon1, lat2, lon2):
    """Rumo inicial (0 = norte, sentido horário) de 1 para 2, em graus [0, 360)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def angle_diff_deg(a, b):
    """Diferença angular assinada a - b em (-180, 180]. Positivo = giro horário (boreste)."""
    d = (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0
    return np.where(d == -180.0, 180.0, d)


def circular_mean_deg(angles, weights=None):
    rad = np.radians(np.asarray(angles, dtype=float))
    s = np.average(np.sin(rad), weights=weights)
    c = np.average(np.cos(rad), weights=weights)
    return (np.degrees(np.arctan2(s, c)) + 360.0) % 360.0


def to_metric(lon, lat, metric_crs: str):
    tr = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
    return tr.transform(np.asarray(lon), np.asarray(lat))


def to_lonlat(x, y, metric_crs: str):
    tr = Transformer.from_crs(metric_crs, "EPSG:4326", always_xy=True)
    return tr.transform(np.asarray(x), np.asarray(y))


def epoch_seconds(ts):
    """Segundos desde 1970 para uma Series de datetimes com fuso (independe da resolução ns/us)."""
    import pandas as pd
    s = pd.Series(ts) if not isinstance(ts, pd.Series) else ts
    return (s - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()
