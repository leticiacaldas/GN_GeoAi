"""Associação entre detecções SAR e posições AIS — identificação de "dark vessels".

1. Para cada MMSI, estima a posição no instante exato da cena (t0):
     - interpolação linear entre a última mensagem antes e a primeira depois de t0;
     - se só houver um lado, extrapolação por dead reckoning (SOG/COG);
     - mensagens além de `time_window_min` não são usadas.
   A incerteza cresce com o tempo de extrapolação e com a velocidade do navio.
2. Associação 1-para-1 (algoritmo húngaro) com gate de distância
   `max_distance_m + incerteza`.
3. Resultado:
     - detecção associada      → navio identificado (MMSI, nome, tipo)
     - detecção sem AIS        → candidato a dark vessel
     - AIS sem detecção        → navio pequeno demais, fora da faixa, ou erro de posição
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import bootstrap  # noqa: F401
from geo_utils import KN_TO_MS, to_lonlat, to_metric


def predict_positions(ais: pd.DataFrame, t0: pd.Timestamp, metric_crs: str, window_min: float = 30,
                      uncertainty_kn_factor: float = 0.15) -> pd.DataFrame:
    win = pd.Timedelta(minutes=window_min)
    sub = ais[(ais["timestamp"] >= t0 - win) & (ais["timestamp"] <= t0 + win)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["mmsi", "x", "y", "lon", "lat", "method", "dt_s", "uncertainty_m"])
    sub["x"], sub["y"] = to_metric(sub["lon"].values, sub["lat"].values, metric_crs)
    rows = []
    for mmsi, g in sub.groupby("mmsi"):
        g = g.sort_values("timestamp")
        before, after = g[g["timestamp"] <= t0], g[g["timestamp"] > t0]
        meta = g.iloc[-1]
        if len(before) and len(after):
            b, a = before.iloc[-1], after.iloc[0]
            span = (a["timestamp"] - b["timestamp"]).total_seconds()
            f = (t0 - b["timestamp"]).total_seconds() / span if span > 0 else 0
            x, y = b["x"] + f * (a["x"] - b["x"]), b["y"] + f * (a["y"] - b["y"])
            dt = min((t0 - b["timestamp"]).total_seconds(), (a["timestamp"] - t0).total_seconds())
            method = "interpolation"
            sog = np.nanmean([b["sog"], a["sog"]])
        else:
            p = before.iloc[-1] if len(before) else after.iloc[0]
            dt_signed = (t0 - p["timestamp"]).total_seconds()
            sog = p["sog"] if np.isfinite(p["sog"]) else 0.0
            cog = p["cog"] if np.isfinite(p["cog"]) else 0.0
            dist = sog * KN_TO_MS * dt_signed
            x = p["x"] + dist * np.sin(np.radians(cog))
            y = p["y"] + dist * np.cos(np.radians(cog))
            dt = abs(dt_signed)
            method = "dead_reckoning"
        sog = 0.0 if not np.isfinite(sog) else float(sog)
        unc = 50 + uncertainty_kn_factor * sog * dt * (0.5 if method == "interpolation" else 1.0)
        lon, lat = to_lonlat(x, y, metric_crs)
        rows.append({"mmsi": int(mmsi), "x": float(x), "y": float(y), "lon": float(lon), "lat": float(lat),
                     "method": method, "dt_s": round(dt, 1), "sog": round(sog, 2),
                     "uncertainty_m": round(float(unc), 1), "name": meta.get("name"),
                     "ship_type": meta.get("ship_type"), "ais_length": meta.get("length")})
    return pd.DataFrame(rows)


def match_detections(detections: pd.DataFrame, predicted: pd.DataFrame, metric_crs: str,
                     max_distance_m: float = 600) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retorna (detecções com status e MMSI associado, AIS sem detecção correspondente)."""
    det = detections.copy()
    det["mmsi"] = pd.array([pd.NA] * len(det), dtype="Int64")
    det["match_distance_m"] = np.nan
    det["status"] = "dark_candidate"
    for c in ["name", "ship_type", "ais_length", "match_method"]:
        det[c] = None
    if len(det) == 0 or len(predicted) == 0:
        return det, predicted.assign(detected=False)

    dx, dy = to_metric(det["lon"].values, det["lat"].values, metric_crs)
    d = np.hypot(np.asarray(dx)[:, None] - predicted["x"].values[None, :],
                 np.asarray(dy)[:, None] - predicted["y"].values[None, :])
    gate = max_distance_m + predicted["uncertainty_m"].values[None, :]
    cost = np.where(d <= gate, d, 1e9)
    rows, cols = linear_sum_assignment(cost)
    matched_pred = set()
    for i, j in zip(rows, cols):
        if d[i, j] > gate[0, j]:
            continue
        p = predicted.iloc[j]
        idx = det.index[i]
        det.loc[idx, ["mmsi", "match_distance_m", "status", "name", "ship_type", "ais_length", "match_method"]] = \
            [int(p["mmsi"]), round(float(d[i, j]), 1), "matched", p["name"], p["ship_type"],
             p["ais_length"], p["method"]]
        matched_pred.add(j)
    pred = predicted.copy()
    pred["detected"] = [j in matched_pred for j in range(len(pred))]
    return det, pred[~pred["detected"]]
