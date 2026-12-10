"""Avaliação das detecções contra uma verdade de campo (alvos conhecidos).

Associação 1-para-1 pelo algoritmo húngaro com distância máxima (gate).
Métricas: TP, FP, FN, precisão, revocação, F1 e erro de posição/comprimento.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import bootstrap  # noqa: F401
from geo_utils import to_metric


def match_points(a_lonlat: np.ndarray, b_lonlat: np.ndarray, max_dist_m: float, metric_crs: str):
    """Retorna lista de pares (i, j, distância) entre conjuntos A e B."""
    if len(a_lonlat) == 0 or len(b_lonlat) == 0:
        return []
    ax, ay = to_metric(a_lonlat[:, 0], a_lonlat[:, 1], metric_crs)
    bx, by = to_metric(b_lonlat[:, 0], b_lonlat[:, 1], metric_crs)
    d = np.hypot(np.asarray(ax)[:, None] - np.asarray(bx)[None, :], np.asarray(ay)[:, None] - np.asarray(by)[None, :])
    cost = np.where(d <= max_dist_m, d, 1e9)
    r, c = linear_sum_assignment(cost)
    return [(i, j, float(d[i, j])) for i, j in zip(r, c) if d[i, j] <= max_dist_m]


def evaluate_detections(detections: pd.DataFrame, truth: pd.DataFrame, metric_crs: str,
                        max_dist_m: float = 150) -> dict:
    pairs = match_points(detections[["lon", "lat"]].to_numpy(), truth[["lon", "lat"]].to_numpy(),
                         max_dist_m, metric_crs)
    tp = len(pairs)
    fp = len(detections) - tp
    fn = len(truth) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    loc_err = [p[2] for p in pairs]
    len_err = [detections.iloc[i]["length_m"] - truth.iloc[j]["length_m"] for i, j, _ in pairs]
    matched_truth = {j for _, j, _ in pairs}
    missed = truth.iloc[[j for j in range(len(truth)) if j not in matched_truth]]
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
        "mean_location_error_m": round(float(np.mean(loc_err)), 1) if loc_err else None,
        "mean_length_error_m": round(float(np.mean(len_err)), 1) if len_err else None,
        "missed_targets": missed["name"].tolist() if "name" in missed else missed.index.tolist(),
    }
