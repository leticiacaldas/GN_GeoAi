"""Detecção de navios em imagens SAR com CA-CFAR (Cell-Averaging Constant False Alarm Rate).

Para cada pixel, o fundo (clutter marinho) é estimado numa janela de treino em
forma de anel — janela externa `train` menos a janela de guarda `guard`, que
exclui o próprio alvo. O pixel é declarado alvo se

    gamma    : I > mu * T(pfa, ENL)     (limiar exato p/ clutter gama com ENL looks)
    gaussian : I > mu + k(pfa) * sigma  (CFAR de 2 parâmetros, aproximação gaussiana)

As médias do anel são calculadas com filtros de caixa (somas acumuladas), então
o custo independe do tamanho da janela. Pixels mascarados (terra, no-data) não
entram nas estatísticas.

Depois do limiar: fechamento morfológico → componentes conexos → atributos
(centróide ponderado, comprimento/largura por PCA, orientação, pico em dB) →
filtros por tamanho → GeoDataFrame de pontos.
"""
from __future__ import annotations

import numpy as np
import geopandas as gpd
import pandas as pd
from scipy import ndimage
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm
from shapely.geometry import Point


def _box_sum(a: np.ndarray, size: int) -> np.ndarray:
    return ndimage.uniform_filter(a, size=size, mode="constant") * (size * size)


def cfar_threshold_factor(pfa: float, enl: float) -> float:
    """T tal que P(I > T*mu) = pfa para intensidade gama com média mu e forma ENL."""
    return float(gamma_dist.isf(pfa, a=enl, scale=1.0 / enl))


def ca_cfar(img: np.ndarray, valid: np.ndarray | None = None, guard: int = 15, train: int = 41,
            pfa: float = 1e-7, method: str = "gamma", enl: float = 4.4, min_valid_frac: float = 0.5):
    """Retorna (máscara de detecção, média local do clutter, limiar)."""
    if guard % 2 == 0 or train % 2 == 0 or train <= guard:
        raise ValueError("guard e train devem ser ímpares, com train > guard")
    if valid is None:
        valid = np.isfinite(img)
    valid = valid & np.isfinite(img)
    x = np.where(valid, img, 0.0).astype(np.float64)
    w = valid.astype(np.float64)

    n = _box_sum(w, train) - _box_sum(w, guard)
    s1 = _box_sum(x, train) - _box_sum(x, guard)
    n_safe = np.where(n > 0, n, np.nan)
    mu = s1 / n_safe

    if method == "gamma":
        thr = mu * cfar_threshold_factor(pfa, enl)
    elif method == "gaussian":
        s2 = _box_sum(x * x, train) - _box_sum(x * x, guard)
        sigma = np.sqrt(np.maximum(s2 / n_safe - mu**2, 0))
        thr = mu + norm.isf(pfa) * sigma
    else:
        raise ValueError(f"método desconhecido: {method}")

    enough = n >= min_valid_frac * (train**2 - guard**2)
    det = valid & enough & (x > np.nan_to_num(thr, nan=np.inf))
    return det, mu.astype(np.float32), thr.astype(np.float32)


def extract_targets(det: np.ndarray, img: np.ndarray, transform, crs, pixel_m: float,
                    closing_iterations: int = 1, min_pixels: int = 2, max_pixels: int = 1500,
                    min_length_m: float = 15, max_length_m: float = 450,
                    background: np.ndarray | None = None) -> gpd.GeoDataFrame:
    """Agrupa pixels detectados em alvos e calcula atributos geométricos."""
    mask = ndimage.binary_closing(det, iterations=closing_iterations) if closing_iterations else det
    mask &= np.isfinite(img)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return gpd.GeoDataFrame(columns=["detection_id", "geometry"], geometry="geometry", crs=crs)

    objects = ndimage.find_objects(labels)
    rows = []
    for i, sl in enumerate(objects, start=1):
        comp = labels[sl] == i
        npx = int(comp.sum())
        if npx < min_pixels or npx > max_pixels:
            continue
        rr, cc = np.nonzero(comp)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        vals = img[rr, cc].astype(np.float64)
        wts = np.maximum(vals, 1e-12)
        r_c, c_c = np.average(rr, weights=wts), np.average(cc, weights=wts)

        # PCA nas coordenadas (em metros) para comprimento, largura e orientação
        xy = np.column_stack([cc * pixel_m, -rr * pixel_m])
        if npx >= 3:
            cov = np.cov(xy.T, aweights=wts)
            evals, evecs = np.linalg.eigh(cov)
            major = evecs[:, 1]
            length = max(np.sqrt(12 * max(evals[1], 0)), pixel_m)
            width = max(np.sqrt(12 * max(evals[0], 0)), pixel_m)
            orient = (np.degrees(np.arctan2(major[0], major[1])) + 360) % 180
        else:
            length, width, orient = npx * pixel_m, pixel_m, np.nan
        if not (min_length_m <= length <= max_length_m):
            continue

        x = transform.c + (c_c + 0.5) * transform.a + (r_c + 0.5) * transform.b
        y = transform.f + (c_c + 0.5) * transform.d + (r_c + 0.5) * transform.e
        peak = float(vals.max())
        bg = float(background[int(round(r_c)), int(round(c_c))]) if background is not None else np.nan
        rows.append({
            "detection_id": len(rows) + 1,
            "n_pixels": npx,
            "length_m": round(float(length), 1),
            "width_m": round(float(width), 1),
            "orientation_deg": round(float(orient), 1) if np.isfinite(orient) else None,
            "peak_db": round(10 * np.log10(peak), 2),
            "mean_db": round(10 * np.log10(vals.mean()), 2),
            "clutter_db": round(10 * np.log10(bg), 2) if np.isfinite(bg) and bg > 0 else None,
            "scr_db": round(10 * np.log10(peak / bg), 2) if np.isfinite(bg) and bg > 0 else None,
            "row": round(float(r_c), 1), "col": round(float(c_c), 1),
            "geometry": Point(x, y),
        })
    if not rows:
        return gpd.GeoDataFrame(columns=["detection_id", "geometry"], geometry="geometry", crs=crs)
    return gpd.GeoDataFrame(pd.DataFrame(rows), geometry="geometry", crs=crs)


def detect_ships(img: np.ndarray, profile: dict, cfg_det: dict, enl: float = 4.4,
                 valid: np.ndarray | None = None) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    """Atalho: CFAR + extração de alvos. Retorna (detecções em WGS84, máscara binária)."""
    det, mu, _ = ca_cfar(img, valid, cfg_det["guard_window"], cfg_det["train_window"],
                         cfg_det["pfa"], cfg_det.get("method", "gamma"), enl)
    pixel_m = abs(profile["transform"].a)
    gdf = extract_targets(det, img, profile["transform"], profile["crs"], pixel_m,
                          cfg_det.get("closing_iterations", 1), cfg_det["min_pixels"],
                          cfg_det["max_pixels"], cfg_det["min_length_m"], cfg_det["max_length_m"],
                          background=mu)
    if len(gdf):
        gdf = gdf.to_crs("EPSG:4326")
        gdf["lon"], gdf["lat"] = gdf.geometry.x.round(6), gdf.geometry.y.round(6)
    return gdf, det
