"""Pré-processamento de cenas Sentinel-1 (GRD) para detecção de navios.

Entrada esperada: GeoTIFF com sigma0 em escala linear, já calibrado e com correção
de terreno (saída do SNAP — veja snap/snap_gpt_preprocess.sh — ou a cena sintética).

Etapas implementadas aqui (em Python puro, sem SNAP):
  1. reprojeção para um CRS métrico e recorte na AOI (rasterio.warp)
  2. máscara de terra a partir de polígonos de linha de costa, com buffer
  3. filtro de speckle Lee (para visualização/análise; o CFAR usa a imagem sem filtro)
  4. conversão para dB e quicklook PNG
  5. estimativa do ENL (número equivalente de looks) numa área homogênea de mar
"""
from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter

TIME_RE = re.compile(r"(\d{8}T\d{6})")


# --------------------------------------------------------------------------- metadados
def scene_time(path: str | Path) -> pd.Timestamp:
    """Horário de aquisição: tag ACQUISITION_TIME ou o 1º carimbo AAAAMMDDTHHMMSS do nome."""
    with rasterio.open(path) as src:
        tag = src.tags().get("ACQUISITION_TIME")
    if tag:
        return pd.Timestamp(tag).tz_convert("UTC")
    m = TIME_RE.search(Path(path).name)
    if not m:
        raise ValueError(f"Não foi possível inferir o horário da cena a partir de {path}")
    return pd.Timestamp(pd.to_datetime(m.group(1), format="%Y%m%dT%H%M%S"), tz="UTC")


# --------------------------------------------------------------------------- radiometria
def to_db(x: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(x, floor))


def from_db(x_db: np.ndarray) -> np.ndarray:
    return 10.0 ** (x_db / 10.0)


def lee_filter(img: np.ndarray, size: int = 5, enl: float = 4.4) -> np.ndarray:
    """Filtro de Lee clássico para speckle multiplicativo.

    Pixels NaN (terra mascarada/no-data) são ignorados nas médias locais.
    """
    valid = np.isfinite(img)
    x = np.where(valid, img, 0.0).astype(np.float64)
    w = uniform_filter(valid.astype(np.float64), size)
    w = np.where(w > 0, w, np.nan)
    mean = uniform_filter(x, size) / w
    mean_sq = uniform_filter(x * x, size) / w
    var = np.maximum(mean_sq - mean**2, 0)
    cu2 = 1.0 / enl                                  # variância normalizada do speckle
    var_x = np.maximum((var - mean**2 * cu2) / (1 + cu2), 0)
    k = np.divide(var_x, var, out=np.zeros_like(var), where=var > 0)
    out = mean + k * (x - mean)
    return np.where(valid, out, np.nan).astype(np.float32)


def estimate_enl(img: np.ndarray, mask: np.ndarray | None = None, block: int = 32) -> float:
    """ENL = média² / variância, mediana sobre blocos homogêneos (só mar)."""
    vals = []
    h, w = img.shape
    for r in range(0, h - block, block):
        for c in range(0, w - block, block):
            b = img[r:r + block, c:c + block]
            if mask is not None and not mask[r:r + block, c:c + block].all():
                continue
            b = b[np.isfinite(b)]
            if b.size < block * block * 0.9:
                continue
            vals.append(b.mean() ** 2 / b.var())
    if not vals:
        return float("nan")
    vals = np.array(vals)
    # descarta blocos com navios/heterogeneidade (ENL muito baixo)
    return float(np.median(vals[vals > np.percentile(vals, 25)]))


# --------------------------------------------------------------------------- geometria
def warp_to_metric(src_path, dst_path, metric_crs: str, bbox_lonlat, pixel_m: float) -> Path:
    """Reprojeta para o CRS métrico e recorta na AOI. Se já estiver no CRS, só recorta."""
    with rasterio.open(src_path) as src:
        bounds = transform_bounds("EPSG:4326", metric_crs, *bbox_lonlat)
        if src.crs and src.crs.to_string() == metric_crs:
            win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            data = src.read(1, window=win).astype(np.float32)
            transform = src.window_transform(win)
            h, w = data.shape
        else:
            transform, w, h = calculate_default_transform(
                src.crs, metric_crs, src.width, src.height, *src.bounds, resolution=pixel_m)
            data = np.full((h, w), np.nan, np.float32)
            reproject(rasterio.band(src, 1), data, dst_transform=transform, dst_crs=metric_crs,
                      resampling=Resampling.bilinear, dst_nodata=np.nan)
            # recorte na AOI
            win = from_bounds(*bounds, transform=transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, w, h))
            r0, c0 = int(win.row_off), int(win.col_off)
            data = data[r0:r0 + int(win.height), c0:c0 + int(win.width)]
            transform = rasterio.windows.transform(win, transform)
            h, w = data.shape
        tags = src.tags()
    profile = {"driver": "GTiff", "dtype": "float32", "width": w, "height": h, "count": 1,
               "crs": metric_crs, "transform": transform, "nodata": np.nan,
               "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256}
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(data, 1)
        dst.update_tags(**tags)
    return Path(dst_path)


def land_mask(land_path, profile: dict, buffer_m: float = 0.0) -> np.ndarray:
    """Máscara booleana (True = terra) rasterizada no grid da cena."""
    land = gpd.read_file(land_path).to_crs(profile["crs"])
    geoms = land.geometry.buffer(buffer_m) if buffer_m else land.geometry
    m = rasterize([(g, 1) for g in geoms if g is not None and not g.is_empty],
                  out_shape=(profile["height"], profile["width"]),
                  transform=profile["transform"], dtype="uint8")
    return m.astype(bool)


# --------------------------------------------------------------------------- pipeline
def preprocess_scene(scene_path, out_dir, cfg: dict, land_path=None) -> dict:
    """Executa o pré-processamento completo e devolve os caminhos gerados."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s1 = cfg["sentinel1"]
    stem = Path(scene_path).stem.removesuffix("_sigma0")
    t0 = scene_time(scene_path)

    clipped = warp_to_metric(scene_path, out_dir / f"{stem}_aoi.tif", cfg["project"]["metric_crs"],
                             cfg["aoi"]["bbox"], s1["pixel_size_m"])
    with rasterio.open(clipped) as src:
        sigma0 = src.read(1).astype(np.float32)
        profile = src.profile.copy()

    land = land_mask(land_path, profile, s1["land_buffer_m"]) if land_path else np.zeros(sigma0.shape, bool)
    sigma0_masked = np.where(land | ~np.isfinite(sigma0), np.nan, sigma0).astype(np.float32)

    filtered = lee_filter(sigma0_masked, s1["speckle_window"], s1["enl"]) \
        if s1.get("speckle_filter", "lee") == "lee" else sigma0_masked
    db = to_db(filtered).astype(np.float32)
    db[~np.isfinite(filtered)] = np.nan

    enl_est = estimate_enl(sigma0_masked, mask=np.isfinite(sigma0_masked))

    paths = {
        "sigma0_masked": out_dir / f"{stem}_sigma0_masked.tif",
        "sigma0_db_filtered": out_dir / f"{stem}_db_{s1.get('speckle_filter', 'lee')}.tif",
        "land_mask": out_dir / f"{stem}_landmask.tif",
        "quicklook": out_dir / f"{stem}_quicklook.png",
    }
    for key, arr, dtype in [("sigma0_masked", sigma0_masked, "float32"),
                            ("sigma0_db_filtered", db, "float32"),
                            ("land_mask", land.astype(np.uint8), "uint8")]:
        prof = profile.copy()
        prof.update(dtype=dtype, nodata=(np.nan if dtype == "float32" else 255))
        with rasterio.open(paths[key], "w", **prof) as dst:
            dst.write(arr, 1)
            dst.update_tags(ACQUISITION_TIME=t0.isoformat())
    save_quicklook(db, paths["quicklook"])
    return {"scene_time": t0, "enl_estimate": enl_est, "shape": sigma0.shape,
            "land_fraction": float(land.mean()), **{k: str(v) for k, v in paths.items()}}


def save_quicklook(db: np.ndarray, path, vmin=-25, vmax=0, max_px=1600):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    step = max(1, int(np.ceil(max(db.shape) / max_px)))
    fig, ax = plt.subplots(figsize=(10, 10 * db.shape[0] / db.shape[1]))
    ax.imshow(db[::step, ::step], cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_axis_off()
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
