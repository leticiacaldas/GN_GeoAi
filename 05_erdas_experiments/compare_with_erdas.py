"""Compara resultados exportados do ERDAS IMAGINE com o pipeline Python.

Subcomandos:
  raster      imagem filtrada (ex.: speckle suppression do ERDAS) × filtro Python
  mask        máscara binária de alvos (ERDAS Spatial Model) × máscara CFAR Python
  detections  pontos/polígonos de alvos exportados do ERDAS × detecções Python
  demo        roda as métricas comparando dois filtros Python (Lee × média 5x5),
              só para testar o código antes de ter saídas do ERDAS

Exemplos:
  python 05_erdas_experiments/compare_with_erdas.py raster \
      --python outputs/01_preprocessing/..._db_lee.tif --erdas datasets/raw/erdas_lee5.img --db
  python 05_erdas_experiments/compare_with_erdas.py detections \
      --python outputs/02_detection/sar_detections.gpkg --erdas datasets/raw/erdas_targets.shp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bootstrap import load_config, resolve  # noqa: E402
from evaluate import match_points  # noqa: E402
from s1_preprocess import estimate_enl, from_db, to_db  # noqa: E402


def read_on_grid(path, ref_profile) -> np.ndarray:
    """Lê um raster e reamostra para o grid de referência (ERDAS .img é lido pelo GDAL)."""
    with rasterio.open(path) as src:
        if (src.crs == ref_profile["crs"] and src.transform == ref_profile["transform"]
                and src.shape == (ref_profile["height"], ref_profile["width"])):
            arr = src.read(1).astype(np.float32)
            nd = src.nodata
        else:
            arr = np.full((ref_profile["height"], ref_profile["width"]), np.nan, np.float32)
            reproject(rasterio.band(src, 1), arr, dst_transform=ref_profile["transform"],
                      dst_crs=ref_profile["crs"], resampling=Resampling.bilinear, dst_nodata=np.nan)
            nd = None
    if nd is not None:
        arr[arr == nd] = np.nan
    return arr


def edge_preservation(a: np.ndarray, b: np.ndarray) -> float:
    """Correlação entre os gradientes (Sobel) das duas imagens — 1 = bordas idênticas."""
    def grad(x):
        x = np.nan_to_num(x, nan=np.nanmean(x))
        return np.hypot(ndimage.sobel(x, 0), ndimage.sobel(x, 1))
    ga, gb = grad(a), grad(b)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(ga[m], gb[m])[0, 1])


def compare_rasters(a: np.ndarray, b: np.ndarray, in_db: bool) -> dict:
    """a = Python (referência), b = ERDAS. Se in_db, os arrays estão em dB."""
    m = np.isfinite(a) & np.isfinite(b)
    a_db, b_db = (a, b) if in_db else (to_db(a), to_db(b))
    a_lin, b_lin = (from_db(a), from_db(b)) if in_db else (a, b)
    diff = (b_db - a_db)[m]
    return {
        "valid_pixels": int(m.sum()),
        "bias_db": round(float(diff.mean()), 3),
        "rmse_db": round(float(np.sqrt((diff**2).mean())), 3),
        "pearson_r": round(float(np.corrcoef(a_db[m], b_db[m])[0, 1]), 4),
        "enl_python": round(estimate_enl(np.where(m, a_lin, np.nan), m), 2),
        "enl_erdas": round(estimate_enl(np.where(m, b_lin, np.nan), m), 2),
        "edge_preservation_r": round(edge_preservation(a_db, b_db), 4),
    }


def compare_masks(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = a.astype(bool), b.astype(bool)
    inter, union = (a & b).sum(), (a | b).sum()
    la, na = ndimage.label(a)
    lb, nb = ndimage.label(b)
    return {"iou": round(float(inter / union), 4) if union else 1.0,
            "pixels_python": int(a.sum()), "pixels_erdas": int(b.sum()),
            "objects_python": int(na), "objects_erdas": int(nb)}


def compare_detections(py: gpd.GeoDataFrame, erdas: gpd.GeoDataFrame, metric_crs: str, max_dist_m=150) -> dict:
    def pts(g):
        g = g.to_crs("EPSG:4326")
        c = g.geometry.centroid if not (g.geom_type == "Point").all() else g.geometry
        return np.column_stack([c.x, c.y])
    pairs = match_points(pts(py), pts(erdas), max_dist_m, metric_crs)
    n_py, n_er, n = len(py), len(erdas), len(pairs)
    return {"python": n_py, "erdas": n_er, "agreement": n, "only_python": n_py - n, "only_erdas": n_er - n,
            "agreement_f1": round(2 * n / (n_py + n_er), 3) if n_py + n_er else 1.0,
            "mean_offset_m": round(float(np.mean([p[2] for p in pairs])), 1) if pairs else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["raster", "mask", "detections", "demo"])
    ap.add_argument("--python", help="saída do pipeline Python (referência)")
    ap.add_argument("--erdas", help="saída exportada do ERDAS (.img, .tif, .shp, .gpkg)")
    ap.add_argument("--db", action="store_true", help="rasters estão em dB")
    ap.add_argument("--config")
    ap.add_argument("--out", help="JSON de resultado (padrão: outputs/05_erdas/<modo>.json)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.mode == "demo":
        pre = resolve(cfg["paths"]["outputs"]) / "01_preprocessing"
        src = next(pre.glob("*_sigma0_masked.tif"), None)
        if src is None:
            sys.exit("Rode o módulo 01 primeiro (scripts/run_pipeline.py --synthetic).")
        from s1_preprocess import lee_filter
        with rasterio.open(src) as s:
            img = s.read(1)
        valid = np.isfinite(img)
        box = ndimage.uniform_filter(np.nan_to_num(img), 5) / np.maximum(ndimage.uniform_filter(valid * 1.0, 5), 1e-9)
        box[~valid] = np.nan
        result = {"note": "DEMO: Lee 5x5 (Python) × média 5x5 (Python) — não envolve ERDAS",
                  **compare_rasters(lee_filter(img, 5, cfg["sentinel1"]["enl"]), box, in_db=False)}
    elif args.mode == "raster":
        with rasterio.open(resolve(args.python)) as s:
            a, prof = s.read(1).astype(np.float32), s.profile
        result = compare_rasters(a, read_on_grid(resolve(args.erdas), prof), args.db)
    elif args.mode == "mask":
        with rasterio.open(resolve(args.python)) as s:
            a, prof = s.read(1), s.profile
        b = read_on_grid(resolve(args.erdas), prof)
        result = compare_masks(np.nan_to_num(a) > 0, np.nan_to_num(b) > 0)
    else:
        result = compare_detections(gpd.read_file(resolve(args.python)), gpd.read_file(resolve(args.erdas)),
                                    cfg["project"]["metric_crs"])

    out = resolve(args.out or Path(cfg["paths"]["outputs"]) / "05_erdas" / f"{args.mode}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
