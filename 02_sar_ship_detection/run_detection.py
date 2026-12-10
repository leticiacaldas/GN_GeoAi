"""CLI do módulo 02: detecção de navios por CA-CFAR numa cena pré-processada.

    python 02_sar_ship_detection/run_detection.py \
        --scene outputs/01_preprocessing/S1A_..._sigma0_masked.tif \
        [--truth datasets/synthetic/truth_sar_targets.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bootstrap import load_config, resolve  # noqa: E402
from cfar_detector import detect_ships  # noqa: E402
from evaluate import evaluate_detections  # noqa: E402
from s1_preprocess import scene_time, to_db  # noqa: E402


def plot_detections(img, profile, dets, det_mask, path, truth=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    db = to_db(img)
    fig, ax = plt.subplots(figsize=(12, 12 * img.shape[0] / img.shape[1]))
    ax.imshow(db, cmap="gray", vmin=-25, vmax=0)
    if len(dets):
        ax.scatter(dets["col"], dets["row"], s=140, facecolors="none", edgecolors="#ff3b30", linewidths=1.2,
                   label="detecção CFAR")
    if truth is not None and len(truth):
        from geo_utils import to_metric
        t = profile["transform"]
        x, y = to_metric(truth["lon"].values, truth["lat"].values, profile["crs"].to_string())
        cols, rows = (np.asarray(x) - t.c) / t.a, (np.asarray(y) - t.f) / t.e
        ax.scatter(cols, rows, s=12, c="#34c759", marker="+", label="verdade")
    ax.legend(loc="lower left")
    ax.set_title(f"Detecções CA-CFAR: {len(dets)} alvos")
    ax.set_axis_off()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="GeoTIFF de sigma0 linear com terra mascarada (NaN)")
    ap.add_argument("--config")
    ap.add_argument("--truth", help="CSV com lon, lat, length_m (opcional, para avaliação)")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = resolve(args.out or Path(cfg["paths"]["outputs"]) / "02_detection")
    out.mkdir(parents=True, exist_ok=True)

    scene = resolve(args.scene)
    with rasterio.open(scene) as src:
        img = src.read(1).astype(np.float32)
        profile = src.profile.copy()
    t0 = scene_time(scene)

    dets, mask = detect_ships(img, profile, cfg["detection"], enl=cfg["sentinel1"]["enl"])
    dets["scene_time"] = t0
    dets["scene"] = scene.name
    gpkg = out / "sar_detections.gpkg"
    dets.to_file(gpkg, driver="GPKG")
    dets.drop(columns="geometry").to_csv(out / "sar_detections.csv", index=False)

    mprof = profile.copy()
    mprof.update(dtype="uint8", nodata=255)
    with rasterio.open(out / "cfar_mask.tif", "w", **mprof) as dst:
        dst.write(mask.astype(np.uint8), 1)

    truth = pd.read_csv(resolve(args.truth)) if args.truth else None
    plot_detections(img, profile, dets, mask, out / "detections_quicklook.png", truth)
    result = {"scene_time": str(t0), "n_detections": len(dets), "gpkg": str(gpkg)}
    if truth is not None:
        result["evaluation"] = evaluate_detections(dets, truth, cfg["project"]["metric_crs"])
        with open(out / "evaluation.json", "w") as f:
            json.dump(result["evaluation"], f, indent=2)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
