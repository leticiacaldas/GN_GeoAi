"""CLI do módulo 03: lê e limpa AIS e associa às detecções SAR.

    python 03_ais_integration/run_ais_integration.py \
        --ais datasets/synthetic/ais_dma_format.csv \
        --detections outputs/02_detection/sar_detections.gpkg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bootstrap import load_config, resolve  # noqa: E402
from ais_cleaning import clean_ais  # noqa: E402
from ais_io import read_ais  # noqa: E402
from ais_sar_matching import match_detections, predict_positions  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ais", required=True)
    ap.add_argument("--detections", help="GPKG de detecções SAR (módulo 02)")
    ap.add_argument("--config")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = resolve(args.out or Path(cfg["paths"]["outputs"]) / "03_ais")
    out.mkdir(parents=True, exist_ok=True)
    crs = cfg["project"]["metric_crs"]

    raw = read_ais(resolve(args.ais), bbox=cfg["aoi"]["bbox"])
    ais, report = clean_ais(raw, bbox=cfg["aoi"]["bbox"], max_speed_kn=cfg["ais"]["max_speed_kn"])
    ais.to_parquet(out / "ais_clean.parquet", index=False)
    with open(out / "cleaning_report.json", "w") as f:
        json.dump(report, f, indent=2)
    result = {"cleaning": report}

    if args.detections:
        det = gpd.read_file(resolve(args.detections))
        t0 = pd.Timestamp(det["scene_time"].iloc[0])
        t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
        m = cfg["matching"]
        pred = predict_positions(ais, t0, crs, m["time_window_min"], m["uncertainty_kn_factor"])
        matched, ais_missed = match_detections(det, pred, crs, m["max_distance_m"])
        matched.to_file(out / "sar_detections_matched.gpkg", driver="GPKG")
        pred.to_csv(out / "ais_predicted_at_scene.csv", index=False)
        ais_missed.to_csv(out / "ais_not_detected.csv", index=False)
        result["matching"] = {
            "scene_time": str(t0),
            "detections": int(len(matched)),
            "matched": int((matched["status"] == "matched").sum()),
            "dark_candidates": int((matched["status"] == "dark_candidate").sum()),
            "ais_vessels_at_scene_time": int(len(pred)),
            "ais_not_detected": ais_missed["mmsi"].tolist(),
            "mean_match_distance_m": round(float(matched["match_distance_m"].mean()), 1),
        }
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return result


if __name__ == "__main__":
    main()
