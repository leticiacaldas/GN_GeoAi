"""CLI do módulo 04: trajetórias, cinemática e eventos a partir do AIS limpo.

    python 04_vessel_tracking/run_tracking.py --ais outputs/03_ais/ais_clean.parquet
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
from events import detect_all_events  # noqa: E402
from trajectories import build_points, build_trajectories  # noqa: E402


def run(ais: pd.DataFrame, cfg: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tr = cfg["tracking"]
    points = build_points(ais, tr)
    trajs = build_trajectories(points)
    zones_path = resolve(cfg["paths"]["port_polygons"])
    zones = gpd.read_file(zones_path) if zones_path.exists() else None
    events = detect_all_events(points, tr, cfg["project"]["metric_crs"], zones, cfg["aoi"]["bbox"])

    points.drop(columns="geometry").to_parquet(out / "track_points.parquet", index=False)
    trajs.to_file(out / "trajectories.gpkg", driver="GPKG")
    events.to_file(out / "events.gpkg", driver="GPKG")
    events.drop(columns="geometry").to_csv(out / "events.csv", index=False)
    return {
        "points": int(len(points)), "vessels": int(points["mmsi"].nunique()),
        "trajectories": int(len(trajs)),
        "events": events["event_type"].value_counts().to_dict(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ais", required=True, help="AIS limpo (parquet do módulo 03)")
    ap.add_argument("--config")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = resolve(args.out or Path(cfg["paths"]["outputs"]) / "04_tracking")
    summary = run(pd.read_parquet(resolve(args.ais)), cfg, out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
