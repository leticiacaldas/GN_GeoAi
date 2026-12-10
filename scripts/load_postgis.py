"""Carrega as saídas do pipeline (outputs/) no PostGIS e mostra consultas de exemplo.

    docker compose up -d db
    python scripts/load_postgis.py
"""
from __future__ import annotations

import argparse
import json

import geopandas as gpd
import pandas as pd

import bootstrap  # noqa: F401
from bootstrap import load_config, resolve
from postgis_io import get_engine, load_layers, read_sql


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = resolve(cfg["paths"]["outputs"])
    engine = get_engine(cfg["database"]["url"])

    ais = pd.read_parquet(out / "03_ais" / "ais_clean.parquet")
    points = pd.read_parquet(out / "04_tracking" / "track_points.parquet")
    det_path = out / "03_ais" / "sar_detections_matched.gpkg"
    layers = {
        "ais_positions": ais,
        "track_points": points.drop(columns=["t_s"], errors="ignore"),
        "track_segments": gpd.read_file(out / "04_tracking" / "trajectories.gpkg"),
        "track_events": gpd.read_file(out / "04_tracking" / "events.gpkg"),
    }
    if det_path.exists():
        layers["sar_detections"] = gpd.read_file(det_path)
    load_layers(engine, layers, cfg["project"]["metric_crs"])

    checks = {
        "tabelas": {t: int(read_sql(engine, f"SELECT COUNT(*) n FROM {t}")["n"][0])
                    for t in list(layers) + ["tracks_m"]},
        "trajetorias_validas": int(read_sql(engine, "SELECT COUNT(*) n FROM v_track_validity "
                                                    "WHERE is_valid_trajectory")["n"][0]),
        "cpa_mais_proximos": read_sql(engine, "SELECT mmsi_a, mmsi_b, t_cpa, dist_cpa_m FROM v_cpa_pairs "
                                              "ORDER BY dist_cpa_m LIMIT 3").to_dict("records"),
    }
    print(json.dumps(checks, indent=2, default=str, ensure_ascii=False))
    return checks


if __name__ == "__main__":
    main()
