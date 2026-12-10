"""Camada de acesso a dados do dashboard: arquivos em outputs/ ou PostGIS."""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd


def _utc(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s, utc=True, errors="coerce")
    return s


def _empty_gdf():
    return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")


def _read_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _zones(path):
    return gpd.read_file(path) if path and Path(path).exists() else _empty_gdf()


def load_from_files(outputs: Path, ports_path: Path | None = None, land_path: Path | None = None) -> dict:
    outputs = Path(outputs)
    tr, ais, det = outputs / "04_tracking", outputs / "03_ais", outputs / "02_detection"
    data = {"source": f"arquivos ({outputs})"}
    data["points"] = pd.read_parquet(tr / "track_points.parquet") if (tr / "track_points.parquet").exists() \
        else pd.DataFrame()
    data["trajectories"] = gpd.read_file(tr / "trajectories.gpkg") if (tr / "trajectories.gpkg").exists() \
        else _empty_gdf()
    data["events"] = gpd.read_file(tr / "events.gpkg") if (tr / "events.gpkg").exists() else _empty_gdf()
    if (ais / "sar_detections_matched.gpkg").exists():
        data["detections"] = gpd.read_file(ais / "sar_detections_matched.gpkg")
    elif (det / "sar_detections.gpkg").exists():
        data["detections"] = gpd.read_file(det / "sar_detections.gpkg").assign(status="unmatched")
    else:
        data["detections"] = _empty_gdf()
    data["ais_not_detected"] = pd.read_csv(ais / "ais_not_detected.csv") \
        if (ais / "ais_not_detected.csv").exists() else pd.DataFrame()
    data["cleaning_report"] = _read_json(ais / "cleaning_report.json")
    data["evaluation"] = _read_json(det / "evaluation.json")
    data["quicklook"] = str(det / "detections_quicklook.png") if (det / "detections_quicklook.png").exists() else None
    data["ports"] = _zones(ports_path)
    data["land"] = _zones(land_path)
    data["cpa"] = pd.DataFrame()
    return _normalize(data)


def load_from_postgis(url: str, ports_path: Path | None = None, land_path: Path | None = None) -> dict:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "03_ais_integration"))
    from postgis_io import get_engine, read_layer, read_sql
    eng = get_engine(url)
    data = {"source": "PostGIS"}
    data["points"] = read_sql(eng, "SELECT * FROM track_points").drop(columns=["geometry"], errors="ignore")
    data["trajectories"] = read_layer(eng, "track_segments")
    data["events"] = read_layer(eng, "track_events")
    data["detections"] = read_layer(eng, "sar_detections")
    data["cpa"] = read_sql(eng, "SELECT * FROM v_cpa_pairs ORDER BY dist_cpa_m LIMIT 200")
    data["ais_not_detected"] = pd.DataFrame()
    data["cleaning_report"] = data["evaluation"] = data["quicklook"] = None
    data["ports"] = _zones(ports_path)
    data["land"] = _zones(land_path)
    return _normalize(data)


def _normalize(data: dict) -> dict:
    p = data["points"]
    if len(p):
        p["timestamp"] = _utc(p["timestamp"])
        p["mmsi"] = p["mmsi"].astype("int64")
    ev = data["events"]
    if len(ev):
        for c in ["t_start", "t_end"]:
            ev[c] = _utc(ev[c])
        ev["mmsi"] = ev["mmsi"].astype("int64")
    det = data["detections"]
    if len(det) and "scene_time" in det:
        det["scene_time"] = _utc(det["scene_time"])
    return data
