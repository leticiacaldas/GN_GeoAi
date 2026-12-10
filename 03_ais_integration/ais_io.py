"""Leitura de AIS em formatos públicos comuns e padronização de colunas.

Formatos suportados (detecção automática pelas colunas):
  - dma            Danish Maritime Authority  ("# Timestamp", "MMSI", "Latitude", ...)
  - marinecadastre NOAA MarineCadastre (EUA)   ("MMSI", "BaseDateTime", "LAT", "LON", ...)
  - generic        já padronizado              ("mmsi", "timestamp", "lat", "lon", ...)

Esquema padronizado de saída:
  mmsi:int64, timestamp:datetime64[UTC], lat, lon, sog, cog, heading,
  nav_status, ship_type, name, length
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

STANDARD_COLUMNS = ["mmsi", "timestamp", "lat", "lon", "sog", "cog", "heading",
                    "nav_status", "ship_type", "name", "length"]

COLUMN_MAPS = {
    "dma": {"# Timestamp": "timestamp", "MMSI": "mmsi", "Latitude": "lat", "Longitude": "lon",
            "SOG": "sog", "COG": "cog", "Heading": "heading", "Navigational status": "nav_status",
            "Ship type": "ship_type", "Name": "name", "Length": "length"},
    "marinecadastre": {"BaseDateTime": "timestamp", "MMSI": "mmsi", "LAT": "lat", "LON": "lon",
                       "SOG": "sog", "COG": "cog", "Heading": "heading", "Status": "nav_status",
                       "VesselType": "ship_type", "VesselName": "name", "Length": "length"},
    "generic": {c: c for c in STANDARD_COLUMNS},
}
TIME_FORMATS = {"dma": "%d/%m/%Y %H:%M:%S", "marinecadastre": None, "generic": None}


def detect_format(columns) -> str:
    cols = set(columns)
    if "# Timestamp" in cols:
        return "dma"
    if "BaseDateTime" in cols:
        return "marinecadastre"
    if {"mmsi", "timestamp", "lat", "lon"} <= cols:
        return "generic"
    raise ValueError(f"Formato AIS não reconhecido. Colunas: {sorted(cols)[:15]}")


def standardize(df: pd.DataFrame, fmt: str = "auto") -> pd.DataFrame:
    fmt = detect_format(df.columns) if fmt == "auto" else fmt
    cmap = {k: v for k, v in COLUMN_MAPS[fmt].items() if k in df.columns}
    out = df[list(cmap)].rename(columns=cmap)
    for c in STANDARD_COLUMNS:
        if c not in out:
            out[c] = pd.NA
    out["timestamp"] = pd.to_datetime(out["timestamp"], format=TIME_FORMATS[fmt], utc=True, errors="coerce")
    for c in ["lat", "lon", "sog", "cog", "heading", "length"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["mmsi"] = pd.to_numeric(out["mmsi"], errors="coerce").astype("Int64")
    return out[STANDARD_COLUMNS]


def read_ais(path: str | Path, fmt: str = "auto", bbox=None, chunksize: int | None = 500_000) -> pd.DataFrame:
    """Lê CSV (ou .zip com um CSV) e padroniza. Com bbox, filtra já na leitura (arquivos grandes)."""
    path = Path(path)
    if path.suffix == ".parquet":
        return standardize(pd.read_parquet(path), fmt)
    chunks = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        std = standardize(chunk, fmt)
        if bbox is not None:
            lon0, lat0, lon1, lat1 = bbox
            # mantém valores inválidos (91/181) para que a limpeza possa contabilizá-los
            inside = std["lon"].between(lon0 - 0.5, lon1 + 0.5) & std["lat"].between(lat0 - 0.5, lat1 + 0.5)
            std = std[inside | (std["lat"] > 90) | (std["lon"] > 180)]
        chunks.append(std)
    return pd.concat(chunks, ignore_index=True)
