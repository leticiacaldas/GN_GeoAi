"""Limpeza de mensagens AIS.

Cada etapa é contabilizada num relatório (quantas linhas removeu e por quê),
o que deixa o processo auditável — importante para justificar os resultados.

Etapas:
  1. posição inválida (|lat|>90, |lon|>180, 91/181 = "não disponível", 0/0)
  2. MMSI inválido (não tem 9 dígitos ou MID fora de 201–775)
  3. fora da AOI
  4. duplicatas (mesmo MMSI e mesmo timestamp)
  5. valores "não disponível" → NaN (SOG 102.3, COG 360, heading 511)
  6. saltos de GPS: ponto cuja velocidade implícita para o anterior E para o
     próximo ultrapassa `max_speed_kn` (spike isolado)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import bootstrap  # noqa: F401
from geo_utils import MS_TO_KN, epoch_seconds, haversine_m


def valid_mmsi(mmsi: pd.Series) -> pd.Series:
    m = mmsi.astype("float64")
    mid = (m // 1_000_000)
    return m.between(100_000_000, 999_999_999) & mid.between(201, 775)


def _implied_speeds(g: pd.DataFrame):
    lat, lon = g["lat"].to_numpy(), g["lon"].to_numpy()
    t = epoch_seconds(g["timestamp"])
    d = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dt = np.diff(t)
    sp = np.where(dt > 0, d / np.where(dt > 0, dt, 1) * MS_TO_KN, np.inf)
    prev = np.concatenate([[0.0], sp])
    nxt = np.concatenate([sp, [0.0]])
    return prev, nxt


def remove_spikes(df: pd.DataFrame, max_speed_kn: float, max_iter: int = 5) -> tuple[pd.DataFrame, int]:
    keep_parts, removed = [], 0
    for _, g in df.groupby("mmsi", sort=False):
        g = g.sort_values("timestamp")
        for _ in range(max_iter):
            if len(g) < 3:
                break
            prev, nxt = _implied_speeds(g)
            spike = (prev > max_speed_kn) & (nxt > max_speed_kn)
            # extremidades: só um vizinho disponível
            spike[0] = nxt[0] > max_speed_kn and prev[1] <= max_speed_kn if len(g) > 2 else False
            spike[-1] = prev[-1] > max_speed_kn and nxt[-2] <= max_speed_kn if len(g) > 2 else False
            if not spike.any():
                break
            removed += int(spike.sum())
            g = g[~spike]
        keep_parts.append(g)
    return pd.concat(keep_parts) if keep_parts else df.iloc[0:0], removed


def clean_ais(df: pd.DataFrame, bbox=None, max_speed_kn: float = 40.0) -> tuple[pd.DataFrame, dict]:
    report = {"input_rows": int(len(df))}

    bad_pos = (~df["lat"].between(-90, 90)) | (~df["lon"].between(-180, 180)) | \
              ((df["lat"] == 0) & (df["lon"] == 0)) | df["lat"].isna() | df["lon"].isna() | df["timestamp"].isna()
    report["invalid_position_or_time"] = int(bad_pos.sum())
    df = df[~bad_pos]

    bad_mmsi = ~valid_mmsi(df["mmsi"].fillna(0))
    report["invalid_mmsi"] = int(bad_mmsi.sum())
    df = df[~bad_mmsi]

    if bbox is not None:
        lon0, lat0, lon1, lat1 = bbox
        out = ~(df["lon"].between(lon0, lon1) & df["lat"].between(lat0, lat1))
        report["outside_aoi"] = int(out.sum())
        df = df[~out]

    before = len(df)
    df = df.sort_values(["mmsi", "timestamp"]).drop_duplicates(["mmsi", "timestamp"], keep="first")
    report["duplicates"] = before - len(df)

    df = df.copy()
    report["sog_not_available"] = int((df["sog"] >= 102.2).sum())
    df.loc[df["sog"] >= 102.2, "sog"] = np.nan
    df.loc[df["cog"] >= 360, "cog"] = np.nan
    df.loc[df["heading"] >= 360, "heading"] = np.nan

    df, n_spikes = remove_spikes(df, max_speed_kn)
    report["gps_spikes"] = n_spikes

    df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)
    df["mmsi"] = df["mmsi"].astype("int64")
    report["output_rows"] = int(len(df))
    report["vessels"] = int(df["mmsi"].nunique())
    report["removed_pct"] = round(100 * (1 - len(df) / max(report["input_rows"], 1)), 2)
    return df, report
