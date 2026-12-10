"""Carga e leitura das camadas do projeto no PostgreSQL/PostGIS.

URL de conexão: config.yaml → database.url, ou variável MARITIME_DB_URL.
Com docker compose: postgresql+psycopg2://maritime:maritime@localhost:5432/maritime
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from sqlalchemy import create_engine, text

SQL_DIR = Path(__file__).resolve().parent / "sql"


def get_engine(url: str):
    return create_engine(url, pool_pre_ping=True)


def run_sql_file(engine, path: Path, **fmt):
    sql = path.read_text(encoding="utf-8")
    if fmt:
        sql = sql.replace("{metric_srid}", str(fmt.get("metric_srid", 4326)))
    with engine.begin() as con:
        con.exec_driver_sql(sql)


def init_db(engine):
    run_sql_file(engine, SQL_DIR / "01_init.sql")


def _to_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    if isinstance(df, gpd.GeoDataFrame):
        return df.to_crs("EPSG:4326")
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")


def load_layers(engine, layers: dict[str, pd.DataFrame], metric_crs: str = "EPSG:32723"):
    """Substitui as tabelas base e recria índices/views. `layers` = {nome_tabela: (Geo)DataFrame}."""
    init_db(engine)
    with engine.begin() as con:
        for v in ["v_track_validity", "v_cpa_pairs", "v_dark_vessels", "v_vessel_summary"]:
            con.execute(text(f"DROP VIEW IF EXISTS {v} CASCADE"))
        con.execute(text("DROP TABLE IF EXISTS tracks_m CASCADE"))
    for name, df in layers.items():
        gdf = _to_gdf(df)
        for c in gdf.columns:  # tipos que o PostgreSQL não aceita diretamente
            if gdf[c].dtype == object and gdf[c].map(lambda v: isinstance(v, (list, dict))).any():
                gdf[c] = gdf[c].astype(str)
        if gdf.geometry.name != "geometry":
            gdf = gdf.rename_geometry("geometry")
        gdf.to_postgis(name, engine, if_exists="replace", index=False)
    srid = int(metric_crs.split(":")[1])
    run_sql_file(engine, SQL_DIR / "02_postprocess.sql", metric_srid=srid)


def read_layer(engine, table: str, geom_col: str = "geometry") -> gpd.GeoDataFrame:
    return gpd.read_postgis(f"SELECT * FROM {table}", engine, geom_col=geom_col)


def read_sql(engine, sql: str) -> pd.DataFrame:
    return pd.read_sql(sql, engine)
