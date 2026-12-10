"""Gera um conjunto de dados sintético e reprodutível para testar o pipeline inteiro.

Saídas (em datasets/synthetic/):
  - S1A_IW_GRDH_SYNTH_20260315T084300_VV_sigma0.tif  cena SAR (sigma0 linear, UTM 23S)
  - ais_dma_format.csv          mensagens AIS no formato da Danish Maritime Authority (com ruído)
  - land.geojson / ports.geojson  máscara de terra e zonas portuárias
  - truth_sar_targets.csv       posição verdadeira de cada navio no instante da cena
  - truth_vessels.csv           descrição dos navios e dos comportamentos simulados

Cenários incluídos (para que cada módulo tenha algo a detectar):
  * navios em trânsito retilíneo
  * navios com mudança brusca e gradual de rumo
  * pesqueiro em loitering (baixa velocidade numa área pequena)
  * encontro entre dois navios parados lado a lado (possível transbordo)
  * navio que desliga o AIS durante a passagem do satélite
  * navios fundeados
  * "dark vessels": aparecem no SAR mas nunca transmitem AIS
  * ruído típico de AIS: duplicatas, saltos de GPS, MMSI inválido, lat=91, SOG=102.3

Uso:
    python scripts/generate_synthetic_data.py [--seed 42] [--out datasets/synthetic]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point, Polygon, box, mapping

import bootstrap  # noqa: F401  (configura sys.path)
from bootstrap import load_config, resolve
from geo_utils import KN_TO_MS, to_lonlat, to_metric

T_START = pd.Timestamp("2026-03-15 06:00:00", tz="UTC")
T_END = pd.Timestamp("2026-03-15 12:00:00", tz="UTC")
T0 = pd.Timestamp("2026-03-15 08:43:00", tz="UTC")  # instante da cena SAR


# --------------------------------------------------------------------------- geografia
def coast_lat(lon):
    """Linha de costa sintética para a região de Rio Grande/RS."""
    lon_arr = np.asarray(lon)
    return -32.06 + 0.018 * np.sin((lon_arr + 52.10) / 0.5 * 3 * np.pi)


def make_land(bbox) -> Polygon:
    lons = np.linspace(bbox[0] - 0.15, bbox[2] + 0.15, 200)
    coast = list(zip(lons, coast_lat(lons)))
    poly = Polygon(coast + [(bbox[2] + 0.15, -31.75), (bbox[0] - 0.15, -31.75)])
    island = Point(-52.12, -32.10).buffer(0.012, 32)
    return poly.union(island)


def make_ports() -> list[dict]:
    return [
        {"name": "Porto de Rio Grande (canal)", "zone_type": "port",
         "geometry": box(-52.15, -32.13, -51.98, -32.02)},
        {"name": "Fundeadouro de Rio Grande", "zone_type": "anchorage",
         "geometry": box(-52.18, -32.20, -52.02, -32.12)},
    ]


# --------------------------------------------------------------------------- navios
@dataclass
class Vessel:
    mmsi: int | None
    name: str
    ship_type: str
    length: float
    behaviour: str
    # trajetória: função t(s desde T_START) -> (x, y, sog_kn, cog)
    xy0: tuple[float, float] = (0.0, 0.0)
    t_start_min: float = 0.0
    legs: list[tuple[float, float, float]] = field(default_factory=list)  # (min, kn, curso)
    report_s: float = 60.0
    ais_off: list[tuple[float, float]] = field(default_factory=list)       # minutos desde T_START
    nav_status: str = "Under way using engine"
    rcs: float = 3.0

    def state_at(self, t_min: float):
        """Posição (x, y), velocidade e curso no instante t (minutos desde T_START)."""
        x, y = self.xy0
        if t_min < self.t_start_min:
            return None
        tau = t_min - self.t_start_min
        for dur, kn, course in self.legs:
            step = min(tau, dur)
            v = kn * KN_TO_MS * step * 60
            x += v * np.sin(np.radians(course))
            y += v * np.cos(np.radians(course))
            tau -= step
            if tau <= 0:
                return x, y, kn, course
        # depois da última perna o navio permanece parado
        return x, y, 0.0, self.legs[-1][2] if self.legs else 0.0


def straight_vessel(mmsi, name, ship_type, length, xy_t0, kn, course, **kw) -> Vessel:
    """Navio retilíneo definido pela posição em T0 (facilita garantir que está na cena)."""
    t0_min = (T0 - T_START).total_seconds() / 60
    total = (T_END - T_START).total_seconds() / 60
    back = kn * KN_TO_MS * t0_min * 60
    x0 = xy_t0[0] - back * np.sin(np.radians(course))
    y0 = xy_t0[1] - back * np.cos(np.radians(course))
    return Vessel(mmsi, name, ship_type, length, kw.pop("behaviour", "transit"),
                  xy0=(x0, y0), legs=[(total, kn, course)], **kw)


def gradual_turn(c_from, c_to, rate_deg_min, kn):
    diff = (c_to - c_from + 180) % 360 - 180
    n = max(1, int(abs(diff) / rate_deg_min))
    return [(1.0, kn, (c_from + diff * (i + 1) / n) % 360) for i in range(n)]


def start_before(xy_arrival, course, kn, minutes):
    d = kn * KN_TO_MS * minutes * 60
    return (xy_arrival[0] - d * np.sin(np.radians(course)),
            xy_arrival[1] - d * np.cos(np.radians(course)))


def build_fleet(crs: str, rng: np.random.Generator, land: Polygon) -> list[Vessel]:
    def xy(lon, lat):
        x, y = to_metric(lon, lat, crs)
        return float(x), float(y)

    fleet: list[Vessel] = []

    # --- mudanças de rumo -------------------------------------------------------
    fleet.append(Vessel(710000101, "SANTA LUZIA", "Cargo", 180, "turns",
                        xy0=xy(-52.28, -32.18), t_start_min=0,
                        legs=[(90, 10, 70), (60, 10, 160), (210, 10, 70)], rcs=6))
    fleet.append(Vessel(710000102, "MAR AZUL", "Tanker", 230, "gradual_turn",
                        xy0=xy(-51.92, -32.02), t_start_min=20,
                        legs=[(100, 12, 255)] + gradual_turn(255, 195, 4, 12) + [(200, 12, 195)], rcs=8))

    # --- loitering (pesqueiro em "caixa") ------------------------------------
    box_legs = []
    for _ in range(9):
        box_legs += [(9, 2.5, 0), (9, 2.5, 90), (9, 2.5, 180), (9, 2.5, 270)]
    fleet.append(Vessel(710000201, "PESQUEIRO ESTRELA", "Fishing", 32, "loitering",
                        xy0=xy(-52.28, -32.14), t_start_min=0, legs=box_legs,
                        report_s=120, nav_status="Engaged in fishing", rcs=2.5))

    # --- encontro (dois navios parados lado a lado) -------------------------
    m = xy(-52.30, -32.18)
    m_b = (m[0] + 150, m[1] + 40)
    a0 = start_before(m, 110, 10, 60)
    b0 = start_before(m_b, 250, 9, 80)
    fleet.append(Vessel(710000301, "ATLANTICO I", "Tanker", 120, "encounter",
                        xy0=a0, t_start_min=40,
                        legs=[(60, 10, 110), (55, 0.3, 110), (200, 11, 200)], rcs=5))
    fleet.append(Vessel(710000302, "NORDIC SUPPLY", "Cargo", 95, "encounter",
                        xy0=b0, t_start_min=25,
                        legs=[(80, 9, 250), (50, 0.3, 110), (200, 12, 80)], rcs=4))

    # --- navio que desliga o AIS durante a passagem do satélite -------------
    fleet.append(straight_vessel(710000401, "SILENT STAR", "Cargo", 140, xy(-52.08, -32.15), 11, 280,
                                 behaviour="ais_gap", ais_off=[(110, 220)], rcs=5))

    # --- fundeados --------------------------------------------------------------
    for i, (lon, lat) in enumerate([(-52.12, -32.08), (-52.10, -32.095), (-52.08, -32.075)]):
        fleet.append(Vessel(710000501 + i, f"FUNDEADO {i + 1}", "Cargo", 190 + 15 * i, "anchored",
                            xy0=xy(lon, lat), legs=[(360, 0.0, rng.uniform(0, 360))],
                            report_s=180, nav_status="At anchor", rcs=6))

    # --- chegada ao fundeadouro ---------------------------------------------
    fleet.append(Vessel(710000601, "RIO GRANDE", "Cargo", 160, "arrival",
                        xy0=xy(-52.12, -32.23), t_start_min=30,
                        legs=[(75, 10, 355), (10, 5, 355), (10, 2, 355), (240, 0.0, 355)], rcs=6))

    # --- tráfego retilíneo aleatório ------------------------------------------
    taken = []
    for v in fleet:
        st = v.state_at((T0 - T_START).total_seconds() / 60)
        if st:
            taken.append(st[:2])
    course_bands = [(60, 120), (240, 300), (150, 210)]
    k = 0
    while k < 10:
        lon, lat = rng.uniform(-52.30, -51.90), rng.uniform(-32.22, -31.95)
        p = xy(lon, lat)
        if land.buffer(0.02).contains(Point(lon, lat)):
            continue
        if any(np.hypot(p[0] - q[0], p[1] - q[1]) < 2500 for q in taken):
            continue
        lo, hi = course_bands[k % 3]
        length = float(rng.choice([45, 70, 110, 150, 200, 260]))
        fleet.append(straight_vessel(710001000 + k, f"TRANSITO {k + 1:02d}",
                                     str(rng.choice(["Cargo", "Tanker", "Passenger", "Tug"])),
                                     length, p, float(rng.uniform(8, 16)), float(rng.uniform(lo, hi)),
                                     rcs=float(2 + length / 40)))
        taken.append(p)
        k += 1

    # --- dark vessels (nunca transmitem AIS) ------------------------------
    k = 0
    while k < 4:
        lon, lat = rng.uniform(-52.28, -51.92), rng.uniform(-32.22, -31.95)
        p = xy(lon, lat)
        if land.buffer(0.02).contains(Point(lon, lat)):
            continue
        if any(np.hypot(p[0] - q[0], p[1] - q[1]) < 2500 for q in taken):
            continue
        fleet.append(straight_vessel(None, f"DARK {k + 1}", "Unknown", float(rng.uniform(35, 70)), p,
                                     float(rng.uniform(0, 6)), float(rng.uniform(0, 360)),
                                     behaviour="dark", rcs=3.0))
        taken.append(p)
        k += 1
    # bote pequeno (12 m): tende a ficar abaixo da resolução — limite real do Sentinel-1
    fleet.append(straight_vessel(None, "DARK 5 (bote)", "Unknown", 12.0, xy(-52.10, -32.12), 5, 45,
                                 behaviour="dark", rcs=2.0))
    return fleet


# --------------------------------------------------------------------------- AIS
def generate_ais(fleet: list[Vessel], crs: str, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    total_min = (T_END - T_START).total_seconds() / 60
    for v in fleet:
        if v.mmsi is None:
            continue
        t = rng.uniform(0, v.report_s) / 60
        while t <= total_min:
            dt = v.report_s * rng.uniform(0.85, 1.15) / 60
            off = any(a <= t <= b for a, b in v.ais_off)
            st = v.state_at(t)
            if st is not None and not off and rng.random() > 0.04:  # 4% de mensagens perdidas
                x, y, kn, course = st
                # ruído de GPS (~8 m) e de sensores
                x += rng.normal(0, 8)
                y += rng.normal(0, 8)
                sog = max(0.0, kn + rng.normal(0, 0.15)) if kn > 0 else abs(rng.normal(0, 0.05))
                cog = (course + rng.normal(0, 2.0)) % 360 if kn > 0.5 else float(rng.uniform(0, 360))
                lon, lat = to_lonlat(x, y, crs)
                rows.append({
                    "ts": T_START + pd.Timedelta(minutes=t),
                    "Type of mobile": "Class B" if v.ship_type == "Fishing" else "Class A",
                    "MMSI": v.mmsi, "Latitude": round(float(lat), 6), "Longitude": round(float(lon), 6),
                    "Navigational status": v.nav_status,
                    "SOG": round(sog, 1), "COG": round(cog, 1),
                    "Heading": int(round(course)) % 360 if kn > 0.5 else 511,
                    "Name": v.name, "Ship type": v.ship_type, "Length": v.length,
                    "Width": round(v.length / 6.5, 1),
                })
            t += dt
    df = pd.DataFrame(rows)

    # ------------------------- ruído típico de AIS bruto ---------------------
    n = len(df)
    dup = df.sample(frac=0.02, random_state=1)                                # duplicatas
    jumps = df.sample(n=max(5, n // 400), random_state=2).copy()               # saltos de GPS
    jumps["Latitude"] += rng.choice([-1, 1], len(jumps)) * rng.uniform(0.1, 0.5, len(jumps))
    jumps["ts"] += pd.Timedelta(seconds=7)
    bad_mmsi = df.sample(n=15, random_state=3).copy()                           # MMSI inválido
    bad_mmsi["MMSI"] = rng.choice([0, 123456, 999999999, 1000000], len(bad_mmsi))
    bad_mmsi["ts"] += pd.Timedelta(seconds=3)
    na_pos = df.sample(n=10, random_state=4).copy()                             # lat=91 / lon=181
    na_pos["Latitude"], na_pos["Longitude"] = 91.0, 181.0
    na_pos["ts"] += pd.Timedelta(seconds=5)
    na_sog = df.sample(n=20, random_state=5)
    df.loc[na_sog.index, "SOG"] = 102.3                                       # SOG indisponível
    df = pd.concat([df, dup, jumps, bad_mmsi, na_pos]).sort_values("ts").reset_index(drop=True)
    df.insert(0, "# Timestamp", df.pop("ts").dt.strftime("%d/%m/%Y %H:%M:%S"))
    return df


# --------------------------------------------------------------------------- SAR
def render_scene(fleet, crs, bbox, land, pixel, rng):
    xs, ys = to_metric([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]], crs)
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    width, height = int((xmax - xmin) // pixel), int((ymax - ymin) // pixel)
    transform = from_origin(xmin, ymax, pixel, pixel)

    # clutter marinho: gradiente em range + células de vento de baixa frequência
    cols = np.linspace(0, 1, width, dtype=np.float32)
    texture = gaussian_filter(rng.normal(0, 1, (height // 8 + 1, width // 8 + 1)), 6)
    texture = np.kron(texture, np.ones((8, 8)))[:height, :width]
    texture = (texture - texture.mean()) / (texture.std() + 1e-9)
    sea_mean = 0.022 * (1.25 - 0.5 * cols)[None, :] * (1 + 0.18 * texture)
    enl = 4.4
    speckle = rng.gamma(enl, 1 / enl, (height, width))
    img = (sea_mean * speckle).astype(np.float32) + 0.004  # + piso de ruído (NESZ)

    # terra: retroespalhamento alto e heterogêneo
    import geopandas as gpd
    from rasterio.features import rasterize
    land_m = gpd.GeoSeries([land], crs="EPSG:4326").to_crs(crs).iloc[0]
    land_mask = rasterize([(land_m, 1)], out_shape=(height, width), transform=transform, dtype="uint8").astype(bool)
    land_val = rng.lognormal(np.log(0.15), 0.8, (height, width)).astype(np.float32)
    img[land_mask] = land_val[land_mask]

    # navios: retângulos orientados com sub-amostragem 5x5 (preenchimento parcial de pixel)
    ships = np.zeros_like(img)
    t0_min = (T0 - T_START).total_seconds() / 60
    targets = []
    ss = (np.arange(5) + 0.5) / 5 - 0.5
    for v in fleet:
        st = v.state_at(t0_min)
        if st is None:
            continue
        x, y, kn, course = st
        lon, lat = to_lonlat(x, y, crs)
        if not (xmin < x < xmax and ymin < y < ymax) or land_m.contains(Point(x, y)):
            continue
        L, W = v.length, max(v.length / 6.5, 4)
        c, r = (x - xmin) / pixel, (ymax - y) / pixel
        rad = int(np.ceil(L / 2 / pixel)) + 2
        crad = np.radians(course)
        for rr in range(int(r) - rad, int(r) + rad + 1):
            for cc in range(int(c) - rad, int(c) + rad + 1):
                if not (0 <= rr < height and 0 <= cc < width):
                    continue
                px_x = (cc + 0.5 + ss[None, :] - c) * pixel
                px_y = -(rr + 0.5 + ss[:, None] - r) * pixel
                along = px_x * np.sin(crad) + px_y * np.cos(crad)
                across = px_x * np.cos(crad) - px_y * np.sin(crad)
                frac = np.mean((np.abs(along) <= L / 2) & (np.abs(across) <= W / 2))
                if frac > 0:
                    ships[rr, cc] += frac * v.rcs * rng.gamma(8, 1 / 8)
        ais_off_now = any(a <= t0_min <= b for a, b in v.ais_off)
        targets.append({"target_id": len(targets) + 1, "mmsi": v.mmsi, "name": v.name,
                        "behaviour": v.behaviour, "lon": float(lon), "lat": float(lat),
                        "length_m": L, "course": course, "sog_kn": kn,
                        "has_ais": v.mmsi is not None and not ais_off_now})
    ships = gaussian_filter(ships, 0.5) * 1.6  # PSF leve (lóbulos laterais)
    img = img + ships
    profile = {"driver": "GTiff", "dtype": "float32", "width": width, "height": height, "count": 1,
               "crs": crs, "transform": transform, "nodata": np.nan, "compress": "deflate",
               "tiled": True, "blockxsize": 256, "blockysize": 256}
    return img, profile, pd.DataFrame(targets)


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    out = resolve(args.out or cfg["paths"]["synthetic"])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    crs, bbox = cfg["project"]["metric_crs"], cfg["aoi"]["bbox"]

    land = make_land(bbox)
    ports = make_ports()
    with open(out / "land.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"name": "land"}, "geometry": mapping(land)}]}, f)
    with open(out / "ports.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"name": p["name"], "zone_type": p["zone_type"]},
             "geometry": mapping(p["geometry"])} for p in ports]}, f)

    fleet = build_fleet(crs, rng, land)
    ais = generate_ais(fleet, crs, rng)
    ais.to_csv(out / "ais_dma_format.csv", index=False)

    img, profile, targets = render_scene(fleet, crs, bbox, land, cfg["sentinel1"]["pixel_size_m"], rng)
    scene = out / f"S1A_IW_GRDH_SYNTH_{T0.strftime('%Y%m%dT%H%M%S')}_VV_sigma0.tif"
    with rasterio.open(scene, "w", **profile) as dst:
        dst.write(img, 1)
        dst.update_tags(ACQUISITION_TIME=T0.isoformat(), POLARIZATION="VV", UNITS="sigma0_linear",
                        NOTE="Cena sintetica gerada por scripts/generate_synthetic_data.py")
    targets.to_csv(out / "truth_sar_targets.csv", index=False)
    pd.DataFrame([{"mmsi": v.mmsi, "name": v.name, "ship_type": v.ship_type, "length": v.length,
                   "behaviour": v.behaviour} for v in fleet]).to_csv(out / "truth_vessels.csv", index=False)

    print(f"Cena SAR: {scene.name}  ({profile['width']}x{profile['height']} px)")
    print(f"AIS: {len(ais):,} mensagens de {ais['MMSI'].nunique()} MMSIs (com ruído)")
    print(f"Alvos na cena: {len(targets)}  (sem AIS no instante da cena: {(~targets['has_ais']).sum()})")
    return scene


if __name__ == "__main__":
    main()
