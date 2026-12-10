import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bootstrap  # noqa: E402,F401

CRS = "EPSG:32723"


@pytest.fixture
def cfg():
    return bootstrap.load_config()


def make_track(mmsi, lat0, lon0, legs, t0="2026-01-01 00:00", step_s=60, name="TEST"):
    """legs = [(minutos, nós, curso)] — gera posições AIS sintéticas sem ruído."""
    from geo_utils import KN_TO_MS, to_lonlat, to_metric
    x, y = (float(v) for v in to_metric(lon0, lat0, CRS))
    t = pd.Timestamp(t0, tz="UTC")
    rows = []
    for minutes, kn, course in legs:
        for _ in range(int(minutes * 60 / step_s)):
            lon, lat = to_lonlat(x, y, CRS)
            rows.append({"mmsi": mmsi, "timestamp": t, "lat": float(lat), "lon": float(lon), "sog": kn,
                         "cog": course if kn > 0.5 else np.nan, "heading": np.nan, "nav_status": None,
                         "ship_type": "Cargo", "name": name, "length": 100.0})
            d = kn * KN_TO_MS * step_s
            x += d * np.sin(np.radians(course))
            y += d * np.cos(np.radians(course))
            t += pd.Timedelta(seconds=step_s)
    return pd.DataFrame(rows)
