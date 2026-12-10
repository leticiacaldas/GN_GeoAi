import numpy as np
import pandas as pd

from ais_cleaning import clean_ais, valid_mmsi
from ais_io import standardize
from ais_sar_matching import match_detections, predict_positions
from conftest import CRS, make_track


def test_valid_mmsi():
    s = pd.Series([710000101, 123, 999999999, 201000000, 775999999, 776000000])
    assert valid_mmsi(s).tolist() == [True, False, False, True, True, False]


def test_standardize_dma_format():
    raw = pd.DataFrame({"# Timestamp": ["15/03/2026 08:00:00"], "MMSI": [710000101], "Latitude": [-24.1],
                        "Longitude": [-46.2], "SOG": [10.0], "COG": [90.0], "Heading": [90], "Name": ["X"]})
    out = standardize(raw)
    assert out.loc[0, "timestamp"] == pd.Timestamp("2026-03-15 08:00", tz="UTC")
    assert out.loc[0, "lat"] == -24.1 and out.loc[0, "mmsi"] == 710000101


def test_cleaning_removes_noise():
    df = make_track(710000101, -24.2, -46.3, [(60, 10, 90)])
    spike = df.iloc[[30]].copy()
    spike["lat"] += 0.3
    spike["timestamp"] += pd.Timedelta(seconds=5)
    bad = df.iloc[[10]].copy()
    bad["mmsi"] = 123
    bad["timestamp"] += pd.Timedelta(seconds=3)
    na = df.iloc[[20]].copy()
    na["lat"] = 91.0
    na["timestamp"] += pd.Timedelta(seconds=2)
    dup = df.iloc[[5]]
    dirty = pd.concat([df, spike, bad, na, dup]).sort_values("timestamp")
    clean, rep = clean_ais(dirty, max_speed_kn=40)
    assert rep["gps_spikes"] == 1 and rep["invalid_mmsi"] == 1
    assert rep["invalid_position_or_time"] == 1 and rep["duplicates"] == 1
    assert len(clean) == len(df)


def test_matching_interpolates_and_flags_dark():
    ais = make_track(710000101, -24.2, -46.3, [(60, 12, 90)])
    t0 = ais["timestamp"].iloc[30] + pd.Timedelta(seconds=30)
    truth = ais.iloc[30:32][["lat", "lon"]].mean()
    pred = predict_positions(ais, t0, CRS, window_min=30)
    assert pred.loc[0, "method"] == "interpolation"
    det = pd.DataFrame({"detection_id": [1, 2], "lon": [truth["lon"], -46.0], "lat": [truth["lat"], -24.3]})
    out, missed = match_detections(det, pred, CRS, max_distance_m=500)
    assert out["status"].tolist() == ["matched", "dark_candidate"]
    assert out.loc[0, "match_distance_m"] < 20 and missed.empty


def test_dead_reckoning_when_only_past_messages():
    ais = make_track(710000101, -24.2, -46.3, [(20, 10, 0)])
    t0 = ais["timestamp"].max() + pd.Timedelta(minutes=5)
    pred = predict_positions(ais, t0, CRS, window_min=30)
    assert pred.loc[0, "method"] == "dead_reckoning"
    # 10 nós por 5 min ≈ 1543 m para o norte
    assert np.isclose(pred.loc[0, "lat"] - ais["lat"].iloc[-1], 1543 / 111_000, atol=0.002)
