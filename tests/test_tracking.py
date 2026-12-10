import pandas as pd

from conftest import CRS, make_track
from events import detect_all_events
from trajectories import build_points, build_trajectories


def test_kinematics_speed_and_segments(cfg):
    a = make_track(710000101, -24.2, -46.3, [(30, 12, 90)])
    b = make_track(710000101, -24.2, -46.1, [(30, 12, 90)], t0="2026-01-01 02:00")  # lacuna de 1h30
    pts = build_points(pd.concat([a, b]), cfg["tracking"])
    assert pts["track_id"].nunique() == 2
    assert abs(pts["speed_kn"].median() - 12) < 0.1
    assert abs(pts["course_smooth"].median() - 90) < 1
    trajs = build_trajectories(pts)
    assert len(trajs) == 2 and (trajs["length_km"] > 10).all()


def test_turn_detected_with_direction(cfg):
    df = make_track(710000101, -24.2, -46.3, [(40, 10, 0), (40, 10, 90)])
    ev = detect_all_events(build_points(df, cfg["tracking"]), cfg["tracking"], CRS)
    turns = ev[ev["event_type"] == "turn"]
    assert len(turns) == 1
    assert "boreste" in turns.iloc[0]["description"]


def test_stop_loitering_gap_and_encounter(cfg):
    tr = cfg["tracking"]
    stop = make_track(710000201, -24.2, -46.3, [(20, 10, 90), (60, 0.1, 90), (20, 10, 90)])
    loiter = make_track(710000202, -24.25, -46.1,
                        [(9, 2.5, c) for _ in range(5) for c in (0, 90, 180, 270)], step_s=120)
    gap = pd.concat([make_track(710000203, -24.3, -46.4, [(30, 11, 90)]),
                     make_track(710000203, -24.3, -46.2, [(30, 11, 90)], t0="2026-01-01 02:00")])
    enc_a = make_track(710000204, -24.15, -46.0, [(40, 0.2, 0)])
    enc_b = make_track(710000205, -24.1505, -46.0, [(40, 0.2, 0)])
    pts = build_points(pd.concat([stop, loiter, gap, enc_a, enc_b]), tr)
    ev = detect_all_events(pts, tr, CRS)
    kinds = ev.groupby("event_type")["mmsi"].apply(set).to_dict()
    assert 710000201 in kinds["stop"]
    assert kinds["loitering"] == {710000202}
    assert kinds["ais_gap"] == {710000203}
    assert kinds["encounter"] == {710000204}
    enc = ev[ev["event_type"] == "encounter"].iloc[0]
    assert enc["mmsi_other"] == 710000205
