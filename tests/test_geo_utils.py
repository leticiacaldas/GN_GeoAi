import numpy as np

from geo_utils import angle_diff_deg, circular_mean_deg, haversine_m, initial_bearing_deg


def test_haversine_one_degree_latitude():
    assert abs(haversine_m(0, 0, 1, 0) - 111_195) < 100


def test_bearing_cardinal_directions():
    assert abs(initial_bearing_deg(0, 0, 1, 0) - 0) < 1e-6
    assert abs(initial_bearing_deg(0, 0, 0, 1) - 90) < 1e-6
    assert abs(initial_bearing_deg(0, 0, -1, 0) - 180) < 1e-6
    assert abs(initial_bearing_deg(0, 0, 0, -1) - 270) < 1e-6


def test_angle_diff_wraps():
    assert angle_diff_deg(10, 350) == 20
    assert angle_diff_deg(350, 10) == -20
    assert angle_diff_deg(180, 0) == 180


def test_circular_mean_across_north():
    assert abs(angle_diff_deg(circular_mean_deg([350, 10]), 0)) < 1e-6
    assert np.isclose(circular_mean_deg([80, 100]), 90)
