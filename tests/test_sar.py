import numpy as np
from rasterio.transform import from_origin

from cfar_detector import ca_cfar, cfar_threshold_factor, extract_targets
from s1_preprocess import estimate_enl, lee_filter


def speckle_scene(shape=(300, 300), enl=4.4, seed=0):
    rng = np.random.default_rng(seed)
    return (0.02 * rng.gamma(enl, 1 / enl, shape)).astype(np.float32)


def test_threshold_factor_controls_false_alarms():
    img = speckle_scene((600, 600))
    det, _, _ = ca_cfar(img, guard=9, train=31, pfa=1e-3, method="gamma", enl=4.4)
    rate = det.mean()
    assert 3e-4 < rate < 3e-3  # perto do Pfa nominal
    assert cfar_threshold_factor(1e-7, 4.4) > cfar_threshold_factor(1e-3, 4.4)


def test_cfar_finds_bright_targets_and_ignores_masked_land():
    img = speckle_scene()
    img[100:103, 50:58] = 2.0                # navio no mar
    img[:, 250:] = np.nan                    # "terra" mascarada
    det, _, _ = ca_cfar(img, guard=15, train=41, pfa=1e-7)
    tr = from_origin(0, 300 * 25, 25, 25)
    gdf = extract_targets(det, img, tr, "EPSG:32723", 25, min_pixels=2, min_length_m=15)
    assert len(gdf) == 1
    assert abs(gdf.iloc[0]["row"] - 101) < 1.5 and abs(gdf.iloc[0]["col"] - 53.5) < 1.5
    assert 150 <= gdf.iloc[0]["length_m"] <= 260   # 8 px * 25 m = 200 m
    assert not det[:, 250:].any()


def test_lee_filter_increases_enl_and_keeps_mean():
    img = speckle_scene((256, 256))
    filt = lee_filter(img, 5, 4.4)
    assert estimate_enl(filt) > 2 * estimate_enl(img)
    assert abs(np.nanmean(filt) / np.nanmean(img) - 1) < 0.01
