"""Teste de ponta a ponta com os dados sintéticos (≈10 s)."""
import json

import pytest

import bootstrap


@pytest.mark.slow
def test_full_pipeline_on_synthetic(tmp_path):
    cfg = bootstrap.load_config()
    cfg["paths"]["outputs"] = str(tmp_path / "outputs")
    cfg["paths"]["synthetic"] = str(tmp_path / "synthetic")
    cfg["paths"]["land_polygons"] = str(tmp_path / "synthetic" / "land.geojson")
    cfg["paths"]["port_polygons"] = str(tmp_path / "synthetic" / "ports.geojson")
    cfg_path = tmp_path / "config.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(cfg))

    import run_pipeline
    s = run_pipeline.main(["--synthetic", "--config", str(cfg_path)])

    ev = s["02_detection"]["evaluation"]
    assert ev["recall"] >= 0.9 and ev["precision"] >= 0.9
    m = s["03_ais"]["matching"]
    assert m["dark_candidates"] == 5          # 4 dark + 1 navio com AIS desligado
    events = s["04_tracking"]["events"]
    for kind in ["turn", "stop", "loitering", "ais_gap", "encounter"]:
        assert events.get(kind, 0) >= 1, kind
    assert json.loads((tmp_path / "outputs" / "pipeline_summary.json").read_text())
