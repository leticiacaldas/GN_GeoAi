"""CLI do módulo 01: pré-processa uma cena Sentinel-1 (sigma0 linear em GeoTIFF).

    python 01_sentinel1_preprocessing/run_preprocessing.py \
        --scene datasets/synthetic/S1A_IW_GRDH_SYNTH_20260315T084300_VV_sigma0.tif
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bootstrap import load_config, resolve  # noqa: E402
from s1_preprocess import preprocess_scene  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--config")
    ap.add_argument("--out", help="pasta de saída (padrão: outputs/01_preprocessing)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = resolve(args.out or Path(cfg["paths"]["outputs"]) / "01_preprocessing")
    info = preprocess_scene(resolve(args.scene), out, cfg, land_path=resolve(cfg["paths"]["land_polygons"]))
    print(json.dumps(info, indent=2, default=str))
    return info


if __name__ == "__main__":
    main()
