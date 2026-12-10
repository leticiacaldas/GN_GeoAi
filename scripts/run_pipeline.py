"""Pipeline completo: Sentinel-1 → detecção de navios → AIS → trajetórias/eventos → (PostGIS).

Com dados sintéticos (nenhum download necessário):
    python scripts/run_pipeline.py --synthetic

Com dados reais:
    python scripts/run_pipeline.py --scene datasets/raw/MINHA_CENA_sigma0.tif --ais datasets/raw/aisdk.csv

Carregar também no PostGIS (docker compose up -d db):
    python scripts/run_pipeline.py --synthetic --postgis
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import bootstrap
from bootstrap import load_config, resolve

bootstrap.setup_paths()


def step(title):
    print(f"\n{'=' * 70}\n▶ {title}\n{'=' * 70}")
    return time.perf_counter()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--synthetic", action="store_true", help="gera e usa os dados sintéticos")
    ap.add_argument("--scene", help="GeoTIFF sigma0 linear (saída do SNAP)")
    ap.add_argument("--ais", help="CSV de AIS (DMA, MarineCadastre ou genérico)")
    ap.add_argument("--truth", help="CSV de verdade para avaliar o detector")
    ap.add_argument("--postgis", action="store_true", help="carrega os resultados no PostGIS")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = resolve(cfg["paths"]["outputs"])
    summary = {}

    if args.synthetic:
        import generate_synthetic_data
        t = step("Gerando dados sintéticos")
        scene = generate_synthetic_data.main(["--config", args.config] if args.config else [])
        syn = resolve(cfg["paths"]["synthetic"])
        args.scene = args.scene or str(scene)
        args.ais = args.ais or str(syn / "ais_dma_format.csv")
        args.truth = args.truth or str(syn / "truth_sar_targets.csv")
    if not (args.scene and args.ais):
        ap.error("informe --synthetic ou --scene e --ais")
    cfg_args = ["--config", args.config] if args.config else []

    import run_preprocessing
    t = step("01 · Pré-processamento Sentinel-1")
    pre = run_preprocessing.main(["--scene", args.scene] + cfg_args)
    summary["01_preprocessing"] = {"enl_estimate": pre["enl_estimate"], "land_fraction": pre["land_fraction"],
                                   "seconds": round(time.perf_counter() - t, 1)}

    import run_detection
    t = step("02 · Detecção de navios (CA-CFAR)")
    det = run_detection.main(["--scene", pre["sigma0_masked"]] + (["--truth", args.truth] if args.truth else [])
                             + cfg_args)
    summary["02_detection"] = {k: v for k, v in det.items() if k != "gpkg"}

    import run_ais_integration
    t = step("03 · AIS: limpeza e associação SAR × AIS")
    ais = run_ais_integration.main(["--ais", args.ais, "--detections", det["gpkg"]] + cfg_args)
    summary["03_ais"] = ais

    import run_tracking
    t = step("04 · Trajetórias e eventos")
    trk = run_tracking.main(["--ais", str(out / "03_ais" / "ais_clean.parquet")] + cfg_args)
    summary["04_tracking"] = trk

    if args.postgis:
        import load_postgis
        t = step("Carga no PostGIS")
        summary["postgis"] = load_postgis.main(cfg_args)

    with open(out / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n✔ Pipeline concluído. Resumo em {out / 'pipeline_summary.json'}")
    print("  Dashboard:  streamlit run 04_vessel_tracking/dashboard/app.py")
    return summary


if __name__ == "__main__":
    main()
