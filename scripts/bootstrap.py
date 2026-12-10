"""Utilidades de inicialização compartilhadas pelos scripts.

As pastas dos módulos começam com números (01_, 02_, ...), então não podem ser
importadas como pacotes Python. `setup_paths()` coloca cada uma no sys.path para
que os módulos internos (ex.: `cfar_detector`, `ais_cleaning`) sejam importáveis.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODULE_DIRS = [
    "scripts",
    "01_sentinel1_preprocessing",
    "02_sar_ship_detection",
    "03_ais_integration",
    "04_vessel_tracking",
    "04_vessel_tracking/dashboard",
    "05_erdas_experiments",
]


def setup_paths() -> None:
    for d in MODULE_DIRS:
        p = str(ROOT / d)
        if p not in sys.path:
            sys.path.insert(0, p)


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("MARITIME_DB_URL"):
        cfg["database"]["url"] = os.environ["MARITIME_DB_URL"]
    return cfg


def resolve(rel: str | Path) -> Path:
    """Resolve um caminho relativo à raiz do repositório."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


setup_paths()
