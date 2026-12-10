#!/usr/bin/env bash
# Pré-processamento de Sentinel-1 GRD com o SNAP (ESA) via linha de comando (gpt).
# Gera um GeoTIFF de sigma0 VV linear, pronto para run_preprocessing.py.
#
# Uso:  ./snap_gpt_preprocess.sh S1A_IW_GRDH_....zip saida_sigma0.tif [EPSG:32723]
#
# ATENÇÃO
#  - Os nomes de parâmetros podem variar entre versões do SNAP. Confira com
#    `gpt <Operador> -h` (ex.: `gpt Terrain-Correction -h`).
#  - nodataValueAtSea=false é essencial: o padrão do Terrain-Correction pode
#    zerar o mar, o que apagaria justamente os navios.
#  - O filtro de speckle NÃO é aplicado aqui de propósito: o CFAR trabalha
#    melhor na imagem sem filtro (o filtro borra alvos pequenos).
set -euo pipefail

IN="${1:?arquivo .zip/.SAFE do Sentinel-1}"
OUT="${2:?GeoTIFF de saída}"
CRS="${3:-EPSG:32723}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

gpt Apply-Orbit-File -Ssource="$IN" \
    -PorbitType="Sentinel Precise (Auto Download)" -PcontinueOnFail=true \
    -t "$TMP/01_orb.dim"

gpt ThermalNoiseRemoval -Ssource="$TMP/01_orb.dim" -t "$TMP/02_tnr.dim"

gpt Calibration -Ssource="$TMP/02_tnr.dim" \
    -PoutputSigmaBand=true -PselectedPolarisations=VV \
    -t "$TMP/03_cal.dim"

gpt Terrain-Correction -Ssource="$TMP/03_cal.dim" \
    -PdemName="SRTM 1Sec HGT" -PpixelSpacingInMeter=10.0 \
    -PmapProjection="$CRS" -PnodataValueAtSea=false \
    -t "$OUT" -f GeoTIFF

echo "OK -> $OUT"
