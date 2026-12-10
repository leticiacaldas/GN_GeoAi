# 01 · Pré-processamento Sentinel-1

Prepara uma cena GRD para a detecção de navios.

| Arquivo | Função |
|---------|--------|
| `s1_download.py` | busca e download no ASF (`asf_search`); credenciais via `EARTHDATA_USER`/`EARTHDATA_PASS` |
| `snap/snap_gpt_preprocess.sh` | órbita → ruído térmico → calibração σ0 → correção de terreno, com o SNAP `gpt` |
| `s1_preprocess.py` | reprojeção e recorte na AOI, máscara de terra com buffer, filtro de Lee, dB, ENL, quicklook |
| `run_preprocessing.py` | CLI |

```bash
python 01_sentinel1_preprocessing/run_preprocessing.py --scene datasets/synthetic/S1A_IW_GRDH_SYNTH_20260315T084300_VV_sigma0.tif
```

Saídas em `outputs/01_preprocessing/`: `*_sigma0_masked.tif` (entrada do CFAR),
`*_db_lee.tif` (visualização), `*_landmask.tif` e `*_quicklook.png`.

**Decisões de projeto**

- **Polarização VV:** nela o contraste entre navio e mar costuma ser bom em
  ângulos de incidência médios. A VH dá contraste maior, mas tem menos sinal;
  vale testar as duas.
- **CFAR sem filtro de speckle:** o filtro borra alvos pequenos. O Lee serve só
  para visualização e análise.
- **Buffer de 250 m na máscara de terra:** evita falsos alvos em píeres, quebra-mares
  e na borda imprecisa da linha de costa.
- **Sem `nodataValueAtSea`:** no SNAP, o Terrain-Correction pode zerar o mar
  por padrão. O script desliga essa opção.

O `s1_download.py` e o script do SNAP dependem de conta e software externos. Por
isso não são executados pelos testes automatizados.
