# Dados

```
datasets/
├── raw/         dados reais baixados por você (não versionados)
└── synthetic/   gerados por scripts/generate_synthetic_data.py (não versionados)
```

## Dados sintéticos

`python scripts/generate_synthetic_data.py --seed 42` gera:

| Arquivo | Conteúdo |
|---------|----------|
| `S1A_IW_GRDH_SYNTH_20260315T084300_VV_sigma0.tif` | cena SAR (σ0 linear, UTM 23S, 25 m) com speckle gama (ENL 4,4), piso de ruído, terra e navios |
| `ais_dma_format.csv` | 6 h de AIS no formato da Danish Maritime Authority, com ruído realista |
| `land.geojson`, `ports.geojson` | linha de costa fictícia e zonas de porto/fundeadouro |
| `truth_sar_targets.csv` | posição verdadeira de cada navio no instante da cena |
| `truth_vessels.csv` | comportamento simulado de cada navio |

A linha de costa é **fictícia**: no dashboard ela não coincide com o mapa de
fundo real de Santos. Use a camada "Máscara de terra" como referência.

## Fontes de dados reais

### Sentinel-1 (SAR)
- **ASF — Alaska Satellite Facility** (`search.asf.alaska.edu`): GRD e SLC.
  Exige conta gratuita NASA Earthdata. Use `01_sentinel1_preprocessing/s1_download.py`.
- **Copernicus Data Space Ecosystem** (`dataspace.copernicus.eu`): catálogo
  oficial da ESA, com API e processamento sob demanda.

### AIS
- **Danish Maritime Authority**: arquivos diários abertos das águas dinamarquesas,
  no formato que o projeto lê nativamente. É o melhor ponto de partida para
  desenvolver.
- **NOAA MarineCadastre** (`marinecadastre.gov`): AIS das águas dos EUA, também
  suportado nativamente.
- **Global Fishing Watch** (`globalfishingwatch.org`): API gratuita para uso não
  comercial, com eventos de pesca, encontros e lacunas de AIS em escala global
  (inclusive no Brasil). Serve para validar os eventos do módulo 04.

> Dados AIS brutos e abertos do litoral brasileiro são raros. Uma estratégia
> prática é desenvolver com dados da Dinamarca ou dos EUA e validar no Brasil com
> o Global Fishing Watch.

### Linha de costa
- OSM Land Polygons (`osmdata.openstreetmap.de`) ou a base cartográfica do IBGE.

### Para deep learning (próximo passo)
- **xView3-SAR**: cenas Sentinel-1 rotuladas para navios e dark vessels.
- **SSDD / HRSID**: recortes SAR rotulados para detecção de navios.

Para links e termos de uso exatos, consulte o site de cada fonte: URLs e
condições mudam com o tempo.
