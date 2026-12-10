# 🛰️ Monitoramento Marítimo Rio Grande

**Protótipo de monitoramento marítimo que integra Sentinel-1 (SAR) e AIS.**
Ele detecta navios em imagens de radar, associa cada detecção às posições AIS,
reconstrói trajetórias, identifica comportamentos suspeitos e mostra tudo num
dashboard geoespacial.

```
Sentinel-1 GRD ──► 01 pré-processamento ──► 02 detecção CA-CFAR ──┐
                                                                   ├──► 03 associação SAR × AIS ──► dark vessels
AIS bruto ───────────────────────────────► 03 limpeza AIS ─────────┘
                                                │
                                                └──► 04 trajetórias + eventos ──► PostGIS ──► dashboard Streamlit
```

## Rodar em 2 minutos (dados sintéticos, sem download)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_pipeline.py --synthetic        # gera dados e roda os módulos 01→04
streamlit run 04_vessel_tracking/dashboard/app.py # abre o dashboard em http://localhost:8501
```

Ou tudo em **Jupyter**: um notebook por etapa, com o código explicado célula a célula, e um dashboard interativo com folium + ipywidgets. Veja `notebooks/README.md`.

```bash
jupyter lab notebooks/      # rode 00 → 07 em ordem
```

Com PostGIS (Docker):

```bash
docker compose up -d db
python scripts/run_pipeline.py --synthetic --postgis
```

Ou tudo em contêiner: `docker compose up --build` (o serviço `app` roda o
pipeline sintético e sobe o dashboard).

## O que o protótipo entrega

| Requisito | Onde | Como |
|-----------|------|------|
| Trajetórias a partir do AIS | `04_vessel_tracking/trajectories.py` | ordenação por MMSI/tempo e segmentação por lacunas (> 30 min) ou saltos impossíveis; `LineString` por segmento |
| Velocidade e direção | `trajectories.add_kinematics` | distância haversine / Δt; rumo geodésico; COG quando confiável; média circular suavizada |
| Mudanças de trajetória | `events.detect_turns` | variação do rumo suavizado > 35° em 10 min com o navio em movimento; lado (boreste/bombordo) e ângulo |
| Comportamentos suspeitos | `events.py` | paradas, loitering, lacunas de AIS no mar, encontros ship-to-ship |
| Detecções SAR | `02_sar_ship_detection/cfar_detector.py` | CA-CFAR para clutter gama, componentes conexos, comprimento por PCA |
| SAR × AIS | `03_ais_integration/ais_sar_matching.py` | posição AIS interpolada no instante da cena + associação húngara com gate de incerteza |
| Banco espacial | `03_ais_integration/sql/` | PostGIS com `LINESTRINGM`, `ST_ClosestPointOfApproach`, views analíticas |
| Dashboard | `04_vessel_tracking/dashboard/app.py` | Streamlit + pydeck: mapa, replay temporal, perfil do navio, eventos, SAR × AIS, qualidade dos dados |

### Resultado com os dados sintéticos

| Etapa | Resultado |
|-------|-----------|
| Detecção CFAR | 24 de 25 alvos detectados, 0 falsos alarmes (P = 1,00 · R = 0,96). O bote de 12 m fica abaixo da resolução, como aconteceria no Sentinel-1 real |
| Limpeza AIS | remove duplicatas, MMSI inválidos, posições "não disponível" e saltos de GPS, com relatório por regra |
| SAR × AIS | 19 detecções associadas (erro médio ≈ 10 m) e **5 candidatos a dark vessel**: os 4 que nunca transmitem e o navio que desligou o AIS na passagem do satélite |
| Eventos | 3 mudanças de rumo, 6 paradas, 1 loitering, 1 lacuna de AIS e 1 encontro ship-to-ship. Todos são os comportamentos simulados |

O gerador sintético (`scripts/generate_synthetic_data.py`) conhece a verdade de
campo, então cada número acima é verificável. Os testes em `tests/` garantem
isso (`pytest`).

## Estrutura

```
monitoramento-maritimo-rio-grande/
├── 01_sentinel1_preprocessing/   download (ASF), SNAP gpt, máscara de terra, Lee, dB, ENL
├── 02_sar_ship_detection/        CA-CFAR, extração de alvos, avaliação (P/R/F1)
├── 03_ais_integration/           leitura multi-formato, limpeza, SAR×AIS, PostGIS (sql/)
├── 04_vessel_tracking/           trajetórias, cinemática, eventos, dashboard/
├── 05_erdas_experiments/         protocolo ERDAS × Python + métricas de comparação
├── datasets/                     fontes de dados (raw/) e dados sintéticos (synthetic/)
├── notebooks/                    00–07: o projeto inteiro em Jupyter, com dashboard interativo
├── scripts/                      pipeline completo, gerador sintético, carga no PostGIS
├── outputs/                      resultados (gerados)
├── tests/                        pytest (unidade + ponta a ponta)
├── config.yaml                   AOI, CRS e todos os parâmetros
└── docker-compose.yml            PostGIS + app
```

## Usando dados reais

1. **AOI e CRS:** ajuste `aoi.bbox` e `project.metric_crs` em `config.yaml`.
2. **Sentinel-1:** baixe com `01_sentinel1_preprocessing/s1_download.py`
   (conta Earthdata) e processe com `snap/snap_gpt_preprocess.sh`. Mantenha no
   nome do arquivo o carimbo `AAAAMMDDTHHMMSS` da aquisição.
3. **Linha de costa:** troque `paths.land_polygons` por um polígono real, por
   exemplo OSM Land Polygons ou a base do IBGE.
4. **AIS** do mesmo dia e horário da cena (veja `datasets/README.md`).
5. Rode:

```bash
python scripts/run_pipeline.py --scene datasets/raw/S1A_..._sigma0.tif --ais datasets/raw/aisdk-2026-03-15.csv
```

## Limitações conhecidas (e próximos passos)

- **CFAR gama com janela fixa:** em mar agitado ou heterogêneo, uma distribuição K
  ou uma janela adaptativa reduz falsos alarmes. Ambiguidades de azimute e
  plataformas fixas também geram alvos sem AIS. Uma máscara de infraestrutura
  resolve as plataformas.
- **Associação só por posição:** usar também comprimento e orientação (SAR × AIS)
  diminui trocas entre navios próximos.
- **Escala:** para meses de AIS, mova a cinemática para SQL (window functions no
  PostGIS) ou use particionamento por dia.
- **Detecção por deep learning:** o próximo passo natural é treinar um detector
  (YOLO/Faster R-CNN) em datasets públicos de navios em SAR, como SSDD e
  xView3-SAR, e comparar com o CFAR no mesmo protocolo do módulo 05.

## Stack

Python · GeoPandas · Shapely · Rasterio · SciPy · PostGIS · SQLAlchemy · Streamlit · pydeck · Plotly
