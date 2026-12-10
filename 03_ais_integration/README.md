# 03 · Integração AIS

```bash
python 03_ais_integration/run_ais_integration.py \
    --ais datasets/synthetic/ais_dma_format.csv \
    --detections outputs/02_detection/sar_detections.gpkg
```

| Arquivo | Função |
|---------|--------|
| `ais_io.py` | lê os formatos DMA, MarineCadastre e genérico e padroniza as colunas |
| `ais_cleaning.py` | 6 regras de limpeza com relatório de quantas mensagens cada uma removeu |
| `ais_sar_matching.py` | posição AIS no instante da cena e associação 1-para-1 com as detecções |
| `postgis_io.py` | carga no PostGIS e execução do SQL |
| `sql/02_postprocess.sql` | índices GiST, trajetórias `LINESTRINGM` e views (`v_cpa_pairs`, `v_dark_vessels`, ...) |

## Associação SAR × AIS

O AIS chega em intervalos irregulares e a imagem é um instante. Para cada
navio, o módulo:

1. busca mensagens a até ±30 min da cena;
2. **interpola** entre a última mensagem antes e a primeira depois. Sem um dos
   lados, faz **dead reckoning** com SOG/COG;
3. define uma incerteza de `50 m + fator × velocidade × Δt`;
4. resolve a associação com o **algoritmo húngaro**, com gate de
   `max_distance_m + incerteza`.

Detecção sem par vira `dark_candidate`. AIS sem par vai para
`ais_not_detected.csv`, que reúne navios pequenos demais, fora da faixa
imageada ou com posição errada.

## PostGIS

```bash
docker compose up -d db
python scripts/load_postgis.py
```

Consultas de exemplo:

```sql
-- encontros: ponto de maior aproximação entre trajetórias simultâneas
SELECT * FROM v_cpa_pairs ORDER BY dist_cpa_m LIMIT 10;

-- eventos a até 5 km de um ponto
SELECT event_type, mmsi, description FROM track_events
WHERE ST_DWithin(geometry::geography, ST_MakePoint(-46.30, -24.20)::geography, 5000);

-- detecções SAR sem AIS
SELECT * FROM v_dark_vessels;
```
