# 04 · Rastreamento de embarcações

```bash
python 04_vessel_tracking/run_tracking.py --ais outputs/03_ais/ais_clean.parquet
streamlit run 04_vessel_tracking/dashboard/app.py
```

## Trajetórias e cinemática (`trajectories.py`)

| Campo | Cálculo |
|-------|---------|
| `track_id` | MMSI + segmento; um segmento novo começa após lacuna > 30 min ou salto > 60 nós |
| `speed_kn` | distância haversine / Δt |
| `bearing_deg` | rumo geodésico inicial entre pontos consecutivos |
| `course_deg` | COG reportado quando o navio anda (≥ 1 nó); senão, o rumo calculado |
| `course_smooth` | média circular do rumo numa janela centrada de 4 min (evita o problema 359° → 1°) |
| `course_change`, `turn_rate_deg_min` | diferença angular assinada; positivo = boreste |

## Eventos (`events.py`)

| Evento | Regra (parâmetros em `config.yaml → tracking`) |
|--------|-----------------------------------------------|
| `turn` | \|Δrumo suavizado\| > 35° em 10 min, com o navio a ≥ 3 nós |
| `stop` | velocidade mediana < 0,7 nó por ≥ 30 min; zona = porto, fundeadouro ou mar |
| `loitering` | < 4 nós por ≥ 60 min num raio ≤ 3 km, fora de zonas portuárias |
| `ais_gap` | ≥ 60 min sem mensagens com o navio no mar, longe da borda da AOI |
| `encounter` | 2 navios a ≤ 500 m, ambos < 2 nós, por ≥ 30 min, fora do porto (trajetórias reamostradas a cada 5 min e cKDTree) |

## Dashboard (`dashboard/app.py`)

- **Mapa:** trajetórias coloridas por navio, eventos, detecções SAR (verde = com
  AIS, vermelho = sem AIS), zonas portuárias e máscara de terra.
- **Replay:** `TripsLayer` com controle de tempo. As detecções SAR aparecem
  quando o replay passa pelo horário da cena.
- **Navio:** velocidade reportada × calculada, rumo suavizado com os giros
  destacados, mini-mapa e lista de eventos.
- **Eventos:** contagem, linha do tempo, tabela e download em CSV. Com PostGIS,
  mostra também os CPAs.
- **SAR × AIS:** quicklook com as detecções, candidatos a dark vessel e AIS não
  detectado.
- **Qualidade dos dados:** relatório de limpeza do AIS e métricas do detector.

A barra lateral alterna entre **Arquivos** (`outputs/`) e **PostGIS**
(`MARITIME_DB_URL`).
