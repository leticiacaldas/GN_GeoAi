-- Pós-processamento executado depois que o Python carrega as tabelas base:
--   ais_positions, sar_detections, track_points, track_segments, track_events
-- Cria índices, trajetórias com medida temporal (LINESTRINGM) e views analíticas.
-- O CRS métrico é substituído pelo Python ({metric_srid}).

-- ---------------------------------------------------------------- índices
CREATE INDEX IF NOT EXISTS ais_positions_geom_gix   ON ais_positions  USING GIST (geometry);
CREATE INDEX IF NOT EXISTS ais_positions_mmsi_ts_ix ON ais_positions  (mmsi, timestamp);
CREATE INDEX IF NOT EXISTS sar_detections_geom_gix  ON sar_detections USING GIST (geometry);
CREATE INDEX IF NOT EXISTS track_points_geom_gix    ON track_points   USING GIST (geometry);
CREATE INDEX IF NOT EXISTS track_points_track_ix    ON track_points   (track_id, timestamp);
CREATE INDEX IF NOT EXISTS track_segments_geom_gix  ON track_segments USING GIST (geometry);
CREATE INDEX IF NOT EXISTS track_events_geom_gix    ON track_events   USING GIST (geometry);

-- ---------------------------------------------------------------- trajetórias com tempo (M = epoch)
-- Uma LINESTRINGM permite usar as funções de trajetória do PostGIS:
-- ST_IsValidTrajectory, ST_ClosestPointOfApproach, ST_DistanceCPA, ST_CPAWithin.
DROP TABLE IF EXISTS tracks_m CASCADE;
CREATE TABLE tracks_m AS
SELECT track_id,
       mmsi,
       MIN(timestamp) AS t_start,
       MAX(timestamp) AS t_end,
       COUNT(*)       AS n_points,
       ST_Transform(
         ST_MakeLine(ST_SetSRID(ST_MakePointM(lon, lat, EXTRACT(EPOCH FROM timestamp)), 4326)
                     ORDER BY timestamp),
         {metric_srid}) AS geom
FROM track_points
GROUP BY track_id, mmsi
HAVING COUNT(*) >= 2;

CREATE INDEX tracks_m_geom_gix ON tracks_m USING GIST (geom);
ALTER TABLE tracks_m ADD PRIMARY KEY (track_id);

-- ---------------------------------------------------------------- views
-- Validade das trajetórias (M estritamente crescente)
CREATE OR REPLACE VIEW v_track_validity AS
SELECT track_id, mmsi, n_points, ST_IsValidTrajectory(geom) AS is_valid_trajectory
FROM tracks_m;

-- Ponto de maior aproximação (CPA) entre pares de trajetórias simultâneas a até 2 km
CREATE OR REPLACE VIEW v_cpa_pairs AS
SELECT a.track_id AS track_a, b.track_id AS track_b,
       a.mmsi     AS mmsi_a,  b.mmsi     AS mmsi_b,
       to_timestamp(ST_ClosestPointOfApproach(a.geom, b.geom)) AS t_cpa,
       ROUND(ST_DistanceCPA(a.geom, b.geom)::numeric, 1)       AS dist_cpa_m
FROM tracks_m a
JOIN tracks_m b
  ON a.mmsi < b.mmsi
 AND a.t_start < b.t_end AND b.t_start < a.t_end
 AND ST_DWithin(a.geom, b.geom, 2000)
WHERE ST_DistanceCPA(a.geom, b.geom) IS NOT NULL;

-- Candidatos a dark vessel (detecção SAR sem AIS)
CREATE OR REPLACE VIEW v_dark_vessels AS
SELECT detection_id, scene_time, length_m, peak_db, lon, lat, geometry
FROM sar_detections
WHERE status = 'dark_candidate';

-- Resumo por navio
CREATE OR REPLACE VIEW v_vessel_summary AS
SELECT p.mmsi,
       MAX(p.name)                         AS name,
       MAX(p.ship_type)                    AS ship_type,
       COUNT(*)                            AS n_positions,
       MIN(p.timestamp)                    AS first_seen,
       MAX(p.timestamp)                    AS last_seen,
       ROUND(AVG(p.speed_kn)::numeric, 2)  AS mean_speed_kn,
       ROUND(MAX(p.speed_kn)::numeric, 2)  AS max_speed_kn,
       (SELECT COUNT(*) FROM track_events e WHERE e.mmsi = p.mmsi) AS n_events
FROM track_points p
GROUP BY p.mmsi;

-- Eventos dentro de um raio (exemplo de consulta espacial parametrizável):
--   SELECT * FROM track_events
--   WHERE ST_DWithin(geometry::geography, ST_MakePoint(-46.30, -24.20)::geography, 5000);
