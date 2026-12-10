-- Executado uma vez na criação do banco (docker-entrypoint-initdb.d) ou por postgis_io.init_db().
CREATE EXTENSION IF NOT EXISTS postgis;
