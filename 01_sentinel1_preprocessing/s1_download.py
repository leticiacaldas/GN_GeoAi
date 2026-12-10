"""Busca e download de cenas Sentinel-1 GRD via ASF (Alaska Satellite Facility).

Requer conta gratuita no NASA Earthdata (https://urs.earthdata.nasa.gov) e o pacote
`asf_search`. As credenciais são lidas das variáveis de ambiente
EARTHDATA_USER e EARTHDATA_PASS — nunca as coloque no código.

Alternativa: Copernicus Data Space Ecosystem (https://dataspace.copernicus.eu),
que também oferece GRD e produtos já processados.

Exemplos:
    python 01_sentinel1_preprocessing/s1_download.py --start 2026-03-01 --end 2026-03-31 --list
    python 01_sentinel1_preprocessing/s1_download.py --start 2026-03-01 --end 2026-03-31 --max 2
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bootstrap import load_config, resolve  # noqa: E402


def search(bbox, start: str, end: str, beam="IW", level="GRD_HD", max_results=50):
    import asf_search as asf
    lon0, lat0, lon1, lat1 = bbox
    wkt = f"POLYGON(({lon0} {lat0},{lon1} {lat0},{lon1} {lat1},{lon0} {lat1},{lon0} {lat0}))"
    return asf.geo_search(platform=[asf.PLATFORM.SENTINEL1], intersectsWith=wkt, start=start, end=end,
                          processingLevel=level, beamMode=beam, maxResults=max_results)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--max", type=int, default=1, help="quantas cenas baixar")
    ap.add_argument("--list", action="store_true", help="apenas lista, sem baixar")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    results = search(cfg["aoi"]["bbox"], args.start, args.end)
    print(f"{len(results)} cenas encontradas")
    for r in results:
        p = r.properties
        print(f"  {p['startTime']}  {p['fileID']}  órbita {p.get('pathNumber')} {p.get('flightDirection')}")
    if args.list or not results:
        return

    import asf_search as asf
    user, pwd = os.environ.get("EARTHDATA_USER"), os.environ.get("EARTHDATA_PASS")
    if not (user and pwd):
        sys.exit("Defina EARTHDATA_USER e EARTHDATA_PASS para baixar.")
    session = asf.ASFSession().auth_with_creds(user, pwd)
    out = resolve(cfg["paths"]["raw"])
    out.mkdir(parents=True, exist_ok=True)
    results[: args.max].download(path=str(out), session=session)
    print(f"Download concluído em {out}")


if __name__ == "__main__":
    main()
