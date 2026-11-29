"""
Script 1: number of OSM buildings per city (whole city area) before / after the earthquake (late 2022, mid 2023, mid 2024).

Uses the ohsome API v2 stats endpoint (needs a free API key in OHSOME_TOKEN, loaded from .env).
City polygons are read from data/boundaries/cities.gpkg (created by the earlier tile analysis).
Output: outputs/neighborhood/city_building_counts.csv
"""
import datetime as dt
import os
import time

import geopandas as gpd
import pandas as pd
import requests
from dotenv import load_dotenv
from shapely.geometry import mapping

from common.utils import PROJECT_ROOT, output_dir

load_dotenv()

# ---------------------------------------------------------------- config
PRE = "2022-12-31"  # late 2022, before the earthquake
POSTS = ["2023-07-01", "2024-07-01"]  # mid 2023, mid 2024
CITIES = ["Hatay", "Kahramanmaraş", "Kilis", "Osmaniye", "Malatya"]
API_URL = os.getenv("OHSOME_API_URL", "https://api.heigit.org/ohsome-api/v2")
FILTER = "building=* and geometry:polygon"
BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "cities.gpkg"
SIMPLIFY = 0.0005  # degrees (~50 m); keeps the request body small


def count_buildings(geom, key, date):
    """Number of buildings inside `geom` at `date`."""
    end = (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()
    body = {
        "filter": FILTER,
        "aoi": mapping(geom),
        "time": {"start": date, "end": end, "interval": "P1D"},  # first snapshot = `date`
    }
    for attempt in range(5):
        try:
            r = requests.post(
                f"{API_URL}/stats/features/count.json",
                json=body,
                headers={"Authorization": key},
                timeout=240,
            )
        except requests.Timeout:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code in (429, 504):
            time.sleep(15 * (attempt + 1))
            continue
        r.raise_for_status()
        res = r.json()["result"]
        return dict(zip((t[:10] for t in res["timestamp"]), res["value"]))[date]
    raise RuntimeError("ohsome API did not answer (rate limit or timeout)")


def main():
    key = os.getenv("OHSOME_TOKEN")
    if not key:
        raise SystemExit("Set OHSOME_TOKEN in .env (free key: https://account.heigit.org/signup)")
    if not BOUNDARIES.exists():
        raise SystemExit(f"{BOUNDARIES} not found")

    cities = gpd.read_file(BOUNDARIES).to_crs("EPSG:4326")
    cities = cities[cities["city"].isin(CITIES)].set_index("city")

    rows = []
    for city in CITIES:
        geom = cities.loc[city, "geometry"].simplify(SIMPLIFY, preserve_topology=True)
        prev_date, prev = PRE, count_buildings(geom, key, PRE)
        row = {"city_name": city, f"count_{PRE[:4]}": prev}
        for d in POSTS:
            cur = count_buildings(geom, key, d)
            diff = prev - cur  # earlier minus later, vs the previous date
            row[f"count_{d[:4]}"] = cur
            row[f"difference_{prev_date[:4]}_{d[:4]}"] = diff
            row[f"percentage_{prev_date[:4]}_{d[:4]}"] = 100 * diff / prev if prev else float("nan")
            prev_date, prev = d, cur
        rows.append(row)
        print(row)

    df = pd.DataFrame(rows)
    out = output_dir("neighborhood") / "city_building_counts.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print("saved ->", out)


if __name__ == "__main__":
    main()