"""
How many of the buildings that existed in late 2022 have no overlapping building footprint
in mid 2023 / mid 2024? Whole cities, counted per city.

  1. download the 2022 footprints once per city (city polygon as AOI)
  2. download 2023 / 2024 footprints only in the ~5 km cells that contain a 2022 building
  3. a 2022 building is "missing" if no footprint of that date overlaps it

OSM data comes from the ohsome API v2 (OHSOME_TOKEN in .env); requests are cached in
data/osm/raw/, so reruns resume.
Output: outputs/neighborhood/city_building_loss.csv
"""
import hashlib
import math
import os
import time
from collections import deque
from io import BytesIO

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
from dotenv import load_dotenv
from shapely.geometry import mapping

from common.utils import PROJECT_ROOT, output_dir

load_dotenv()

# ---------------------------------------------------------------- config
PRE = "2022-12-31"  # late 2022 (same date as the city count script)
POSTS = ["2023-07-01", "2024-07-01"]
CITIES = ["Hatay", "Kahramanmaraş", "Kilis", "Osmaniye", "Malatya"]
CELL = 0.05  # degrees per API request (~5 km)
API_URL = os.getenv("OHSOME_API_URL", "https://api.heigit.org/ohsome-api/v2")
FILTER = "building=* and geometry:polygon"
BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "cities.gpkg"
OSM_DIR = PROJECT_ROOT / "data" / "osm"
AREA_CRS = "EPSG:32637"
SIMPLIFY = 0.0005  # degrees (~50 m) for the city polygons sent to the API
MIN_OVERLAP = 0.0  # share of the 2022 footprint that must be overlapped; 0 = any overlap
RATE_LIMIT, RATE_WINDOW = 15, 60.5  # at most 15 requests per 60 s (+0.5 s margin)
BLOCK = 10  # cells per side of one request batch (0.5 deg); saves API quota


# ---------------------------------------------------------------- ohsome
class TimedOut(RuntimeError):
    pass


_starts = deque(maxlen=RATE_LIMIT)  # start times of the last 15 requests


def throttle():
    """Requests may go out as fast as the server answers, but the next one waits until the
    oldest of the last 15 is RATE_WINDOW seconds old."""
    if len(_starts) == RATE_LIMIT:
        wait = RATE_WINDOW - (time.monotonic() - _starts[0])
        if wait > 0:
            time.sleep(wait)
    _starts.append(time.monotonic())


def _read(content: bytes) -> gpd.GeoDataFrame:
    try:
        gdf = gpd.read_parquet(BytesIO(content))
        if gdf.geometry.name != "geometry":
            gdf = gdf.rename_geometry("geometry")
    except Exception:
        df = pd.read_parquet(BytesIO(content))
        gdf = gpd.GeoDataFrame(df, geometry=shapely.from_wkb(df["geometry"]), crs="EPSG:4326")
    return gdf[["osm_type", "osm_id", "geometry"]]


def bbox_name(aoi):
    return "_".join(f"{v:.4f}" for v in aoi)


def cell_bbox(ix, iy):
    return [ix * CELL, iy * CELL, (ix + 1) * CELL, (iy + 1) * CELL]


def fetch(aoi, date, key, name=None, depth=0) -> gpd.GeoDataFrame:
    """Whole (unclipped) building polygons intersecting `aoi` at `date`.
    aoi is a bbox list [minx,miny,maxx,maxy] or a GeoJSON geometry dict. On timeout a bbox is
    split in four (up to 2 levels); a polygon raises TimedOut."""
    if name is None:
        name = bbox_name(aoi)
    cache = OSM_DIR / "raw" / date / f"{name}.parquet"
    if cache.exists():
        return _read(cache.read_bytes())

    timed_out = False
    for attempt in range(6):
        throttle()
        try:
            r = requests.post(
                f"{API_URL}/extraction/features.parquet",
                json={"aoi": aoi, "filter": FILTER, "time": date, "clip": False},
                headers={"authorization": key},
                timeout=300,
            )
        except requests.Timeout:
            timed_out = True
            break
        if r.status_code == 200:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(r.content)
            return _read(r.content)
        if r.status_code == 403:
            raise SystemExit(
                f"ohsome API answered 403: {r.text[:200]}\n"
                "Daily quota reached (free plan: 250 extraction requests/day, resets 24h after "
                "your first request). Progress is cached; rerun later."
            )
        if r.status_code == 429:
            time.sleep(15 * (attempt + 1))
            continue
        if r.status_code == 504:
            timed_out = True
            break
        r.raise_for_status()
    else:
        raise RuntimeError(f"rate limited too long for {name} at {date}")

    if isinstance(aoi, list) and depth < 2:
        x0, y0, x1, y1 = aoi
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        quads = [[x0, y0, xm, ym], [xm, y0, x1, ym], [x0, ym, xm, y1], [xm, ym, x1, y1]]
        return pd.concat([fetch(q, date, key, depth=depth + 1) for q in quads], ignore_index=True)
    raise TimedOut(f"request timed out for {name} at {date}")


def fetch_group(group, date, key) -> gpd.GeoDataFrame:
    """Buildings in several cells with ONE request (the cells as a MultiPolygon). On timeout
    the group is split in half."""
    geom = shapely.union_all([shapely.box(*cell_bbox(*c)) for c in group])
    name = "batch_" + hashlib.md5(str(sorted(group)).encode()).hexdigest()[:12]
    try:
        return fetch(mapping(geom), date, key, name=name)
    except TimedOut:
        if len(group) == 1:
            return fetch(cell_bbox(*group[0]), date, key)
        half = len(group) // 2
        return pd.concat(
            [fetch_group(group[:half], date, key), fetch_group(group[half:], date, key)],
            ignore_index=True,
        )


def fetch_cells(cells, date, key) -> gpd.GeoDataFrame:
    """Buildings in `cells`. Cells already cached are read from disk; the rest are requested
    in batches of neighbouring cells instead of one request per cell."""
    parts, todo = [], []
    for c in cells:
        cache = OSM_DIR / "raw" / date / f"{bbox_name(cell_bbox(*c))}.parquet"
        if cache.exists():
            parts.append(_read(cache.read_bytes()))
        else:
            todo.append(c)
    blocks = {}
    for c in todo:
        blocks.setdefault((c[0] // BLOCK, c[1] // BLOCK), []).append(c)
    print(f"{date}: {len(cells) - len(todo)} cells cached, {len(todo)} to download in {len(blocks)} requests")
    for n, group in enumerate(blocks.values(), 1):
        parts.append(fetch_group(group, date, key))
        print(f"{date}: batch {n}/{len(blocks)}")
    return pd.concat(parts, ignore_index=True)


def city_buildings(city, geom, date, key) -> gpd.GeoDataFrame:
    """All buildings of one city at `date`: one request with the city polygon, or, if that
    times out, one request per cell covering the polygon."""
    try:
        return fetch(mapping(geom), date, key, name=f"city_{city}")
    except TimedOut:
        x0, y0, x1, y1 = geom.bounds
        parts = []
        for ix in range(math.floor(x0 / CELL), math.floor(x1 / CELL) + 1):
            for iy in range(math.floor(y0 / CELL), math.floor(y1 / CELL) + 1):
                aoi = [ix * CELL, iy * CELL, (ix + 1) * CELL, (iy + 1) * CELL]
                if shapely.box(*aoi).intersects(geom):
                    parts.append(fetch(aoi, date, key))
        return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- overlap
def cells_touched(bounds: pd.DataFrame):
    """All grid cells touched by the bounding box of any building."""
    cells = set()
    for x0, y0, x1, y1 in bounds[["minx", "miny", "maxx", "maxy"]].itertuples(index=False):
        for ix in range(math.floor(x0 / CELL), math.floor(x1 / CELL) + 1):
            for iy in range(math.floor(y0 / CELL), math.floor(y1 / CELL) + 1):
                cells.add((ix, iy))
    return sorted(cells)


def overlapped(b22: gpd.GeoDataFrame, later: gpd.GeoDataFrame) -> set:
    """Index labels of b22 rows that overlap at least one footprint in `later`."""
    pairs = gpd.sjoin(b22[["geometry"]], later[["geometry"]], predicate="intersects", how="inner")
    if pairs.empty:
        return set()
    a = b22.geometry.loc[pairs.index].to_numpy()
    b = later.geometry.loc[pairs["index_right"]].to_numpy()
    share = shapely.area(shapely.intersection(a, b)) / shapely.area(a)
    return set(pairs.index[share > MIN_OVERLAP])


# ---------------------------------------------------------------- main
def main():
    key = os.getenv("OHSOME_TOKEN")
    if not key:
        raise SystemExit("Set OHSOME_TOKEN in .env (free key: https://account.heigit.org/signup)")
    if not BOUNDARIES.exists():
        raise SystemExit(f"{BOUNDARIES} not found")

    cities = gpd.read_file(BOUNDARIES).to_crs("EPSG:4326")
    cities = cities[cities["city"].isin(CITIES)].set_index("city")

    # ---- 1. 2022 buildings, whole cities
    parts = []
    for city in CITIES:
        geom = cities.loc[city, "geometry"].simplify(SIMPLIFY, preserve_topology=True)
        g = city_buildings(city, geom, PRE, key)
        g = gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:4326").assign(city=city)
        parts.append(g)
        print(f"{PRE} {city}: {len(g)} buildings")
    b22 = pd.concat(parts, ignore_index=True).drop_duplicates(["osm_type", "osm_id"])
    b22 = gpd.GeoDataFrame(b22, geometry="geometry", crs="EPSG:4326").reset_index(drop=True)

    # ---- 2. cells that contain a 2022 building
    cells = cells_touched(b22.bounds)
    print(f"{len(b22)} buildings in 2022 -> {len(cells)} cells x {len(POSTS)} dates to download")

    b22 = b22.to_crs(AREA_CRS)
    b22["geometry"] = shapely.make_valid(b22.geometry.to_numpy())

    # ---- 3. which 2022 buildings have no overlapping footprint later
    missing = {}
    for date in POSTS:
        pieces = [fetch_cells(cells, date, key)]
        later = pd.concat(pieces, ignore_index=True).drop_duplicates(["osm_type", "osm_id"])
        later = gpd.GeoDataFrame(later, geometry="geometry").set_crs("EPSG:4326", allow_override=True)
        later = later.to_crs(AREA_CRS).reset_index(drop=True)
        later["geometry"] = shapely.make_valid(later.geometry.to_numpy())
        missing[date] = ~b22.index.isin(list(overlapped(b22, later)))
        print(f"{date}: {int(missing[date].sum())} of {len(b22)} 2022 buildings without overlap")

    # ---- table
    rows = []
    for city in CITIES:
        sel = (b22["city"] == city).to_numpy()
        n = int(sel.sum())
        row = {"city_name": city, f"count_{PRE[:4]}": n}
        for d in POSTS:
            m = int((missing[d] & sel).sum())
            row[f"missing_{d[:4]}"] = m
            row[f"missing_{d[:4]}_pct"] = 100 * m / n if n else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    out = output_dir("neighborhood") / "city_building_loss.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print("saved ->", out)


if __name__ == "__main__":
    main()