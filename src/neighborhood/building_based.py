"""
Collapsed area / building cover area, only for the areas covered by the label tifs.

  collapsed area  = white pixels (already saved in outputs/neighborhood/tile_assignments.csv)
                    x pixel area (from the tif header)
  building area   = OSM building footprints clipped to the tif       (mid 2023 and mid 2024)

OSM data comes from the ohsome API v2 (OHSOME_TOKEN in .env). Buildings are downloaded per
~5 km grid cell that touches a tif, cached in data/osm/raw/, so reruns resume.

Outputs (outputs/neighborhood/)
  collapse_building_ratio_city.csv
  collapse_building_ratio_tile.csv
  figures/<city>_<tile>.png      tif | OSM buildings mid 2023 | OSM buildings mid 2024
"""
import math
import os
import time
from io import BytesIO

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import shapely
from dotenv import load_dotenv
from rasterio.warp import transform_bounds
from shapely.geometry import box

from common.utils import PROJECT_ROOT, output_dir
from neighborhood.pixel_based import tif_paths, white_mask  # same definition of "white"

load_dotenv()

# ---------------------------------------------------------------- config
DATES = ["2023-07-01", "2024-07-01"]  # mid 2023, mid 2024
CITIES = ["Hatay", "Kahramanmaraş", "Kilis", "Osmaniye", "Malatya"]
CELL = 0.05  # degrees per API request (~5 km)
API_URL = os.getenv("OHSOME_API_URL", "https://api.heigit.org/ohsome-api/v2")
FILTER = "building=* and geometry:polygon"
OSM_DIR = PROJECT_ROOT / "data" / "osm"
AREA_CRS = "EPSG:32637"
TILE_TABLE = output_dir("neighborhood") / "tile_assignments.csv"  # file, city, white_pixels, pixels


# ---------------------------------------------------------------- tiles
def read_tiles() -> gpd.GeoDataFrame:
    """One row per tif inside one of the cities. White pixel counts come from the saved table;
    the tifs are only opened for their header (bounds, pixel size), no pixel data is read."""
    if not TILE_TABLE.exists():
        raise SystemExit(f"{TILE_TABLE} not found")
    df = pd.read_csv(TILE_TABLE)
    need = {"file", "city", "white_pixels"}
    if not need <= set(df.columns):
        raise SystemExit(f"{TILE_TABLE.name} has columns {list(df.columns)}, need {sorted(need)}")
    df = df[df["city"].isin(CITIES)]

    paths = {p.name: p for p in tif_paths()}
    rows = []
    for r in df.itertuples():
        with rasterio.open(paths[r.file]) as src:
            if not src.crs.is_projected:
                raise SystemExit(f"{r.file}: CRS {src.crs} is not projected, cannot compute areas")
            pixel_area = abs(src.transform.a * src.transform.e)
            b4326 = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            poly = gpd.GeoSeries([box(*src.bounds)], crs=src.crs).to_crs(AREA_CRS).iloc[0]
        rows.append(
            {
                "tile_name": r.file.replace("_label.tif", ""),
                "city": r.city,
                "collapsed_area_m2": r.white_pixels * pixel_area,
                "path": paths[r.file],
                "bounds4326": b4326,
                "geometry": poly,
            }
        )
    print(f"{len(rows)} tiles in the five cities")
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=AREA_CRS)


def grid_cells(bounds_list):
    cells = set()
    for x0, y0, x1, y1 in bounds_list:
        for ix in range(math.floor(x0 / CELL), math.floor(x1 / CELL) + 1):
            for iy in range(math.floor(y0 / CELL), math.floor(y1 / CELL) + 1):
                cells.add((ix, iy))
    return sorted(cells)


# ---------------------------------------------------------------- ohsome
def _read(content: bytes) -> gpd.GeoDataFrame:
    try:
        gdf = gpd.read_parquet(BytesIO(content))
        if gdf.geometry.name != "geometry":  # the API names the geometry column differently
            gdf = gdf.rename_geometry("geometry")
    except Exception:  # plain parquet with a WKB geometry column
        df = pd.read_parquet(BytesIO(content))
        gdf = gpd.GeoDataFrame(df, geometry=shapely.from_wkb(df["geometry"]), crs="EPSG:4326")
    return gdf[["osm_type", "osm_id", "geometry"]]


def fetch(aoi, date, key, depth=0) -> gpd.GeoDataFrame:
    """Whole (unclipped) building polygons in aoi=[minx,miny,maxx,maxy] at `date`.
    On timeout the aoi is split in four (up to 2 levels)."""
    cache = OSM_DIR / "raw" / date / ("_".join(f"{v:.4f}" for v in aoi) + ".parquet")
    if cache.exists():
        return _read(cache.read_bytes())

    timed_out = False
    for attempt in range(6):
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
        if r.status_code == 429:
            time.sleep(15 * (attempt + 1))
            continue
        if r.status_code == 504:
            timed_out = True
            break
        r.raise_for_status()
    else:
        raise RuntimeError(f"rate limited too long for aoi {aoi} at {date}")

    if timed_out and depth < 2:
        x0, y0, x1, y1 = aoi
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        quads = [[x0, y0, xm, ym], [xm, y0, x1, ym], [x0, ym, xm, y1], [xm, ym, x1, y1]]
        return pd.concat([fetch(q, date, key, depth + 1) for q in quads], ignore_index=True)
    raise RuntimeError(f"request timed out for aoi {aoi} at {date}")


def building_area(buildings: gpd.GeoDataFrame, poly) -> float:
    """Area (m2) covered by buildings inside `poly`; overlapping footprints counted once."""
    idx = buildings.sindex.query(poly, predicate="intersects")
    if len(idx) == 0:
        return 0.0
    geoms = shapely.make_valid(buildings.geometry.iloc[idx].to_numpy())
    return float(shapely.intersection(shapely.union_all(geoms), poly).area)


# ---------------------------------------------------------------- figures
def save_figures(tiles, buildings, out_dir):
    """One figure per city (its tile with the most collapsed area): tif | buildings per date."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = tiles.loc[tiles.groupby("city")["collapsed_area_m2"].idxmax()]
    for row in picks.itertuples():
        with rasterio.open(row.path) as src:
            white = white_mask(src.read())
            crs, bb = src.crs, src.bounds
        fig, axes = plt.subplots(1, 1 + len(DATES), figsize=(5 * (1 + len(DATES)), 5))
        axes[0].imshow(white, cmap="gray", extent=(bb.left, bb.right, bb.bottom, bb.top), interpolation="nearest")
        axes[0].set_title("tif (white = collapsed)")
        for ax, d in zip(axes[1:], DATES):
            sub = buildings[d].clip(row.geometry)
            ax.set_facecolor("black")
            if len(sub):
                sub.to_crs(crs).plot(ax=ax, color="tab:orange")
            ax.set_title(f"OSM buildings {d}")
        for ax in axes:
            ax.set_xlim(bb.left, bb.right)
            ax.set_ylim(bb.bottom, bb.top)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{row.city} - {row.tile_name}")
        fig.savefig(out_dir / f"{row.city}_{row.tile_name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    key = os.getenv("OHSOME_TOKEN")
    if not key:
        raise SystemExit("Set OHSOME_TOKEN in .env (free key: https://account.heigit.org/signup)")

    tiles = read_tiles()
    cells = grid_cells(tiles["bounds4326"])
    print(f"{len(cells)} cells x {len(DATES)} dates to download")

    buildings = {}
    for date in DATES:
        parts = []
        for i, (ix, iy) in enumerate(cells):
            aoi = [ix * CELL, iy * CELL, (ix + 1) * CELL, (iy + 1) * CELL]
            parts.append(fetch(aoi, date, key))
            if i % 20 == 0:
                print(f"{date}: cell {i + 1}/{len(cells)}")
        b = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry")
        b = b.drop_duplicates(["osm_type", "osm_id"]).set_crs("EPSG:4326", allow_override=True)
        b = b.to_crs(AREA_CRS)
        buildings[date] = b
        tiles[f"building_area_m2_{date[:4]}"] = [building_area(b, g) for g in tiles.geometry]
        print(f"{date}: {len(b)} buildings downloaded")

    years = [d[:4] for d in DATES]

    def add_ratios(df):
        for y in years:
            df[f"collapse_ratio_{y}_pct"] = (
                100 * df["collapsed_area_m2"] / df[f"building_area_m2_{y}"].replace(0, np.nan)
            )
        return df

    area_cols = ["collapsed_area_m2"] + [f"building_area_m2_{y}" for y in years]

    # ---- per tile
    per_tile = add_ratios(tiles[["tile_name", "city"] + area_cols].copy())

    # ---- per city (+ total)
    per_city = tiles.groupby("city")[area_cols].sum().reindex(CITIES)
    per_city.insert(0, "number_of_images", tiles.groupby("city").size().reindex(CITIES).fillna(0).astype(int))
    total = per_city.sum().to_frame("TOTAL").T
    per_city = add_ratios(pd.concat([per_city, total])).rename_axis("city").reset_index()

    out = output_dir("neighborhood")
    per_tile.to_csv(out / "collapse_building_ratio_tile.csv", index=False)
    per_city.to_csv(out / "collapse_building_ratio_city.csv", index=False)
    print(per_city.to_string(index=False))

    save_figures(tiles, buildings, output_dir("neighborhood", "figures"))
    print("saved ->", out)


if __name__ == "__main__":
    main()