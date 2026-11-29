"""
Share of "white" (collapsed) ground-truth area per city.

For every data/tifs/<split>_<i>_label.tif:
  - count white pixels and total pixels of the whole tile
  - assign the tile to the city whose boundary contains the tile centre
City percentage = white pixels / all pixels of the tiles assigned to that city.
Results -> outputs/neighborhood/city_collapse_percentage.csv (+ tile_assignments.csv, tile_percentages.csv)
"""
import unicodedata
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box

from common.utils import PROJECT_ROOT, output_dir

# ---------------------------------------------------------------- config
WHITE_VALUE = 255  # value of "white" in a single-band label. Use 1 if labels are 0/1.
SPLITS = {"train": 404, "test": 38, "val": 44}  # 0-403, 0-37, 0-43
TIF_DIR = PROJECT_ROOT / "data" / "tifs"
BOUNDARY_CACHE = PROJECT_ROOT / "data" / "boundaries" / "cities.gpkg"

# province-level boundaries from geoBoundaries (gbOpen, Turkey ADM1)
BOUNDARY_URL = (
    "https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/main/"
    "releaseData/gbOpen/TUR/ADM1/geoBoundaries-TUR-ADM1.geojson"
)
BOUNDARY_RAW = PROJECT_ROOT / "data" / "boundaries" / "TUR_ADM1.geojson"
CITIES = ["Adıyaman", "Gaziantep", "Hatay", "Kahramanmaraş", "Kilis", "Osmaniye", "Malatya"]


# ---------------------------------------------------------------- boundaries
def _norm(name: str) -> str:
    """Lowercase, strip Turkish diacritics (ı, ş, ğ, ...) so spellings match."""
    name = name.replace("ı", "i").replace("İ", "I")
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    return name.lower().replace(" province", "").strip()


def load_boundaries() -> gpd.GeoDataFrame:
    """The seven city polygons (EPSG:4326), cached after first use."""
    if BOUNDARY_CACHE.exists():
        return gpd.read_file(BOUNDARY_CACHE)

    if not BOUNDARY_RAW.exists():
        BOUNDARY_RAW.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", BOUNDARY_URL)
        urllib.request.urlretrieve(BOUNDARY_URL, BOUNDARY_RAW)
    prov = gpd.read_file(BOUNDARY_RAW)
    if prov.crs is None:
        prov = prov.set_crs("EPSG:4326")
    prov = prov.to_crs("EPSG:4326")
    prov["key"] = prov["shapeName"].map(_norm)

    rows = []
    for city in CITIES:
        match = prov[prov["key"] == _norm(city)]
        if match.empty:
            raise ValueError(f"{city} not found. Available: {sorted(prov['shapeName'])}")
        rows.append({"city": city, "geometry": match.geometry.iloc[0]})
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    gdf.to_file(BOUNDARY_CACHE, driver="GPKG")
    return gdf


# ---------------------------------------------------------------- helpers
def white_mask(arr: np.ndarray) -> np.ndarray:
    """arr: (bands, H, W) -> boolean (H, W) of white pixels."""
    if arr.shape[0] == 1:
        return arr[0] == WHITE_VALUE
    return (arr[:3] == 255).all(axis=0)  # RGB white; alpha band ignored


def tif_paths():
    """All <split>_<i>_label.tif files under TIF_DIR (incl. train/test/val subfolders), ordered train, test, val."""
    print("looking for tifs in:", TIF_DIR.resolve())
    if not TIF_DIR.is_dir():
        raise FileNotFoundError(
            f"{TIF_DIR.resolve()} does not exist. Check PROJECT_ROOT in utils.py "
            f"(currently {PROJECT_ROOT.resolve()})."
        )
    found = []
    for split in SPLITS:
        found += sorted(
            TIF_DIR.rglob(f"{split}_*_label.tif"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
    if not found:
        examples = [p.name for p in list(TIF_DIR.iterdir())[:10]]
        raise FileNotFoundError(
            f"No '<split>_<i>_label.tif' files in {TIF_DIR.resolve()}. "
            f"First entries there: {examples}"
        )
    print(f"found {len(found)} tifs")
    return found


# ---------------------------------------------------------------- main
def main():
    cities = load_boundaries()
    crs_cache = {}  # tile crs -> city gdf reprojected

    tile_rows = []
    for k, path in enumerate(tif_paths()):
        with rasterio.open(path) as src:
            arr = src.read()
            if k == 0:
                print("first file unique values:", np.unique(arr)[:10], "| shape", arr.shape)
            white = white_mask(arr)
            n_white, n_pixels = int(white.sum()), white.size

            if src.crs not in crs_cache:
                crs_cache[src.crs] = cities.to_crs(src.crs)
            center = box(*src.bounds).centroid

            # a tile belongs to the city that contains its centre point (one city per tile)
            city = None
            for _, row in crs_cache[src.crs].iterrows():
                if row.geometry.contains(center):
                    city = row["city"]
                    break

        tile_rows.append(
            {"file": path.name, "city": city, "white_pixels": n_white, "pixels": n_pixels}
        )

    tiles = pd.DataFrame(tile_rows)

    rows = []
    for c in CITIES:
        t = tiles[tiles["city"] == c]
        rows.append(
            {
                "city": c,
                "percentage": 100 * t["white_pixels"].sum() / t["pixels"].sum() if len(t) else np.nan,
                "number_of_images": len(t),
            }
        )
    rows.append(
        {
            "city": "TOTAL",
            "percentage": 100 * tiles["white_pixels"].sum() / tiles["pixels"].sum(),
            "number_of_images": len(tiles),
        }
    )
    df = pd.DataFrame(rows)

    out_dir = output_dir("neighborhood")
    df.to_csv(out_dir / "city_collapse_percentage.csv", index=False)
    tiles.to_csv(out_dir / "tile_assignments.csv", index=False)  # per-tile audit trail

    per_tile = pd.DataFrame(
        {
            "tile_name": tiles["file"].str.replace("_label.tif", "", regex=False),
            "percentage": 100 * tiles["white_pixels"] / tiles["pixels"],
        }
    )
    per_tile.to_csv(out_dir / "tile_percentages.csv", index=False)
    print(df.to_string(index=False))
    print("tiles outside all seven cities:", int(tiles["city"].isna().sum()))
    print("saved ->", out_dir)


if __name__ == "__main__":
    main()