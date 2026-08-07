"""Create a Hanoi-only GBA height reference cache for the LOD1 pipeline.

The cache contains geometry plus ``gba_height``. It is never an output footprint
source; ``generate_legacy_data.py`` uses it only to fill missing heights.
"""

import json
import os

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import requests
from shapely.geometry import shape

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_BOUNDARY = os.path.join(SCRIPT_DIR, "../data/inputs/hanoi_center_area.geojson")
GBA_URL = os.environ.get(
    "GBA_SOURCE_URL",
    "https://data.source.coop/tge-labs/globalbuildingatlas-lod1/e105_n25_e110_n20.parquet",
)
SOURCE_PARQUET = os.environ.get(
    "GBA_SOURCE_PARQUET", os.path.join(SCRIPT_DIR, "../cache/e105_n25_e110_n20.parquet")
)
OUTPUT_PARQUET = os.environ.get(
    "GBA_HEIGHT_OUTPUT", os.path.join(SCRIPT_DIR, "../data/inputs/gba_hanoi_height_reference.parquet")
)
HEIGHT_COLUMNS = ("height", "height_m", "height_mean", "height_avg", "estimated_height")


def download_file(url, destination):
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    print(f"Downloading GBA source to {destination}...")
    temporary_path = f"{destination}.part"
    with requests.get(url, headers={"User-Agent": "Hanoi-LOD1-Buildings/1.0"}, stream=True) as response:
        response.raise_for_status()
        with open(temporary_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
    os.replace(temporary_path, destination)


def load_bbox():
    with open(INPUT_BOUNDARY, "r") as file:
        return shape(json.load(file)["features"][0]["geometry"]).bounds


def geometry_from_frame(frame):
    values = frame["geometry"]
    if isinstance(values.iloc[0], bytes):
        return gpd.GeoSeries.from_wkb(values)
    return gpd.GeoSeries.from_wkt(values)


def main():
    if not os.path.exists(SOURCE_PARQUET) or os.path.getsize(SOURCE_PARQUET) == 0:
        download_file(GBA_URL, SOURCE_PARQUET)
    minx, miny, maxx, maxy = load_bbox()
    parquet_file = pq.ParquetFile(SOURCE_PARQUET)
    height_column = next((name for name in HEIGHT_COLUMNS if name in parquet_file.schema.names), None)
    if height_column is None:
        raise ValueError(
            f"No supported GBA height column found. Available columns: {parquet_file.schema.names}"
        )

    clipped_batches = []
    for batch in parquet_file.iter_batches(batch_size=50000, columns=["geometry", height_column]):
        frame = batch.to_pandas()
        if frame.empty:
            continue
        gdf = gpd.GeoDataFrame(frame, geometry=geometry_from_frame(frame), crs="EPSG:4326")
        clipped = gdf.cx[minx:maxx, miny:maxy]
        if not clipped.empty:
            clipped_batches.append(clipped[["geometry", height_column]])
    if not clipped_batches:
        raise RuntimeError("No GBA features intersect the Hanoi boundary.")

    output = gpd.GeoDataFrame(pd.concat(clipped_batches, ignore_index=True), crs="EPSG:4326")
    output = output.rename(columns={height_column: "gba_height"})
    output["gba_height"] = pd.to_numeric(output["gba_height"], errors="coerce")
    output = output[output["gba_height"].between(2, 120)]
    os.makedirs(os.path.dirname(OUTPUT_PARQUET), exist_ok=True)
    output.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"Saved {len(output)} GBA height references to {OUTPUT_PARQUET}")


if __name__ == "__main__":
    main()
