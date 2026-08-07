import geopandas as gpd
import requests
import os
import pyarrow.parquet as pq
import pandas as pd

# Configuration
OVERTURE_URL = os.environ.get("OVERTURE_BUILDINGS_URL", "")
LOCAL_PARQUET = os.environ.get("OVERTURE_BUILDINGS_PARQUET", "overture_buildings.parquet")
OUTPUT_GEOJSON = os.environ.get("OVERTURE_BUILDINGS_OUTPUT", "overture_hanoi_local.geojson")
TEST_AREA_FILE = os.environ.get("OVERTURE_TEST_AREA_FILE", "test_area.geojson")


def download_file(url, local_filename):
    print(f"Downloading {url}...")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total_size = int(r.headers.get('content-length', 0))
        downloaded = 0
        with open(local_filename, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0 and downloaded % (10 * 1024 * 1024) == 0:
                    print(
                        f"Downloaded {downloaded / (1024 * 1024):.1f} MB / "
                        f"{total_size / (1024 * 1024):.1f} MB"
                    )
    print("Download complete.")


def derive_height(gdf):
    if 'height' in gdf.columns:
        gdf['height'] = pd.to_numeric(gdf['height'], errors='coerce')
    else:
        gdf['height'] = pd.NA

    if 'num_floors' in gdf.columns:
        floors = pd.to_numeric(gdf['num_floors'], errors='coerce')
        gdf['height'] = gdf['height'].fillna(floors * 3.3)

    if 'roof_height' in gdf.columns:
        roof_height = pd.to_numeric(gdf['roof_height'], errors='coerce')
        gdf['height'] = gdf['height'].fillna(roof_height)

    return gdf


def process_overture_data():
    if not os.path.exists(LOCAL_PARQUET):
        if not OVERTURE_URL:
            raise ValueError(
                "Missing OVERTURE_BUILDINGS_URL. Set it to a downloadable Overture "
                "buildings parquet/geoparquet URL, or place the parquet at "
                f"{LOCAL_PARQUET}."
            )
        download_file(OVERTURE_URL, LOCAL_PARQUET)
    else:
        print(f"File {LOCAL_PARQUET} already exists. Skipping download.")

    print("Loading test area boundary...")
    gdf_area = gpd.read_file(TEST_AREA_FILE)
    if gdf_area.crs != "EPSG:4326":
        gdf_area = gdf_area.to_crs("EPSG:4326")

    minx, miny, maxx, maxy = gdf_area.total_bounds
    print(f"Filtering to bbox: {minx}, {miny}, {maxx}, {maxy}")

    filtered_gdfs = []
    parquet_file = pq.ParquetFile(LOCAL_PARQUET)

    print("Reading and filtering Overture parquet file (Batch Mode)...")
    for batch in parquet_file.iter_batches(batch_size=50000):
        df_batch = batch.to_pandas()
        if 'geometry' not in df_batch.columns:
            continue

        if isinstance(df_batch['geometry'].iloc[0], bytes):
            gdf_batch = gpd.GeoDataFrame(
                df_batch,
                geometry=gpd.GeoSeries.from_wkb(df_batch['geometry']),
                crs="EPSG:4326"
            )
        else:
            gdf_batch = gpd.GeoDataFrame(
                df_batch,
                geometry=gpd.GeoSeries.from_wkt(df_batch['geometry']),
                crs="EPSG:4326"
            )

        gdf_filtered = gdf_batch.cx[minx:maxx, miny:maxy]
        if not gdf_filtered.empty:
            filtered_gdfs.append(gdf_filtered)
            print(f"Found {len(gdf_filtered)} buildings in batch...")

    if filtered_gdfs:
        gdf_final = gpd.GeoDataFrame(pd.concat(filtered_gdfs, ignore_index=True), crs="EPSG:4326")
        gdf_final = derive_height(gdf_final)
        print(f"Saving {len(gdf_final)} filtered buildings to {OUTPUT_GEOJSON}...")
        gdf_final.to_file(OUTPUT_GEOJSON, driver="GeoJSON")
        print("Done!")
    else:
        print("No buildings found in the test area.")


if __name__ == "__main__":
    process_overture_data()
