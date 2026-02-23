import geopandas as gpd
import requests
import os
import shutil
from shapely.geometry import box

# Configuration
GBA_URL = "https://data.source.coop/tge-labs/globalbuildingatlas-lod1/e105_n25_e110_n20.parquet"
LOCAL_PARQUET = "e105_n25_e110_n20.parquet"
OUTPUT_GEOJSON = "gba_hanoi_local.geojson"
TEST_AREA_FILE = "test_area.geojson"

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
                if total_size > 0 and downloaded % (10 * 1024 * 1024) == 0: # Print every 10MB
                    print(f"Downloaded {downloaded / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB")
    print("Download complete.")

import pyarrow.parquet as pq
import pyarrow as pa
from shapely.wkt import loads

def process_gba_data():
    # 1. Download
    if not os.path.exists(LOCAL_PARQUET):
        download_file(GBA_URL, LOCAL_PARQUET)
    else:
        print(f"File {LOCAL_PARQUET} already exists. Skipping download.")

    # 2. Load Test Area (to get bounds)
    print("Loading test area boundary...")
    gdf_area = gpd.read_file(TEST_AREA_FILE)
    
    if gdf_area.crs != "EPSG:4326":
        gdf_area = gdf_area.to_crs("EPSG:4326")
    
    minx, miny, maxx, maxy = gdf_area.total_bounds
    print(f"Filtering to bbox: {minx}, {miny}, {maxx}, {maxy}")

    # 3. Read Parquet in Batches
    print("Reading and filtering GBA parquet file (Batch Mode)...")
    
    filtered_gdfs = []
    total_buildings = 0
    
    try:
        parquet_file = pq.ParquetFile(LOCAL_PARQUET)
        
        # Iterate over batches
        for batch in parquet_file.iter_batches(batch_size=50000):
            df_batch = batch.to_pandas()
            
            # Convert to GeoDataFrame
            # Assuming 'geometry' column is WKB or WKT. Parquet often stores simple features as WKB.
            # Let's inspect columns if needed, but usually it's 'geometry'.
            
            # GBA format check: 
            # If it was saved with geopandas, it has 'geometry'.
            if 'geometry' in df_batch.columns:
                # Convert WKB/WKT if necessary. 
                # If it's already bytes (WKB), gpd.GeoDataFrame(df, geometry=gpd.GeoSeries.from_wkb(df['geometry']))
                # Data Source Coop usually has WKB.
                if isinstance(df_batch['geometry'].iloc[0], bytes):
                     gdf_batch = gpd.GeoDataFrame(
                        df_batch, 
                        geometry=gpd.GeoSeries.from_wkb(df_batch['geometry']),
                        crs="EPSG:4326"
                    )
                else: 
                     # text/wkt?
                     gdf_batch = gpd.GeoDataFrame(
                        df_batch, 
                        geometry=gpd.GeoSeries.from_wkt(df_batch['geometry']),
                        crs="EPSG:4326"
                    )
            else:
                print("Error: 'geometry' column not found in parquet batch.")
                break
                
            # Filter by BBox (fast cx index)
            gdf_filtered = gdf_batch.cx[minx:maxx, miny:maxy]
            
            if not gdf_filtered.empty:
                filtered_gdfs.append(gdf_filtered)
                total_buildings += len(gdf_filtered)
                print(f"Found {len(gdf_filtered)} buildings in batch...")

        if filtered_gdfs:
            print(f"Concatenating {len(filtered_gdfs)} batches...")
            gdf_final = gpd.GeoDataFrame(pd.concat(filtered_gdfs, ignore_index=True), crs="EPSG:4326")
            
            print(f"Saving {len(gdf_final)} filtered buildings to {OUTPUT_GEOJSON}...")
            gdf_final.to_file(OUTPUT_GEOJSON, driver="GeoJSON")
            print("Done!")
        else:
            print("No buildings found in the test area.")

    except Exception as e:
        print(f"Error processing parquet: {e}")
        # Debug: check columns
        try:
             print("Parquet Columns:", parquet_file.schema.names)
        except:
            pass
        raise e

if __name__ == "__main__":
    import pandas as pd # Ensure pandas is imported
    process_gba_data()
