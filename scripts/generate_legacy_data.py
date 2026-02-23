"""
Generate LOD1 building data for the Hanoi center area.
Splits the area into a 5x5 grid, processes each cell independently,
and saves chunked GeoJSON outputs for 3 data source types.

Usage: python3 generate_legacy_data.py
"""

import geopandas as gpd
import os
import osmnx as ox
import pandas as pd
import json
import numpy as np
import pyarrow.parquet as pq
import warnings
import time
import traceback
from shapely.geometry import box, shape

warnings.filterwarnings('ignore', category=UserWarning)

# ─── Configuration ───────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_BOUNDARY = os.path.join(SCRIPT_DIR, "data/inputs/hanoi_center_area.geojson")
GBA_PARQUET = os.path.join(SCRIPT_DIR, "data/inputs/e105_n25_e110_n20.parquet")
DEFAULTS_FILE = os.path.join(SCRIPT_DIR, "config/building_defaults.json")
OUTPUT_BASE = os.path.join(SCRIPT_DIR, "data/legacy_viewer_data")

GRID_ROWS = 5
GRID_COLS = 5
LEVEL_HEIGHT = 3.3  # Meters per level
EXPORT_COLS = ['geometry', 'osmid', 'height', 'min_height', 'levels', 'building', 'name']


# ─── Utility Functions ───────────────────────────────────────────────
def load_defaults(filepath):
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Warning: {filepath} not found. Using hardcoded defaults.")
        return {"yes": 4, "apartments": 5, "school": 3}


def clean_tags(df):
    """Parse height, min_height, building:levels, building:min_level."""
    for col in ['height', 'min_height', 'building:levels', 'building:min_level']:
        if col not in df.columns:
            df[col] = None

    def parse_float(x):
        if pd.isna(x): return None
        if isinstance(x, (int, float)): return float(x)
        clean = ''.join(c for c in str(x) if c.isdigit() or c == '.')
        try:
            return float(clean)
        except ValueError:
            return None

    df['clean_height'] = df['height'].apply(parse_float)
    df['clean_min_height'] = df['min_height'].apply(parse_float)
    df['clean_levels'] = df['building:levels'].apply(parse_float)
    df['clean_min_level'] = df['building:min_level'].apply(parse_float)
    return df


def impute_heights(df, defaults, use_gba=True, gba_gdf=None):
    """Impute missing heights using tags, type defaults, GBA enrichment, and fallbacks."""
    
    # 1. Base Height & Min Height
    df['final_height'] = pd.to_numeric(df['clean_height'], errors='coerce')
    df['final_min_height'] = pd.to_numeric(df['clean_min_height'], errors='coerce').fillna(0)

    mask_levels = df['final_height'].isna() & df['clean_levels'].notna()
    df.loc[mask_levels, 'final_height'] = df.loc[mask_levels, 'clean_levels'] * LEVEL_HEIGHT

    mask_min_levels = df['clean_min_height'].isna() & df['clean_min_level'].notna()
    df.loc[mask_min_levels, 'final_min_height'] = df.loc[mask_min_levels, 'clean_min_level'] * LEVEL_HEIGHT

    # 2. Missing count
    missing_mask = df['final_height'].isna()
    print(f"  Features with explicit height: {(~missing_mask).sum()} / {len(df)}")
    if not missing_mask.any():
        return df

    # 3. Type Defaults
    for b_type, default_levels in defaults.items():
        if b_type == 'yes': continue
        type_mask = missing_mask & (df['building'] == b_type)
        if type_mask.any():
            df.loc[type_mask, 'final_height'] = default_levels * LEVEL_HEIGHT

    # 4. GBA Enrichment
    if use_gba and gba_gdf is not None and not gba_gdf.empty:
        try:
            gdf_gba = gba_gdf.copy()
            if gdf_gba.crs != df.crs:
                gdf_gba = gdf_gba.to_crs(df.crs)

            df_centroids = df.copy()
            df_centroids['geometry'] = df_centroids.geometry.centroid

            gdf_gba_renamed = gdf_gba[['geometry', 'height']].rename(columns={'height': 'gba_height'})
            joined = gpd.sjoin(df_centroids, gdf_gba_renamed, how='left', predicate='within')

            matches = joined['gba_height'].notna().sum()
            print(f"  GBA matches: {matches}")

            df['gba_height'] = joined['gba_height'].values[:len(df)]
            df.loc[df['gba_height'] < 2, 'gba_height'] = np.nan

            # Eligibility: only simple buildings
            if 'building:part' not in df.columns:
                df['building:part'] = None
            is_part = df['building:part'].notna() & (df['building:part'] != 'no')
            if 'has_parts' not in df.columns:
                df['has_parts'] = False
            has_parts = df['has_parts'] == True
            gba_eligible = (~is_part) & (~has_parts)

            filtered_gba = df['gba_height'].where(gba_eligible)
            start_missing = df['final_height'].isna().sum()
            df['final_height'] = df['final_height'].fillna(filtered_gba)
            end_missing = df['final_height'].isna().sum()
            print(f"  Filled {start_missing - end_missing} heights via GBA.")
        except Exception as e:
            print(f"  GBA enrichment error: {e}")

    # 5. Ensure numeric dtype
    df['final_height'] = pd.to_numeric(df['final_height'], errors='coerce')
    df['final_min_height'] = pd.to_numeric(df['final_min_height'], errors='coerce').fillna(0)

    # 6. Generic Defaults
    missing_mask = df['final_height'].isna()
    df.loc[missing_mask, 'final_height'] = defaults.get('yes', 4) * LEVEL_HEIGHT

    # 6. Random Variance
    generic_mask = (df['building'] == 'yes') | (df['building'].isna())
    explicit_mask = df['clean_height'].notna() | df['clean_levels'].notna()
    target_variance_mask = generic_mask & (~explicit_mask)
    if target_variance_mask.any():
        noise = np.random.normal(0, LEVEL_HEIGHT * 0.5, size=target_variance_mask.sum())
        new_heights = df.loc[target_variance_mask, 'final_height'] + noise
        df.loc[target_variance_mask, 'final_height'] = new_heights.clip(lower=LEVEL_HEIGHT)

    return df


def fetch_osm_data(cell_polygon):
    """Fetch OSM buildings and parts for a cell polygon."""
    print("  Fetching OSM buildings...")
    try:
        gdf_buildings = ox.features_from_polygon(cell_polygon, tags={'building': True})
        gdf_buildings = gdf_buildings.reset_index()
        if 'osmid' not in gdf_buildings.columns:
            if 'id' in gdf_buildings.columns:
                gdf_buildings = gdf_buildings.rename(columns={'id': 'osmid'})
            elif 'index' in gdf_buildings.columns:
                gdf_buildings = gdf_buildings.rename(columns={'index': 'osmid'})
        gdf_buildings = gdf_buildings[gdf_buildings.geometry.type.isin(['Polygon', 'MultiPolygon'])]
        print(f"  Fetched {len(gdf_buildings)} buildings.")
    except Exception as e:
        print(f"  Error fetching buildings: {e}")
        return None

    print("  Fetching OSM building parts...")
    try:
        gdf_parts = ox.features_from_polygon(cell_polygon, tags={'building:part': True})
        gdf_parts = gdf_parts.reset_index()
        gdf_parts = gdf_parts[gdf_parts.geometry.type.isin(['Polygon', 'MultiPolygon'])]
        print(f"  Fetched {len(gdf_parts)} parts.")
    except Exception as e:
        print(f"  No parts found: {e}")
        gdf_parts = gpd.GeoDataFrame()

    # Merge buildings + parts
    cols = ['geometry', 'osmid', 'building', 'height', 'min_height',
            'building:levels', 'building:min_level', 'name', 'building:part']

    if not gdf_parts.empty:
        print("  Identifying buildings with parts...")
        parts_center = gdf_parts.copy()
        parts_center.geometry = parts_center.geometry.centroid

        try:
            buildings_with_parts = gpd.sjoin(
                gdf_buildings, parts_center,
                predicate='contains', how='inner',
                lsuffix='left', rsuffix='right'
            )
            if 'osmid_left' in buildings_with_parts.columns:
                ids_with_parts = buildings_with_parts['osmid_left'].unique()
            elif 'osmid' in buildings_with_parts.columns:
                ids_with_parts = buildings_with_parts['osmid'].unique()
            else:
                ids_with_parts = []
        except Exception:
            ids_with_parts = []

        gdf_buildings['has_parts'] = gdf_buildings['osmid'].isin(ids_with_parts)
        gdf_parts['has_parts'] = False

        for df_item in [gdf_buildings, gdf_parts]:
            for col in cols:
                if col not in df_item.columns:
                    df_item[col] = None

        final_cols = cols + ['has_parts']
        gdf_combined = pd.concat(
            [gdf_buildings[final_cols], gdf_parts[final_cols]],
            ignore_index=True
        )
    else:
        gdf_combined = gdf_buildings
        gdf_combined['building:part'] = None
        gdf_combined['has_parts'] = False

    return gdf_combined


def generate_output_gdf(gdf, defaults, use_gba, gba_gdf=None):
    """Process and clean a GeoDataFrame for export."""
    gdf = clean_tags(gdf)
    gdf = impute_heights(gdf, defaults, use_gba=use_gba, gba_gdf=gba_gdf)

    # Ensure numeric types
    gdf['final_height'] = pd.to_numeric(gdf['final_height'], errors='coerce').fillna(LEVEL_HEIGHT * 4)
    gdf['final_min_height'] = pd.to_numeric(gdf['final_min_height'], errors='coerce').fillna(0)

    gdf['levels'] = (gdf['final_height'] / LEVEL_HEIGHT).round().astype(int)

    rename_map = {}
    if 'height' in gdf.columns: rename_map['height'] = 'original_height_tag'
    if 'min_height' in gdf.columns: rename_map['min_height'] = 'original_min_height_tag'
    if rename_map:
        gdf = gdf.rename(columns=rename_map)

    gdf = gdf.rename(columns={'final_height': 'height', 'final_min_height': 'min_height'})

    for col in EXPORT_COLS:
        if col not in gdf.columns:
            gdf[col] = None

    return gdf[EXPORT_COLS]


def merge_gba_gap(gdf_osm, gba_gdf):
    """Find GBA buildings not in OSM and merge them."""
    if gba_gdf is None or gba_gdf.empty:
        return gdf_osm

    try:
        gdf_gba = gba_gdf.copy()
        if gdf_gba.crs != gdf_osm.crs:
            gdf_gba = gdf_gba.to_crs(gdf_osm.crs)

        osm_proj = gdf_osm.to_crs("EPSG:32648")
        gba_proj = gdf_gba.to_crs("EPSG:32648")

        joined = gpd.sjoin(gba_proj, osm_proj, how='left', predicate='intersects')
        missing_indices = joined[joined.index_right.isna()].index
        # Deduplicate indices (sjoin can produce duplicates)
        missing_indices = missing_indices.unique()
        gdf_missing = gdf_gba.loc[gdf_gba.index.isin(missing_indices)].copy()

        count = len(gdf_missing)
        print(f"  GBA gap: {count} buildings not in OSM.")

        if count == 0:
            return gdf_osm

        gdf_missing['osmid'] = ['gba_' + str(x) for x in range(len(gdf_missing))]
        gdf_missing['building'] = 'yes'
        gdf_missing['name'] = None
        gdf_missing['min_height'] = 0
        gdf_missing['height'] = pd.to_numeric(gdf_missing['height'], errors='coerce').fillna(LEVEL_HEIGHT * 4)
        gdf_missing['levels'] = (gdf_missing['height'] / LEVEL_HEIGHT).round().astype(int)

        for col in EXPORT_COLS:
            if col not in gdf_missing.columns:
                gdf_missing[col] = None

        return pd.concat([gdf_osm, gdf_missing[EXPORT_COLS]], ignore_index=True)

    except Exception as e:
        print(f"  GBA gap merge error: {e}")
        return gdf_osm


def save_geojson(gdf, path):
    """Save GeoDataFrame as GeoJSON."""
    gdf.to_file(path, driver='GeoJSON')


# ─── Main ────────────────────────────────────────────────────────────
def main():
    defaults = load_defaults(DEFAULTS_FILE)

    # 1. Load boundary
    print("Loading boundary...")
    with open(INPUT_BOUNDARY, 'r') as f:
        boundary_data = json.load(f)
    boundary_geom = shape(boundary_data['features'][0]['geometry'])
    minx, miny, maxx, maxy = boundary_geom.bounds
    print(f"Boundary: [{minx:.4f}, {miny:.4f}] to [{maxx:.4f}, {maxy:.4f}]")

    # 2. Load GBA data from parquet (once, filtered to full bbox)
    print("Loading GBA parquet data...")
    gba_full = load_gba_from_parquet(minx, miny, maxx, maxy)
    print(f"GBA buildings in area: {len(gba_full)}")

    # 3. Create grid
    cell_w = (maxx - minx) / GRID_COLS
    cell_h = (maxy - miny) / GRID_ROWS
    print(f"Grid: {GRID_ROWS}x{GRID_COLS}, Cell: ~{cell_w*111:.1f}km x ~{cell_h*111:.1f}km")

    # 4. Create output directories
    for subdir in ['gba', 'osm_only', 'full_coverage']:
        os.makedirs(os.path.join(OUTPUT_BASE, subdir), exist_ok=True)

    # 5. Process each cell
    total_cells = GRID_ROWS * GRID_COLS
    completed = 0
    failed = 0

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cell_idx = r * GRID_COLS + c + 1
            print(f"\n{'='*60}")
            print(f"Cell [{r},{c}] ({cell_idx}/{total_cells})")
            print(f"{'='*60}")

            # Cell bounds
            cx0 = minx + c * cell_w
            cy0 = miny + r * cell_h
            cx1 = cx0 + cell_w
            cy1 = cy0 + cell_h
            cell_polygon = box(cx0, cy0, cx1, cy1)

            # Filter GBA to this cell
            gba_cell = gba_full.cx[cx0:cx1, cy0:cy1].copy()
            print(f"  GBA in cell: {len(gba_cell)}")

            # Skip if all 3 outputs already exist
            all_exist = all(
                os.path.exists(os.path.join(OUTPUT_BASE, sub, f'chunk_{r}_{c}.geojson'))
                for sub in ['gba', 'osm_only', 'full_coverage']
            )
            if all_exist:
                print("  All outputs exist. Skipping.")
                completed += 1
                continue

            try:
                # Fetch OSM data
                t0 = time.time()
                gdf = fetch_osm_data(cell_polygon)
                fetch_time = time.time() - t0
                print(f"  OSM fetch took {fetch_time:.1f}s")

                if gdf is None or gdf.empty:
                    print("  No OSM data. Skipping.")
                    # Still generate full_coverage from GBA gap if available
                    if not gba_cell.empty:
                        gba_cell_export = gba_cell.copy()
                        gba_cell_export['osmid'] = ['gba_' + str(x) for x in range(len(gba_cell_export))]
                        gba_cell_export['building'] = 'yes'
                        gba_cell_export['name'] = None
                        gba_cell_export['min_height'] = 0
                        gba_cell_export['levels'] = (gba_cell_export['height'] / LEVEL_HEIGHT).round().astype(int)
                        for col in EXPORT_COLS:
                            if col not in gba_cell_export.columns:
                                gba_cell_export[col] = None
                        fc_path = os.path.join(OUTPUT_BASE, 'full_coverage', f'chunk_{r}_{c}.geojson')
                        save_geojson(gba_cell_export[EXPORT_COLS], fc_path)
                        print(f"  Saved full_coverage only ({len(gba_cell_export)} GBA buildings)")
                    completed += 1
                    continue

                # Version 1: GBA (Real)
                print("  --- Version 1: GBA ---")
                gdf_gba = generate_output_gdf(gdf.copy(), defaults, use_gba=True, gba_gdf=gba_cell)
                gba_path = os.path.join(OUTPUT_BASE, 'gba', f'chunk_{r}_{c}.geojson')
                save_geojson(gdf_gba, gba_path)
                print(f"  Saved gba: {len(gdf_gba)} features")

                # Version 2: OSM Only (Guesswork)
                print("  --- Version 2: OSM Only ---")
                gdf_osm = generate_output_gdf(gdf.copy(), defaults, use_gba=False, gba_gdf=None)
                osm_path = os.path.join(OUTPUT_BASE, 'osm_only', f'chunk_{r}_{c}.geojson')
                save_geojson(gdf_osm, osm_path)
                print(f"  Saved osm_only: {len(gdf_osm)} features")

                # Version 3: Full Coverage (OSM + GBA Gap)
                print("  --- Version 3: Full Coverage ---")
                gdf_v3 = gdf.copy()
                gdf_v3 = clean_tags(gdf_v3)
                gdf_v3 = impute_heights(gdf_v3, defaults, use_gba=True, gba_gdf=gba_cell)

                # Cleanup for export
                gdf_v3['final_height'] = pd.to_numeric(gdf_v3['final_height'], errors='coerce').fillna(LEVEL_HEIGHT * 4)
                gdf_v3['final_min_height'] = pd.to_numeric(gdf_v3['final_min_height'], errors='coerce').fillna(0)
                gdf_v3['levels'] = (gdf_v3['final_height'] / LEVEL_HEIGHT).round().astype(int)
                if 'height' in gdf_v3.columns:
                    gdf_v3 = gdf_v3.rename(columns={'height': 'original_height_tag'})
                if 'min_height' in gdf_v3.columns:
                    gdf_v3 = gdf_v3.rename(columns={'min_height': 'original_min_height_tag'})
                gdf_v3 = gdf_v3.rename(columns={'final_height': 'height', 'final_min_height': 'min_height'})
                for col in EXPORT_COLS:
                    if col not in gdf_v3.columns:
                        gdf_v3[col] = None
                gdf_v3_export = gdf_v3[EXPORT_COLS]

                # Merge GBA gap
                gdf_v3_full = merge_gba_gap(gdf_v3_export, gba_cell)

                fc_path = os.path.join(OUTPUT_BASE, 'full_coverage', f'chunk_{r}_{c}.geojson')
                save_geojson(gdf_v3_full, fc_path)
                print(f"  Saved full_coverage: {len(gdf_v3_full)} features")

                completed += 1

            except Exception as e:
                print(f"  FAILED: {e}")
                traceback.print_exc()
                failed += 1

            # Be nice to Overpass
            time.sleep(2)

    print(f"\n{'='*60}")
    print(f"DONE! Completed: {completed}, Failed: {failed}")
    print(f"Output: {OUTPUT_BASE}")
    print(f"{'='*60}")


def load_gba_from_parquet(minx, miny, maxx, maxy):
    """Load GBA buildings from parquet, filtered to bounding box."""
    if not os.path.exists(GBA_PARQUET):
        print(f"GBA parquet not found at {GBA_PARQUET}")
        return gpd.GeoDataFrame()

    filtered_gdfs = []
    parquet_file = pq.ParquetFile(GBA_PARQUET)

    for batch in parquet_file.iter_batches(batch_size=50000):
        df_batch = batch.to_pandas()

        if 'geometry' not in df_batch.columns:
            continue

        # Use bbox columns for fast pre-filtering if available
        if all(c in df_batch.columns for c in ['bbox']):
            # nested struct — extract
            pass  # Fall through to geometry-based filtering

        # Convert geometry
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

        # Filter by bbox
        gdf_filtered = gdf_batch.cx[minx:maxx, miny:maxy]
        if not gdf_filtered.empty:
            filtered_gdfs.append(gdf_filtered)

    if filtered_gdfs:
        result = gpd.GeoDataFrame(pd.concat(filtered_gdfs, ignore_index=True), crs="EPSG:4326")
        return result
    else:
        return gpd.GeoDataFrame()


if __name__ == "__main__":
    main()
