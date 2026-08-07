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

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_BOUNDARY = os.path.join(SCRIPT_DIR, "../data/inputs/hanoi_center_area.geojson")
FALLBACK_PARQUET = os.path.join(SCRIPT_DIR, "../data/inputs/overture_buildings.parquet")
DEFAULTS_FILE = os.path.join(SCRIPT_DIR, "../config/building_defaults.json")
OUTPUT_BASE = os.path.join(SCRIPT_DIR, "../data/legacy_viewer_data")

GRID_ROWS = 5
GRID_COLS = 5
LEVEL_HEIGHT = 3.3  # Meters per level
EXPORT_COLS = ['geometry', 'osmid', 'height', 'min_height', 'levels', 'building', 'name']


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
        if pd.isna(x):
            return None
        if isinstance(x, (int, float)):
            return float(x)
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


def derive_fallback_height(gdf):
    """Normalize fallback-source height fields into a numeric `height` column."""
    gdf = gdf.copy()

    if 'height' in gdf.columns:
        gdf['height'] = pd.to_numeric(gdf['height'], errors='coerce')
    else:
        gdf['height'] = np.nan

    if 'num_floors' in gdf.columns:
        floors = pd.to_numeric(gdf['num_floors'], errors='coerce')
        gdf['height'] = gdf['height'].fillna(floors * LEVEL_HEIGHT)

    if 'roof_height' in gdf.columns:
        roof_height = pd.to_numeric(gdf['roof_height'], errors='coerce')
        gdf['height'] = gdf['height'].fillna(roof_height)

    return gdf


def impute_heights(df, defaults, use_fallback_height=True, fallback_gdf=None):
    """Impute missing heights using tags, type defaults, fallback enrichment, and defaults."""
    df['final_height'] = pd.to_numeric(df['clean_height'], errors='coerce')
    df['final_min_height'] = pd.to_numeric(df['clean_min_height'], errors='coerce').fillna(0)

    mask_levels = df['final_height'].isna() & df['clean_levels'].notna()
    df.loc[mask_levels, 'final_height'] = df.loc[mask_levels, 'clean_levels'] * LEVEL_HEIGHT

    mask_min_levels = df['clean_min_height'].isna() & df['clean_min_level'].notna()
    df.loc[mask_min_levels, 'final_min_height'] = df.loc[mask_min_levels, 'clean_min_level'] * LEVEL_HEIGHT

    missing_mask = df['final_height'].isna()
    print(f"  Features with explicit height: {(~missing_mask).sum()} / {len(df)}")
    if not missing_mask.any():
        return df

    for b_type, default_levels in defaults.items():
        if b_type == 'yes':
            continue
        type_mask = missing_mask & (df['building'] == b_type)
        if type_mask.any():
            df.loc[type_mask, 'final_height'] = default_levels * LEVEL_HEIGHT

    if use_fallback_height and fallback_gdf is not None and not fallback_gdf.empty:
        try:
            gdf_fallback = derive_fallback_height(fallback_gdf)
            if gdf_fallback.crs != df.crs:
                gdf_fallback = gdf_fallback.to_crs(df.crs)

            df_centroids = df.copy()
            df_centroids['geometry'] = df_centroids.geometry.centroid

            gdf_fallback = gdf_fallback[['geometry', 'height']].rename(
                columns={'height': 'fallback_height'}
            )
            joined = gpd.sjoin(df_centroids, gdf_fallback, how='left', predicate='within')

            matches = joined['fallback_height'].notna().sum()
            print(f"  Fallback height matches: {matches}")

            df['fallback_height'] = joined['fallback_height'].values[:len(df)]
            df.loc[df['fallback_height'] < 2, 'fallback_height'] = np.nan

            if 'building:part' not in df.columns:
                df['building:part'] = None
            is_part = df['building:part'].notna() & (df['building:part'] != 'no')
            if 'has_parts' not in df.columns:
                df['has_parts'] = False
            has_parts = df['has_parts'] == True
            fallback_eligible = (~is_part) & (~has_parts)

            filtered_fallback = df['fallback_height'].where(fallback_eligible)
            start_missing = df['final_height'].isna().sum()
            df['final_height'] = df['final_height'].fillna(filtered_fallback)
            end_missing = df['final_height'].isna().sum()
            print(f"  Filled {start_missing - end_missing} heights via fallback source.")
        except Exception as e:
            print(f"  Fallback height enrichment error: {e}")

    df['final_height'] = pd.to_numeric(df['final_height'], errors='coerce')
    df['final_min_height'] = pd.to_numeric(df['final_min_height'], errors='coerce').fillna(0)

    missing_mask = df['final_height'].isna()
    df.loc[missing_mask, 'final_height'] = defaults.get('yes', 4) * LEVEL_HEIGHT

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


def generate_output_gdf(gdf, defaults, use_fallback_height, fallback_gdf=None):
    """Process and clean a GeoDataFrame for export."""
    gdf = clean_tags(gdf)
    gdf = impute_heights(
        gdf,
        defaults,
        use_fallback_height=use_fallback_height,
        fallback_gdf=fallback_gdf
    )

    gdf['final_height'] = pd.to_numeric(gdf['final_height'], errors='coerce').fillna(LEVEL_HEIGHT * 4)
    gdf['final_min_height'] = pd.to_numeric(gdf['final_min_height'], errors='coerce').fillna(0)
    gdf['levels'] = (gdf['final_height'] / LEVEL_HEIGHT).round().astype(int)

    rename_map = {}
    if 'height' in gdf.columns:
        rename_map['height'] = 'original_height_tag'
    if 'min_height' in gdf.columns:
        rename_map['min_height'] = 'original_min_height_tag'
    if rename_map:
        gdf = gdf.rename(columns=rename_map)

    gdf = gdf.rename(columns={'final_height': 'height', 'final_min_height': 'min_height'})

    for col in EXPORT_COLS:
        if col not in gdf.columns:
            gdf[col] = None

    return gdf[EXPORT_COLS]


def merge_fallback_gap(gdf_osm, fallback_gdf):
    """Find fallback-source buildings not in OSM and merge them."""
    if fallback_gdf is None or fallback_gdf.empty:
        return gdf_osm

    try:
        gdf_fallback = derive_fallback_height(fallback_gdf)
        if gdf_fallback.crs != gdf_osm.crs:
            gdf_fallback = gdf_fallback.to_crs(gdf_osm.crs)

        osm_proj = gdf_osm.to_crs("EPSG:32648")
        fallback_proj = gdf_fallback.to_crs("EPSG:32648")

        joined = gpd.sjoin(fallback_proj, osm_proj, how='left', predicate='intersects')
        missing_indices = joined[joined.index_right.isna()].index.unique()
        gdf_missing = gdf_fallback.loc[gdf_fallback.index.isin(missing_indices)].copy()

        count = len(gdf_missing)
        print(f"  Fallback gap: {count} buildings not in OSM.")

        if count == 0:
            return gdf_osm

        gdf_missing['osmid'] = ['overture_' + str(x) for x in range(len(gdf_missing))]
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
        print(f"  Fallback gap merge error: {e}")
        return gdf_osm


def save_geojson(gdf, path):
    """Save GeoDataFrame as GeoJSON."""
    gdf.to_file(path, driver='GeoJSON')


def main():
    defaults = load_defaults(DEFAULTS_FILE)

    print("Loading boundary...")
    with open(INPUT_BOUNDARY, 'r') as f:
        boundary_data = json.load(f)
    boundary_geom = shape(boundary_data['features'][0]['geometry'])
    minx, miny, maxx, maxy = boundary_geom.bounds
    print(f"Boundary: [{minx:.4f}, {miny:.4f}] to [{maxx:.4f}, {maxy:.4f}]")

    print("Loading fallback footprint parquet data...")
    fallback_full = load_fallback_from_parquet(minx, miny, maxx, maxy)
    print(f"Fallback buildings in area: {len(fallback_full)}")

    cell_w = (maxx - minx) / GRID_COLS
    cell_h = (maxy - miny) / GRID_ROWS
    print(f"Grid: {GRID_ROWS}x{GRID_COLS}, Cell: ~{cell_w*111:.1f}km x ~{cell_h*111:.1f}km")

    for subdir in ['fallback', 'osm_only', 'full_coverage']:
        os.makedirs(os.path.join(OUTPUT_BASE, subdir), exist_ok=True)

    total_cells = GRID_ROWS * GRID_COLS
    completed = 0
    failed = 0

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cell_idx = r * GRID_COLS + c + 1
            print(f"\n{'='*60}")
            print(f"Cell [{r},{c}] ({cell_idx}/{total_cells})")
            print(f"{'='*60}")

            cx0 = minx + c * cell_w
            cy0 = miny + r * cell_h
            cx1 = cx0 + cell_w
            cy1 = cy0 + cell_h
            cell_polygon = box(cx0, cy0, cx1, cy1)

            fallback_cell = fallback_full.cx[cx0:cx1, cy0:cy1].copy()
            print(f"  Fallback footprints in cell: {len(fallback_cell)}")

            all_exist = all(
                os.path.exists(os.path.join(OUTPUT_BASE, sub, f'chunk_{r}_{c}.geojson'))
                for sub in ['fallback', 'osm_only', 'full_coverage']
            )
            if all_exist:
                print("  All outputs exist. Skipping.")
                completed += 1
                continue

            try:
                t0 = time.time()
                gdf = fetch_osm_data(cell_polygon)
                fetch_time = time.time() - t0
                print(f"  OSM fetch took {fetch_time:.1f}s")

                if gdf is None or gdf.empty:
                    print("  No OSM data. Skipping.")
                    if not fallback_cell.empty:
                        fallback_cell_export = derive_fallback_height(fallback_cell)
                        fallback_cell_export['osmid'] = [
                            'overture_' + str(x) for x in range(len(fallback_cell_export))
                        ]
                        fallback_cell_export['building'] = 'yes'
                        fallback_cell_export['name'] = None
                        fallback_cell_export['min_height'] = 0
                        fallback_cell_export['height'] = pd.to_numeric(
                            fallback_cell_export['height'], errors='coerce'
                        ).fillna(LEVEL_HEIGHT * 4)
                        fallback_cell_export['levels'] = (
                            fallback_cell_export['height'] / LEVEL_HEIGHT
                        ).round().astype(int)
                        for col in EXPORT_COLS:
                            if col not in fallback_cell_export.columns:
                                fallback_cell_export[col] = None
                        fc_path = os.path.join(OUTPUT_BASE, 'full_coverage', f'chunk_{r}_{c}.geojson')
                        save_geojson(fallback_cell_export[EXPORT_COLS], fc_path)
                        print(
                            f"  Saved full_coverage only "
                            f"({len(fallback_cell_export)} fallback-source buildings)"
                        )
                    completed += 1
                    continue

                print("  --- Version 1: Fallback Height Enriched ---")
                gdf_fallback = generate_output_gdf(
                    gdf.copy(),
                    defaults,
                    use_fallback_height=True,
                    fallback_gdf=fallback_cell
                )
                fallback_path = os.path.join(OUTPUT_BASE, 'fallback', f'chunk_{r}_{c}.geojson')
                save_geojson(gdf_fallback, fallback_path)
                print(f"  Saved fallback: {len(gdf_fallback)} features")

                print("  --- Version 2: OSM Only ---")
                gdf_osm = generate_output_gdf(
                    gdf.copy(),
                    defaults,
                    use_fallback_height=False,
                    fallback_gdf=None
                )
                osm_path = os.path.join(OUTPUT_BASE, 'osm_only', f'chunk_{r}_{c}.geojson')
                save_geojson(gdf_osm, osm_path)
                print(f"  Saved osm_only: {len(gdf_osm)} features")

                print("  --- Version 3: Full Coverage ---")
                gdf_v3 = gdf.copy()
                gdf_v3 = clean_tags(gdf_v3)
                gdf_v3 = impute_heights(
                    gdf_v3,
                    defaults,
                    use_fallback_height=True,
                    fallback_gdf=fallback_cell
                )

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

                gdf_v3_full = merge_fallback_gap(gdf_v3_export, fallback_cell)

                fc_path = os.path.join(OUTPUT_BASE, 'full_coverage', f'chunk_{r}_{c}.geojson')
                save_geojson(gdf_v3_full, fc_path)
                print(f"  Saved full_coverage: {len(gdf_v3_full)} features")

                completed += 1
            except Exception as e:
                print(f"  FAILED: {e}")
                traceback.print_exc()
                failed += 1

            time.sleep(2)

    print(f"\n{'='*60}")
    print(f"DONE! Completed: {completed}, Failed: {failed}")
    print(f"Output: {OUTPUT_BASE}")
    print(f"{'='*60}")


def load_fallback_from_parquet(minx, miny, maxx, maxy):
    """Load fallback buildings from parquet, filtered to bounding box."""
    if not os.path.exists(FALLBACK_PARQUET):
        print(f"Fallback parquet not found at {FALLBACK_PARQUET}")
        return gpd.GeoDataFrame()

    filtered_gdfs = []
    parquet_file = pq.ParquetFile(FALLBACK_PARQUET)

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

    if filtered_gdfs:
        result = gpd.GeoDataFrame(pd.concat(filtered_gdfs, ignore_index=True), crs="EPSG:4326")
        return derive_fallback_height(result)
    return gpd.GeoDataFrame()


if __name__ == "__main__":
    main()
