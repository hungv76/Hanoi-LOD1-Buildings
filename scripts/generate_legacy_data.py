"""Generate Hanoi LOD1 chunks with Overture footprints and GBA height enrichment.

Output geometries always come from OSM or Overture. Global Building Atlas (GBA)
is used only as a private reference layer for the ``height`` attribute.
"""

import json
import os
import time
import traceback
import warnings

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import pyarrow.parquet as pq
from shapely.geometry import box, shape

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_BOUNDARY = os.path.join(SCRIPT_DIR, "../data/inputs/hanoi_center_area.geojson")
OVERTURE_PARQUET = os.path.join(SCRIPT_DIR, "../data/inputs/overture_buildings.parquet")
GBA_HEIGHT_PARQUET = os.path.join(
    SCRIPT_DIR, "../data/inputs/gba_hanoi_height_reference.parquet"
)
DEFAULTS_FILE = os.path.join(SCRIPT_DIR, "../config/building_defaults.json")
OUTPUT_BASE = os.environ.get(
    "LOD1_OUTPUT_BASE", os.path.join(SCRIPT_DIR, "../data/legacy_viewer_data")
)

GRID_ROWS = 5
GRID_COLS = 5
LEVEL_HEIGHT = 3.3
METRIC_CRS = "EPSG:32648"
MIN_HEIGHT_METERS = 2.0
MAX_HEIGHT_METERS = 120.0
MIN_TARGET_COVERAGE = 0.35
MIN_IOU = 0.15
AMBIGUITY_SCORE_DELTA = 0.05
FORCE_REGENERATE = os.environ.get("FORCE_REGENERATE", "").lower() in {"1", "true", "yes"}
EXPORT_COLS = [
    "geometry", "osmid", "height", "min_height", "levels", "building", "name", "height_source"
]


def load_defaults(filepath):
    try:
        with open(filepath, "r") as file:
            return json.load(file)
    except FileNotFoundError:
        print(f"Warning: {filepath} not found. Using hardcoded defaults.")
        return {"yes": 4, "apartments": 5, "school": 3}


def selected_cells():
    """Optionally restrict a smoke run with ``LOD1_CELLS=row,column;...``."""
    raw_value = os.environ.get("LOD1_CELLS", "").strip()
    if not raw_value:
        return None
    try:
        return {tuple(int(value) for value in cell.split(",")) for cell in raw_value.split(";")}
    except ValueError as error:
        raise ValueError("LOD1_CELLS must look like '0,0;2,3'.") from error


def parse_float(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = "".join(char for char in str(value) if char.isdigit() or char == ".")
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def clean_osm_tags(gdf):
    """Normalize OSM height tags without assigning any inferred value."""
    gdf = gdf.copy()
    for column in ["height", "min_height", "building:levels", "building:min_level"]:
        if column not in gdf.columns:
            gdf[column] = None

    gdf["clean_height"] = gdf["height"].apply(parse_float)
    gdf["clean_min_height"] = gdf["min_height"].apply(parse_float)
    gdf["clean_levels"] = gdf["building:levels"].apply(parse_float)
    gdf["clean_min_level"] = gdf["building:min_level"].apply(parse_float)
    return gdf


def derive_overture_height(gdf):
    """Return Overture heights, preferring explicit height over floor estimates."""
    gdf = gdf.copy()
    gdf["reference_height"] = pd.to_numeric(gdf.get("height"), errors="coerce")
    if "num_floors" in gdf.columns:
        floors = pd.to_numeric(gdf["num_floors"], errors="coerce")
        gdf["reference_height"] = gdf["reference_height"].fillna(floors * LEVEL_HEIGHT)
    if "roof_height" in gdf.columns:
        roof_height = pd.to_numeric(gdf["roof_height"], errors="coerce")
        gdf["reference_height"] = gdf["reference_height"].fillna(roof_height)
    return gdf


def ensure_export_columns(gdf):
    for column in EXPORT_COLS:
        if column not in gdf.columns:
            gdf[column] = None
    return gdf[EXPORT_COLS]


def match_reference_heights(target_gdf, reference_gdf):
    """Match each target to one unambiguous overlapping reference footprint.

    The score prioritizes how much of the target footprint is covered, then IoU.
    GBA geometry is intentionally discarded after this attribute-only operation.
    """
    matched = pd.Series(np.nan, index=target_gdf.index, dtype="float64")
    if target_gdf.empty or reference_gdf is None or reference_gdf.empty:
        return matched

    reference = reference_gdf[["geometry", "reference_height"]].copy()
    reference["reference_height"] = pd.to_numeric(reference["reference_height"], errors="coerce")
    reference = reference[
        reference["reference_height"].between(MIN_HEIGHT_METERS, MAX_HEIGHT_METERS)
        & reference.geometry.notna()
        & ~reference.geometry.is_empty
    ]
    if reference.empty:
        return matched

    targets_metric = target_gdf[["geometry"]].to_crs(METRIC_CRS)
    reference_metric = reference.to_crs(METRIC_CRS).reset_index(drop=True)
    spatial_index = reference_metric.sindex

    for target_index, target_geometry in targets_metric.geometry.items():
        if target_geometry is None or target_geometry.is_empty or target_geometry.area <= 0:
            continue
        candidate_positions = list(spatial_index.query(target_geometry, predicate="intersects"))
        candidates = []
        for position in candidate_positions:
            reference_geometry = reference_metric.geometry.iloc[position]
            intersection_area = target_geometry.intersection(reference_geometry).area
            if intersection_area <= 0:
                continue
            target_coverage = intersection_area / target_geometry.area
            union_area = target_geometry.area + reference_geometry.area - intersection_area
            iou = intersection_area / union_area if union_area else 0
            contains_centroid = reference_geometry.covers(target_geometry.centroid)
            if not (
                target_coverage >= MIN_TARGET_COVERAGE
                or iou >= MIN_IOU
                or (contains_centroid and target_coverage >= 0.25)
            ):
                continue
            score = target_coverage * 0.7 + iou * 0.3
            candidates.append((score, position))

        if not candidates:
            continue
        candidates.sort(reverse=True)
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < AMBIGUITY_SCORE_DELTA:
            continue
        matched.at[target_index] = reference_metric["reference_height"].iloc[candidates[0][1]]
    return matched


def fill_from_reference(gdf, reference_gdf, source):
    """Fill only safe unresolved heights; never change target geometry."""
    missing = gdf["final_height"].isna()
    part_values = gdf.get("building:part", pd.Series(None, index=gdf.index))
    is_part = part_values.notna() & part_values.ne("no")
    has_parts = gdf.get("has_parts", pd.Series(False, index=gdf.index)).fillna(False).astype(bool)
    eligible = missing & ~is_part & ~has_parts
    if not eligible.any() or reference_gdf is None or reference_gdf.empty:
        return 0
    values = match_reference_heights(gdf.loc[eligible], reference_gdf)
    values = values.reindex(gdf.index)
    fill_mask = missing & values.notna()
    gdf.loc[fill_mask, "final_height"] = values.loc[fill_mask]
    gdf.loc[fill_mask, "height_source"] = source
    return int(fill_mask.sum())


def impute_heights(gdf, defaults, overture_height_gdf=None, gba_height_gdf=None):
    """Apply height sources in reliability order, with no random perturbation."""
    gdf = clean_osm_tags(gdf)
    gdf["final_height"] = pd.to_numeric(gdf["clean_height"], errors="coerce")
    gdf["final_min_height"] = pd.to_numeric(gdf["clean_min_height"], errors="coerce").fillna(0)
    gdf["height_source"] = pd.NA
    gdf.loc[gdf["final_height"].notna(), "height_source"] = "osm_height"

    level_mask = gdf["final_height"].isna() & gdf["clean_levels"].notna()
    gdf.loc[level_mask, "final_height"] = gdf.loc[level_mask, "clean_levels"] * LEVEL_HEIGHT
    gdf.loc[level_mask, "height_source"] = "osm_levels"
    min_level_mask = gdf["clean_min_height"].isna() & gdf["clean_min_level"].notna()
    gdf.loc[min_level_mask, "final_min_height"] = (
        gdf.loc[min_level_mask, "clean_min_level"] * LEVEL_HEIGHT
    )

    print(f"  OSM explicit height/levels: {gdf['final_height'].notna().sum()} / {len(gdf)}")
    print(f"  Filled {fill_from_reference(gdf, overture_height_gdf, 'overture')} heights from Overture.")
    print(f"  Filled {fill_from_reference(gdf, gba_height_gdf, 'gba')} heights from GBA.")

    missing = gdf["final_height"].isna()
    for building_type, default_levels in defaults.items():
        if building_type == "yes":
            continue
        type_mask = missing & (gdf.get("building") == building_type)
        gdf.loc[type_mask, "final_height"] = default_levels * LEVEL_HEIGHT
        gdf.loc[type_mask, "height_source"] = "default_type"
    missing = gdf["final_height"].isna()
    gdf.loc[missing, "final_height"] = defaults.get("yes", 4) * LEVEL_HEIGHT
    gdf.loc[missing, "height_source"] = "default_generic"
    return gdf


def fetch_osm_data(cell_polygon):
    """Fetch OSM buildings and building parts for one grid cell."""
    print("  Fetching OSM buildings...")
    try:
        buildings = ox.features_from_polygon(cell_polygon, tags={"building": True}).reset_index()
        buildings = buildings[buildings.geometry.type.isin(["Polygon", "MultiPolygon"])]
    except Exception as error:
        print(f"  Error fetching buildings: {error}")
        return None

    if "osmid" not in buildings.columns:
        for candidate in ["id", "index"]:
            if candidate in buildings.columns:
                buildings = buildings.rename(columns={candidate: "osmid"})
                break
    if "osmid" not in buildings.columns:
        buildings["osmid"] = [f"osm_{index}" for index in buildings.index]

    print("  Fetching OSM building parts...")
    try:
        parts = ox.features_from_polygon(cell_polygon, tags={"building:part": True}).reset_index()
        parts = parts[parts.geometry.type.isin(["Polygon", "MultiPolygon"])]
    except Exception as error:
        print(f"  No parts found: {error}")
        parts = gpd.GeoDataFrame(geometry=[], crs=buildings.crs)

    columns = [
        "geometry", "osmid", "building", "height", "min_height",
        "building:levels", "building:min_level", "name", "building:part",
    ]
    if parts.empty:
        buildings["building:part"] = None
        buildings["has_parts"] = False
        return buildings

    parts_centroid = parts.copy()
    parts_centroid.geometry = parts_centroid.geometry.centroid
    try:
        containing_buildings = gpd.sjoin(buildings, parts_centroid, predicate="contains", how="inner")
        parent_ids = containing_buildings["osmid_left"].unique()
    except Exception:
        parent_ids = []
    buildings["has_parts"] = buildings["osmid"].isin(parent_ids)
    parts["has_parts"] = False
    for item in [buildings, parts]:
        for column in columns:
            if column not in item.columns:
                item[column] = None
    return gpd.GeoDataFrame(
        pd.concat([buildings[columns + ["has_parts"]], parts[columns + ["has_parts"]]], ignore_index=True),
        crs=buildings.crs,
    )


def load_parquet_bbox(path, minx, miny, maxx, maxy):
    if not os.path.exists(path):
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    filtered = []
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=50000):
        frame = batch.to_pandas()
        if "geometry" not in frame.columns or frame.empty:
            continue
        geometry = frame["geometry"]
        if isinstance(geometry.iloc[0], bytes):
            geo_series = gpd.GeoSeries.from_wkb(geometry)
        else:
            geo_series = gpd.GeoSeries.from_wkt(geometry)
        batch_gdf = gpd.GeoDataFrame(frame, geometry=geo_series, crs="EPSG:4326")
        clipped = batch_gdf.cx[minx:maxx, miny:maxy]
        if not clipped.empty:
            filtered.append(clipped)
    if not filtered:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame(pd.concat(filtered, ignore_index=True), crs="EPSG:4326")


def load_overture_buildings(minx, miny, maxx, maxy):
    result = load_parquet_bbox(OVERTURE_PARQUET, minx, miny, maxx, maxy)
    if result.empty:
        print(f"Warning: Overture parquet not found or has no data: {OVERTURE_PARQUET}")
        return result
    return derive_overture_height(result)


def load_gba_height_reference(minx, miny, maxx, maxy):
    result = load_parquet_bbox(GBA_HEIGHT_PARQUET, minx, miny, maxx, maxy)
    if result.empty:
        print(
            "Warning: GBA height cache is unavailable. Run "
            "scripts/fetch_gba_height_data.py before regenerating outputs."
        )
        return result
    if "gba_height" not in result.columns:
        raise ValueError(f"GBA cache is missing gba_height: {GBA_HEIGHT_PARQUET}")
    result = result[["geometry", "gba_height"]].rename(columns={"gba_height": "reference_height"})
    return result


def export_osm_features(gdf, defaults, overture_height_gdf, gba_height_gdf):
    enriched = impute_heights(gdf, defaults, overture_height_gdf, gba_height_gdf)
    enriched["levels"] = (enriched["final_height"] / LEVEL_HEIGHT).round().astype(int)
    enriched = enriched.drop(columns=["height", "min_height"], errors="ignore")
    rename_map = {"final_height": "height", "final_min_height": "min_height"}
    return ensure_export_columns(enriched.rename(columns=rename_map))


def prepare_overture_features(gdf, defaults, gba_height_gdf):
    """Make export features from Overture geometry while using GBA only for attributes."""
    features = derive_overture_height(gdf)
    features["final_height"] = features["reference_height"]
    features["height_source"] = np.where(features["final_height"].notna(), "overture", pd.NA)
    features["min_height"] = 0
    features["building"] = "yes"
    features["name"] = None
    features["osmid"] = [f"overture_{index}" for index in features.index]
    print(f"  Filled {fill_from_reference(features, gba_height_gdf, 'gba')} Overture heights from GBA.")
    missing = features["final_height"].isna()
    features.loc[missing, "final_height"] = defaults.get("yes", 4) * LEVEL_HEIGHT
    features.loc[missing, "height_source"] = "default_generic"
    features["levels"] = (features["final_height"] / LEVEL_HEIGHT).round().astype(int)
    features["height"] = features["final_height"]
    return ensure_export_columns(features)


def merge_overture_gap(osm_gdf, overture_gdf, defaults, gba_height_gdf):
    """Append only Overture geometries that do not intersect an OSM footprint."""
    if overture_gdf.empty:
        return osm_gdf
    osm_metric = osm_gdf.to_crs(METRIC_CRS)
    overture_metric = overture_gdf.to_crs(METRIC_CRS)
    joined = gpd.sjoin(overture_metric, osm_metric[["geometry"]], how="left", predicate="intersects")
    missing_indices = joined.loc[joined["index_right"].isna()].index.unique()
    missing = overture_gdf.loc[overture_gdf.index.isin(missing_indices)].copy()
    print(f"  Overture gap footprints: {len(missing)}")
    if missing.empty:
        return osm_gdf
    return gpd.GeoDataFrame(
        pd.concat([osm_gdf, prepare_overture_features(missing, defaults, gba_height_gdf)], ignore_index=True),
        crs=osm_gdf.crs,
    )


def save_geojson(gdf, path):
    gdf.to_file(path, driver="GeoJSON")


def main():
    defaults = load_defaults(DEFAULTS_FILE)
    with open(INPUT_BOUNDARY, "r") as file:
        boundary = shape(json.load(file)["features"][0]["geometry"])
    minx, miny, maxx, maxy = boundary.bounds
    print(f"Boundary: [{minx:.4f}, {miny:.4f}] to [{maxx:.4f}, {maxy:.4f}]")
    overture_full = load_overture_buildings(minx, miny, maxx, maxy)
    gba_full = load_gba_height_reference(minx, miny, maxx, maxy)
    print(f"Overture footprints in area: {len(overture_full)}")
    print(f"GBA height references in area: {len(gba_full)}")

    for subdir in ["fallback", "osm_only", "full_coverage"]:
        os.makedirs(os.path.join(OUTPUT_BASE, subdir), exist_ok=True)
    cell_width = (maxx - minx) / GRID_COLS
    cell_height = (maxy - miny) / GRID_ROWS
    cells_to_run = selected_cells()

    for row in range(GRID_ROWS):
        for column in range(GRID_COLS):
            if cells_to_run is not None and (row, column) not in cells_to_run:
                continue
            output_paths = [
                os.path.join(OUTPUT_BASE, subdir, f"chunk_{row}_{column}.geojson")
                for subdir in ["fallback", "osm_only", "full_coverage"]
            ]
            if not FORCE_REGENERATE and all(os.path.exists(path) for path in output_paths):
                print(f"Cell [{row},{column}] already exists; skipping.")
                continue
            cell = box(
                minx + column * cell_width,
                miny + row * cell_height,
                minx + (column + 1) * cell_width,
                miny + (row + 1) * cell_height,
            )
            try:
                print(f"Cell [{row},{column}]")
                osm = fetch_osm_data(cell)
                if osm is None or osm.empty:
                    print("  No OSM buildings available for this cell; skipping.")
                    continue
                overture_cell = overture_full.cx[cell.bounds[0]:cell.bounds[2], cell.bounds[1]:cell.bounds[3]].copy()
                gba_cell = gba_full.cx[cell.bounds[0]:cell.bounds[2], cell.bounds[1]:cell.bounds[3]].copy()
                osm_only = export_osm_features(osm, defaults, None, gba_cell)
                fallback = export_osm_features(osm, defaults, overture_cell, gba_cell)
                full_coverage = merge_overture_gap(fallback, overture_cell, defaults, gba_cell)
                save_geojson(fallback, output_paths[0])
                save_geojson(osm_only, output_paths[1])
                save_geojson(full_coverage, output_paths[2])
            except Exception as error:
                print(f"  FAILED: {error}")
                traceback.print_exc()
            time.sleep(2)


if __name__ == "__main__":
    main()
