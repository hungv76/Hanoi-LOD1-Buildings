"""Atomically merge the published full-coverage GeoJSON chunks into one file."""

import json
import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
CHUNK_DIR = SCRIPT_DIR.parent / "data/legacy_viewer_data/full_coverage"
OUTPUT_PATH = CHUNK_DIR / "full_coverage_merged.geojson"


def main():
    chunk_paths = sorted(CHUNK_DIR.glob("chunk_*.geojson"))
    if not chunk_paths:
        raise RuntimeError(f"No chunk GeoJSON files found in {CHUNK_DIR}")

    temporary_path = OUTPUT_PATH.with_suffix(".geojson.tmp")
    feature_count = 0
    with open(temporary_path, "w", encoding="utf-8") as output:
        output.write('{"type":"FeatureCollection","features":[\n')
        first_feature = True
        for chunk_path in chunk_paths:
            with open(chunk_path, "r", encoding="utf-8") as chunk_file:
                collection = json.load(chunk_file)
            if collection.get("type") != "FeatureCollection":
                raise ValueError(f"Expected FeatureCollection: {chunk_path}")
            for feature in collection.get("features", []):
                if not first_feature:
                    output.write(",\n")
                json.dump(feature, output, ensure_ascii=False, separators=(",", ":"))
                first_feature = False
                feature_count += 1
        output.write("\n]}")
    os.replace(temporary_path, OUTPUT_PATH)
    print(f"Merged {feature_count} features into {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
