"""
Deprecated compatibility wrapper.

Use `fetch_overture_buildings_data.py` for the current fallback footprint flow.
"""

from fetch_overture_buildings_data import process_overture_data


if __name__ == "__main__":
    print(
        "fetch_gba_data.py is deprecated. Redirecting to "
        "fetch_overture_buildings_data.py ..."
    )
    process_overture_data()
