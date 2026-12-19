from pathlib import Path
import sys
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

# Optional override if data/processed/ has multiple files.
# Example: MANUAL_INPUT_FILE = "data/processed/day3_samples.csv"
MANUAL_INPUT_FILE = "data/processed/day3_samples.csv"

DEM_PATH = Path("data/raw/dem/srtm_gl1_ditwah_30m.tif")
PROCESSED_DIR = Path("data/processed")
OUTPUT_PATH = PROCESSED_DIR / "day4_terrain_features.csv"

SUPPORTED_EXTS = {".csv", ".gpkg", ".geojson", ".parquet", ".shp"}
LON_CANDIDATES = ("lon", "lng", "longitude", "long", "x")
LAT_CANDIDATES = ("lat", "latitude", "y")
LABEL_CANDIDATES = ("label", "target", "landslide", "is_landslide", "class", "y")


def pick_input_file() -> Path:
    if MANUAL_INPUT_FILE:
        p = Path(MANUAL_INPUT_FILE)
        if not p.exists():
            sys.exit(f"ERROR: MANUAL_INPUT_FILE not found: {p}")
        return p

    if not PROCESSED_DIR.exists():
        sys.exit(f"ERROR: Folder not found: {PROCESSED_DIR}")

    candidates = [
        p for p in PROCESSED_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTS
        and not p.name.lower().startswith("day4_")
    ]
    if not candidates:
        sys.exit(
            f"ERROR: No Day 3 sample file ({', '.join(sorted(SUPPORTED_EXTS))}) "
            f"found in {PROCESSED_DIR}."
        )

    def sort_key(p: Path):
        name = p.name.lower()
        priority = 0 if ("day3" in name or "sample" in name) else 1
        return (priority, -p.stat().st_mtime)

    candidates.sort(key=sort_key)
    chosen = candidates[0]
    if len(candidates) > 1:
        print("Multiple files found in data/processed/:")
        for c in candidates:
            print(f"  - {c.name}")
        print(f"Using: {chosen.name} (set MANUAL_INPUT_FILE in the script if wrong)\n")
    return chosen


def find_col(columns, options):
    lower_map = {c.lower(): c for c in columns}
    for opt in options:
        if opt in lower_map:
            return lower_map[opt]
    return None


def load_samples(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext in {".gpkg", ".geojson", ".shp"}:
        import geopandas as gpd

        gdf = gpd.read_file(path)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)
        geom = gdf.geometry
        if not geom.geom_type.isin(["Point"]).all():
            print("Note: non-Point geometry detected; using centroids.")
            geom = geom.centroid
        df = pd.DataFrame(gdf.drop(columns="geometry"))
        if find_col(df.columns, LON_CANDIDATES) is None:
            df["lon"] = geom.x.values
        if find_col(df.columns, LAT_CANDIDATES) is None:
            df["lat"] = geom.y.values
    elif ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    else:
        sys.exit(f"ERROR: Unsupported file extension: {ext}")

    lon_col = find_col(df.columns, LON_CANDIDATES)
    lat_col = find_col(df.columns, LAT_CANDIDATES)
    if lon_col is None or lat_col is None:
        sys.exit(
            f"ERROR: Could not find lon/lat columns in {path.name}. "
            f"Columns present: {list(df.columns)}"
        )

    df = df.copy()
    if lon_col != "lon":
        df["lon"] = df[lon_col]
    if lat_col != "lat":
        df["lat"] = df[lat_col]
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    return df


def meters_per_degree(lat_deg: float):
    """WGS84 local arc length of 1 degree of latitude and longitude (meters)."""
    lat_rad = np.radians(lat_deg)
    m_lat = (
        111132.92
        - 559.82 * np.cos(2.0 * lat_rad)
        + 1.175 * np.cos(4.0 * lat_rad)
        - 0.0023 * np.cos(6.0 * lat_rad)
    )
    m_lon = (
        111412.84 * np.cos(lat_rad)
        - 93.5 * np.cos(3.0 * lat_rad)
        + 0.118 * np.cos(5.0 * lat_rad)
    )
    return m_lat, m_lon


def empty_features():
    return {
        "elevation_m": np.nan,
        "slope_deg": np.nan,
        "aspect_deg": np.nan,
        "aspect_sin": np.nan,
        "aspect_cos": np.nan,
        "curvature": np.nan,
        "local_relief_m": np.nan,
    }


def extract_features_for_point(src, lon: float, lat: float, res_lon: float, res_lat: float):
    if not (np.isfinite(lon) and np.isfinite(lat)):
        return empty_features()

    row, col = src.index(lon, lat)
    if row < 1 or row >= src.height - 1 or col < 1 or col >= src.width - 1:
        return empty_features()

    window = Window(col - 1, row - 1, 3, 3)
    block = src.read(1, window=window, masked=True)
    if np.ma.is_masked(block):
        return empty_features()

    z = np.asarray(block.data, dtype=np.float64)
    if not np.isfinite(z).all():
        return empty_features()

    # 3x3 neighborhood (North = row-1, South = row+1, West = col-1, East = col+1)
    z1, z2, z3 = z[0, 0], z[0, 1], z[0, 2]
    z4, z5, z6 = z[1, 0], z[1, 1], z[1, 2]
    z7, z8, z9 = z[2, 0], z[2, 1], z[2, 2]

    m_lat, m_lon = meters_per_degree(lat)
    dx = res_lon * m_lon
    dy = res_lat * m_lat

    # Horn's 3x3 slope gradient
    dz_dx = ((z3 + 2.0 * z6 + z9) - (z1 + 2.0 * z4 + z7)) / (8.0 * dx)
    dz_dy = ((z1 + 2.0 * z2 + z3) - (z7 + 2.0 * z8 + z9)) / (8.0 * dy)

    slope_deg = float(np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))))

    if slope_deg < 0.01:
        aspect_deg = -1.0
        aspect_sin = 0.0
        aspect_cos = 0.0
    else:
        aspect_deg = float((np.degrees(np.arctan2(-dz_dx, -dz_dy)) + 360.0) % 360.0)
        aspect_rad = np.radians(aspect_deg)
        aspect_sin = float(np.sin(aspect_rad))
        aspect_cos = float(np.cos(aspect_rad))

    # Total Laplacian curvature (+ = hollow/concave, - = ridge/convex)
    d2z_dx2 = (z4 - 2.0 * z5 + z6) / (dx * dx)
    d2z_dy2 = (z2 - 2.0 * z5 + z8) / (dy * dy)
    curvature = float(d2z_dx2 + d2z_dy2)

    local_relief_m = float(z.max() - z.min())

    return {
        "elevation_m": round(float(z5), 1),
        "slope_deg": round(slope_deg, 3),
        "aspect_deg": round(aspect_deg, 2),
        "aspect_sin": round(aspect_sin, 4),
        "aspect_cos": round(aspect_cos, 4),
        "curvature": round(curvature, 6),
        "local_relief_m": round(local_relief_m, 1),
    }


def main():
    if not DEM_PATH.exists():
        sys.exit(f"ERROR: DEM file not found: {DEM_PATH}")

    input_path = pick_input_file()
    print(f"Loading samples from: {input_path}")
    df = load_samples(input_path)
    total = len(df)
    print(f"Total sample points: {total}")

    print(f"Opening DEM: {DEM_PATH}")
    with rasterio.open(DEM_PATH) as src:
        if src.crs is None or src.crs.to_epsg() != 4326:
            sys.exit(f"ERROR: Expected DEM in EPSG:4326, got: {src.crs}")
        res_lon = abs(src.transform.a)
        res_lat = abs(src.transform.e)

        rows = []
        for idx, (lon, lat) in enumerate(zip(df["lon"], df["lat"]), start=1):
            rows.append(extract_features_for_point(src, lon, lat, res_lon, res_lat))
            if idx % 2000 == 0 or idx == total:
                print(f"  Processed {idx}/{total} points...")

    feat_df = pd.DataFrame(rows)
    out_df = pd.concat([df.reset_index(drop=True), feat_df], axis=1)

    feature_cols = [
        "elevation_m",
        "slope_deg",
        "aspect_deg",
        "aspect_sin",
        "aspect_cos",
        "curvature",
        "local_relief_m",
    ]
    missing_rows = int(out_df["slope_deg"].isna().sum())
    print(f"\nValid points extracted: {total - missing_rows}/{total} (missing/edge: {missing_rows})")

    print("\nFeature summary:")
    print(out_df[feature_cols].describe().loc[["min", "mean", "50%", "max"]].round(4))

    label_col = find_col(out_df.columns, LABEL_CANDIDATES)
    if label_col is not None:
        print(f"\nMean terrain values by '{label_col}':")
        print(
            out_df.groupby(label_col)[["elevation_m", "slope_deg", "curvature", "local_relief_m"]]
            .mean()
            .round(4)
        )

    out_df.to_csv(OUTPUT_PATH, index=False)
    size_kb = OUTPUT_PATH.stat().st_size / 1024.0
    print(f"\nSaved ML-ready terrain table -> {OUTPUT_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()