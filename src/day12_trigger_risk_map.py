from contextlib import ExitStack
from pathlib import Path
import re
import sys
import warnings

import geopandas as gpd
import joblib
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window, from_bounds

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 1. Input & Output Paths ----------
DEM_PATH = Path("data/raw/dem/srtm_gl1_ditwah_30m.tif")
AOI_PATH = Path("data/processed/day3_aoi_districts.geojson")
RAIN_DIR = Path("data/raw/rainfall")
LULC_DIR = Path("data/raw/lulc")
OSM_GPKG = Path("data/raw/osm/sri-lanka.gpkg")

MODEL_STATIC_PATH = Path("models/day10_best_static_model.joblib")
MODEL_FULL_PATH = Path("models/day10_best_full_model.joblib")
DAY9_TIF = Path("data/processed/day9_upgraded_risk_prob_map.tif")

OUT_STATIC_TIF = Path("data/processed/day12_static_risk_prob_map.tif")
OUT_FULL_TIF = Path("data/processed/day12_full_risk_prob_map.tif")
DOC_DIR = Path("doc")

# Keep STRIDE = 6 (~180 m grid) for exact pixel-for-pixel alignment with Day 7 & Day 9
STRIDE = 6
HALF = 7  # 15 x 15 native 30 m DEM patch (~450 m x 450 m), matching Day 8 & 9
CHUNK_OUT_ROWS = 40
BATCH_POINTS = 12000

# Verified GeoPackage layers & road filters (matching Day 10)
OSM_ROADS_LAYER = "gis_osm_roads_free"
OSM_WATERWAYS_LAYER = "gis_osm_waterways_free"
OSM_WATER_POLY_LAYER = "gis_osm_water_a_free"

NON_ROAD_FCLASSES = {"footway", "steps", "pedestrian", "cycleway", "bridleway"}
MAJOR_ROAD_FCLASSES = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
}

# Cyclone Ditwah rainfall date windows (matching Day 10)
ANTE_START = "2025-11-12"
ANTE_END = "2025-11-25"
STORM_START = "2025-11-26"
STORM_END = "2025-11-30"

DISTRICT_CANDIDATES = (
    "district",
    "shapename",
    "adm2_en",
    "adm2",
    "district_name",
    "name",
    "region",
)


# ---------- 2. Helper Functions ----------
def find_col(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def meters_per_degree(lat_deg):
    """WGS84 local arc length (meters per degree) matching Day 4, 7, 8, 9 & 11."""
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


def compute_terrain_features(patches, dx, dy):
    """Vectorized 23 terrain features (6 base Day 4 + 17 multi-scale Day 8)."""
    p3 = patches[:, HALF - 1 : HALF + 2, HALF - 1 : HALF + 2]
    z1, z2, z3 = p3[:, 0, 0], p3[:, 0, 1], p3[:, 0, 2]
    z4, z5, z6 = p3[:, 1, 0], p3[:, 1, 1], p3[:, 1, 2]
    z7, z8, z9 = p3[:, 2, 0], p3[:, 2, 1], p3[:, 2, 2]

    # --- 6 Base terrain features ---
    dz_dx = ((z3 + 2.0 * z6 + z9) - (z1 + 2.0 * z4 + z7)) / (8.0 * dx)
    dz_dy = ((z1 + 2.0 * z2 + z3) - (z7 + 2.0 * z8 + z9)) / (8.0 * dy)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

    flat = slope_deg < 0.01
    aspect_deg = (np.degrees(np.arctan2(-dz_dx, -dz_dy)) + 360.0) % 360.0
    aspect_rad = np.radians(aspect_deg)
    aspect_sin = np.where(flat, 0.0, np.sin(aspect_rad))
    aspect_cos = np.where(flat, 0.0, np.cos(aspect_rad))

    d2z_dx2 = (z4 - 2.0 * z5 + z6) / (dx * dx)
    d2z_dy2 = (z2 - 2.0 * z5 + z8) / (dy * dy)
    curvature = d2z_dx2 + d2z_dy2
    local_relief_m = np.max(p3, axis=(1, 2)) - np.min(p3, axis=(1, 2))

    # --- 3 Micro-terrain features ---
    tri_90m = np.sqrt(np.sum((p3 - z5[:, None, None]) ** 2, axis=(1, 2)))
    p = (z6 - z4) / (2.0 * dx)
    q = (z2 - z8) / (2.0 * dy)
    s_xy = (z3 - z1 - z9 + z7) / (4.0 * dx * dy)
    p2q2 = p * p + q * q
    steep = p2q2 >= 1e-4

    denom_prof = np.where(steep, p2q2 * ((1.0 + p2q2) ** 1.5), 1.0)
    denom_plan = np.where(steep, p2q2 * np.sqrt(1.0 + p2q2), 1.0)
    prof_curv = np.where(
        steep,
        np.clip(
            (d2z_dx2 * p * p + 2.0 * s_xy * p * q + d2z_dy2 * q * q) / denom_prof,
            -0.2,
            0.2,
        ),
        0.0,
    )
    plan_curv = np.where(
        steep,
        np.clip(
            (d2z_dx2 * q * q - 2.0 * s_xy * p * q + d2z_dy2 * p * p) / denom_plan,
            -0.2,
            0.2,
        ),
        0.0,
    )

    def elev_stats(sub, zc):
        flat_sub = sub.reshape(sub.shape[0], -1)
        mean_v = np.nanmean(flat_sub, axis=1)
        std_v = np.nanstd(flat_sub, axis=1)
        relief_v = np.nanmax(flat_sub, axis=1) - np.nanmin(flat_sub, axis=1)
        return zc - mean_v, relief_v, std_v

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tpi_150, relief_150, _ = elev_stats(patches[:, 5:10, 5:10], z5)
        tpi_330, relief_330, std_330 = elev_stats(patches[:, 2:13, 2:13], z5)
        tpi_450, relief_450, _ = elev_stats(patches, z5)

        flat15 = patches.reshape(patches.shape[0], -1)
        cnt15 = np.isfinite(flat15).sum(axis=1)
        le_cnt = (flat15 <= z5[:, None]).sum(axis=1)
        elev_pct_450 = np.where(cnt15 > 0, le_cnt / np.maximum(cnt15, 1), np.nan)

        dx3 = dx[:, None, None]
        dy3 = dy[:, None, None]
        z1g, z2g, z3g = patches[:, :-2, :-2], patches[:, :-2, 1:-1], patches[:, :-2, 2:]
        z4g, z6g = patches[:, 1:-1, :-2], patches[:, 1:-1, 2:]
        z7g, z8g, z9g = patches[:, 2:, :-2], patches[:, 2:, 1:-1], patches[:, 2:, 2:]
        dzdx_g = ((z3g + 2.0 * z6g + z9g) - (z1g + 2.0 * z4g + z7g)) / (8.0 * dx3)
        dzdy_g = ((z1g + 2.0 * z2g + z3g) - (z7g + 2.0 * z8g + z9g)) / (8.0 * dy3)
        slope_grid = np.degrees(np.arctan(np.hypot(dzdx_g, dzdy_g)))

        s150 = slope_grid[:, 5:8, 5:8].reshape(patches.shape[0], -1)
        s_mean_150 = np.nanmean(s150, axis=1)
        s_std_150 = np.nanstd(s150, axis=1)
        s_max_150 = np.nanmax(s150, axis=1)

        s330 = slope_grid[:, 2:11, 2:11].reshape(patches.shape[0], -1)
        s_mean_330 = np.nanmean(s330, axis=1)
        s_std_330 = np.nanstd(s330, axis=1)

    return {
        "elevation_m": z5,
        "slope_deg": slope_deg,
        "aspect_sin": aspect_sin,
        "aspect_cos": aspect_cos,
        "curvature": curvature,
        "local_relief_m": local_relief_m,
        "tri_90m": tri_90m,
        "prof_curv": prof_curv,
        "plan_curv": plan_curv,
        "tpi_150m": tpi_150,
        "tpi_330m": tpi_330,
        "tpi_450m": tpi_450,
        "relief_150m": relief_150,
        "relief_330m": relief_330,
        "relief_450m": relief_450,
        "elev_std_330m": std_330,
        "elev_pct_rank_450m": elev_pct_450,
        "slope_mean_150m": s_mean_150,
        "slope_std_150m": s_std_150,
        "slope_max_150m": s_max_150,
        "slope_mean_330m": s_mean_330,
        "slope_std_330m": s_std_330,
        "slope_diff_30_330": slope_deg - s_mean_330,
    }


def load_chirps_stack():
    """Load the small clipped Cyclone Ditwah CHIRPS rasters into RAM once."""
    tifs = sorted(RAIN_DIR.glob("*.tif"))
    if not tifs:
        sys.exit(f"ERROR: No CHIRPS GeoTIFFs found in {RAIN_DIR}")

    date_re = re.compile(r"(\d{4}-\d{2}-\d{2})")
    ante_stack, storm_stack = [], []
    for p in tifs:
        m = date_re.search(p.name)
        if not m:
            continue
        d_str = m.group(1)
        if not (ANTE_START <= d_str <= ANTE_END or STORM_START <= d_str <= STORM_END):
            continue
        with rasterio.open(p) as src:
            arr = src.read(1).astype(np.float64)
            nodata = src.nodata
            if nodata is not None:
                arr[arr == nodata] = np.nan
            arr[~np.isfinite(arr)] = np.nan
            arr[arr < 0.0] = np.nan
            item = (arr, src.transform)
        if ANTE_START <= d_str <= ANTE_END:
            ante_stack.append(item)
        else:
            storm_stack.append(item)

    if not ante_stack or not storm_stack:
        sys.exit("ERROR: Missing antecedent or storm CHIRPS files in data/raw/rainfall.")
    print(f"Loaded CHIRPS rasters: {len(ante_stack)} antecedent + {len(storm_stack)} storm days")
    return ante_stack, storm_stack


def sample_chirps_batch(lons, lats, ante_stack, storm_stack):
    """Fast vectorized lookup of rainfall values from cached CHIRPS arrays."""
    n = len(lons)

    def stack_vals(items):
        mat = np.full((len(items), n), np.nan, dtype=np.float64)
        for i, (arr, t) in enumerate(items):
            h, w = arr.shape
            cols = np.floor((lons - t.c) / t.a).astype(np.int64)
            rows = np.floor((lats - t.f) / t.e).astype(np.int64)
            ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
            mat[i, ok] = arr[rows[ok], cols[ok]]
        return mat

    a_mat = stack_vals(ante_stack)
    s_mat = stack_vals(storm_stack)
    a_cnt = np.isfinite(a_mat).sum(axis=0)
    s_cnt = np.isfinite(s_mat).sum(axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rain_ante = np.where(a_cnt > 0, np.nansum(a_mat, axis=0), np.nan)
        rain_storm = np.where(s_cnt > 0, np.nansum(s_mat, axis=0), np.nan)
        rain_peak = np.where(s_cnt > 0, np.nanmax(s_mat, axis=0), np.nan)

    return {
        "rain_ante_14d_mm": rain_ante,
        "rain_storm_5d_mm": rain_storm,
        "rain_peak_1d_mm": rain_peak,
    }


def sample_lulc_batch(lons, lats, lulc_sources):
    """Read only the small strip window from ESA WorldCover 10 m tiles (low RAM)."""
    n = len(lons)
    codes = np.zeros(n, dtype=np.int32)

    for src in lulc_sources:
        b = src.bounds
        mask = (
            (lons >= b.left)
            & (lons <= b.right)
            & (lats >= b.bottom)
            & (lats <= b.top)
            & (codes <= 0)
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            continue

        sub_lons = lons[idxs]
        sub_lats = lats[idxs]
        win = from_bounds(
            max(b.left, float(sub_lons.min())),
            max(b.bottom, float(sub_lats.min())),
            min(b.right, float(sub_lons.max())),
            min(b.top, float(sub_lats.max())),
            src.transform,
        )
        col_off = max(0, int(np.floor(win.col_off)) - 1)
        row_off = max(0, int(np.floor(win.row_off)) - 1)
        col_end = min(src.width, int(np.ceil(win.col_off + win.width)) + 1)
        row_end = min(src.height, int(np.ceil(win.row_off + win.height)) + 1)
        if col_end <= col_off or row_end <= row_off:
            continue

        rwin = Window(col_off, row_off, col_end - col_off, row_end - row_off)
        arr = src.read(1, window=rwin)
        wt = src.window_transform(rwin)
        cols = np.floor((sub_lons - wt.c) / wt.a).astype(np.int64)
        rows = np.floor((sub_lats - wt.f) / wt.e).astype(np.int64)
        ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])

        vals = np.zeros(len(idxs), dtype=np.int32)
        vals[ok] = arr[rows[ok], cols[ok]].astype(np.int32)
        valid = vals > 0
        if src.nodata is not None:
            valid &= vals != int(src.nodata)
        codes[idxs[valid]] = vals[valid]

    valid_mask = codes > 0
    return {
        "lulc_tree": np.where(valid_mask, (codes == 10).astype(float), np.nan),
        "lulc_grass_shrub": np.where(
            valid_mask, np.isin(codes, [20, 30]).astype(float), np.nan
        ),
        "lulc_cropland": np.where(valid_mask, (codes == 40).astype(float), np.nan),
        "lulc_builtup": np.where(valid_mask, (codes == 50).astype(float), np.nan),
        "lulc_bare": np.where(valid_mask, (codes == 60).astype(float), np.nan),
        "lulc_water_wet": np.where(
            valid_mask, np.isin(codes, [80, 90, 95]).astype(float), np.nan
        ),
    }


def load_osm_indices(bbox_4326):
    """Load roads, waterways & water polygons once in UTM 44N (meters) and build spatial indexes."""
    if not OSM_GPKG.exists():
        sys.exit(f"ERROR: OSM GeoPackage not found: {OSM_GPKG}")

    def read_utm(layer_name):
        gdf = gpd.read_file(OSM_GPKG, layer=layer_name, bbox=bbox_4326)
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=4326)
        gdf = gdf[gdf.geometry.notnull() & (~gdf.geometry.is_empty)].copy()
        if len(gdf) == 0:
            return gdf.to_crs(epsg=32644)
        return gdf.to_crs(epsg=32644).reset_index(drop=True)

    print("Loading OSM layers & building spatial indexes (one-time)...")
    roads = read_utm(OSM_ROADS_LAYER)
    if "fclass" in roads.columns:
        veh = roads[~roads["fclass"].isin(NON_ROAD_FCLASSES)].reset_index(drop=True)
        maj = roads[roads["fclass"].isin(MAJOR_ROAD_FCLASSES)].reset_index(drop=True)
        if len(veh) == 0:
            veh = roads
        if len(maj) == 0:
            maj = veh
    else:
        veh = roads
        maj = roads

    waterways = read_utm(OSM_WATERWAYS_LAYER)
    water_a = None
    try:
        wa = read_utm(OSM_WATER_POLY_LAYER)
        if len(wa) > 0:
            water_a = wa
    except Exception as exc:
        print(f"  NOTE: Skipping {OSM_WATER_POLY_LAYER} ({exc})")

    print(
        f"  OSM ready: veh_roads={len(veh):,} | major_roads={len(maj):,} | "
        f"waterways={len(waterways):,} | water_polys={0 if water_a is None else len(water_a):,}"
    )

    # Touch .sindex once so the R-tree is built before the prediction loop starts
    return {
        "veh": (veh, veh.sindex if len(veh) > 0 else None),
        "maj": (maj, maj.sindex if len(maj) > 0 else None),
        "stream": (waterways, waterways.sindex if len(waterways) > 0 else None),
        "water_a": (water_a, water_a.sindex if water_a is not None and len(water_a) > 0 else None),
    }


def nearest_distance_fast(pts_utm, layer_pair):
    """Fast nearest distance in meters using pre-built STRtree with safe fallback."""
    target_gdf, sindex_tgt = layer_pair
    n = len(pts_utm)
    if n == 0 or target_gdf is None or len(target_gdf) == 0 or sindex_tgt is None:
        return np.full(n, np.nan, dtype=np.float64)

    try:
        indices, dists = sindex_tgt.nearest(
            pts_utm.geometry, return_all=False, return_distance=True
        )
        out = np.full(n, np.nan, dtype=np.float64)
        for src_i, d_m in zip(indices[0], dists):
            if np.isnan(out[src_i]) or d_m < out[src_i]:
                out[src_i] = float(d_m)
        return out
    except Exception:
        tgt = target_gdf[["geometry"]]
        joined = gpd.sjoin_nearest(pts_utm, tgt, how="left", distance_col="dist_m")
        return (
            joined.groupby(level=0)["dist_m"]
            .min()
            .reindex(range(n))
            .to_numpy(dtype=np.float64)
        )


def compute_osm_batch(lons, lats, osm_idx):
    pts_utm = gpd.GeoDataFrame(
        index=range(len(lons)),
        geometry=gpd.points_from_xy(lons, lats),
        crs="EPSG:4326",
    ).to_crs(epsg=32644)

    dist_road = nearest_distance_fast(pts_utm, osm_idx["veh"])
    dist_major = nearest_distance_fast(pts_utm, osm_idx["maj"])
    dist_stream = nearest_distance_fast(pts_utm, osm_idx["stream"])
    dist_poly = nearest_distance_fast(pts_utm, osm_idx["water_a"])
    dist_water = np.fmin(dist_stream, dist_poly)
    return {
        "dist_road_m": dist_road,
        "dist_major_road_m": dist_major,
        "dist_water_m": dist_water,
    }


def save_geotiff(path, grid, crs, transform):
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": -9999.0,
        "width": grid.shape[1],
        "height": grid.shape[0],
        "count": 1,
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
    }
    tif_data = np.where(np.isfinite(grid), grid, -9999.0).astype(np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(tif_data, 1)
    mb = path.stat().st_size / (1024.0 * 1024.0)
    print(f"Saved private GeoTIFF -> {path} ({mb:.2f} MB)")


def add_district_labels(ax, dist_names, gdf):
    for d_name, geom in zip(dist_names, gdf.geometry):
        rp = geom.representative_point()
        ax.text(
            rp.x,
            rp.y,
            d_name,
            fontsize=7.6,
            fontweight="bold",
            ha="center",
            va="center",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#444444", alpha=0.76),
        )


def district_metrics(grid, dist_id_grid, dist_names, px_area_rows, prefix):
    out = {}
    for d_id, d_name in enumerate(dist_names, start=1):
        rr, cc = np.where((dist_id_grid == d_id) & np.isfinite(grid))
        if len(rr) == 0:
            continue
        p = grid[rr, cc]
        areas = px_area_rows[rr]
        high_plus = p >= 0.50
        out[d_name] = {
            f"{prefix}_area_sqkm": round(float(areas.sum()), 1),
            f"{prefix}_mean_prob": round(float(p.mean()), 4),
            f"{prefix}_pct_low": round(float((p < 0.25).mean() * 100.0), 2),
            f"{prefix}_pct_mod": round(float(((p >= 0.25) & (p < 0.50)).mean() * 100.0), 2),
            f"{prefix}_pct_high": round(float(((p >= 0.50) & (p < 0.75)).mean() * 100.0), 2),
            f"{prefix}_pct_vhigh": round(float((p >= 0.75).mean() * 100.0), 2),
            f"{prefix}_high_plus_pct": round(float(high_plus.mean() * 100.0), 2),
            f"{prefix}_high_plus_sqkm": round(float(areas[high_plus].sum()), 1),
        }
    return out


# ---------- 3. Main Execution ----------
def main():
    for req in (DEM_PATH, AOI_PATH, OSM_GPKG):
        if not req.exists():
            sys.exit(f"ERROR: Required file not found: {req}")

    models_to_run = []
    for tag, path, out_tif in [
        ("static", MODEL_STATIC_PATH, OUT_STATIC_TIF),
        ("full", MODEL_FULL_PATH, OUT_FULL_TIF),
    ]:
        if path.exists():
            bundle = joblib.load(path)
            models_to_run.append(
                {
                    "tag": tag,
                    "model": bundle["model"],
                    "name": bundle.get("model_name", tag),
                    "features": list(bundle["features"]),
                    "auc": float(bundle.get("spatial_oof_auc", np.nan)),
                    "out_tif": out_tif,
                }
            )
            print(
                f"Loaded [{tag}] model: {bundle.get('model_name', tag)} | "
                f"{len(bundle['features'])} features | Spatial CV AUC = {bundle.get('spatial_oof_auc', np.nan):.4f}"
            )
        else:
            print(f"WARNING: Model not found, skipping [{tag}]: {path}")

    if not models_to_run:
        sys.exit("ERROR: No Day 10 models found in models/. Run src/day10_extract_and_train.py first.")

    need_rain = any(m["tag"] == "full" for m in models_to_run)
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FULL_TIF.parent.mkdir(parents=True, exist_ok=True)

    gdf = gpd.read_file(AOI_PATH)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    gdf = gdf[gdf.geometry.notnull() & (~gdf.geometry.is_empty)].reset_index(drop=True)

    dist_col = find_col(gdf.columns, DISTRICT_CANDIDATES)
    dist_names = (
        [str(x).strip() for x in gdf[dist_col]]
        if dist_col is not None
        else [f"District_{i}" for i in range(1, len(gdf) + 1)]
    )
    print(f"Districts ({len(dist_names)}): {', '.join(dist_names)}")

    b = gdf.total_bounds
    pad = 0.15
    osm_bbox = (float(b[0] - pad), float(b[1] - pad), float(b[2] + pad), float(b[3] + pad))
    osm_idx = load_osm_indices(osm_bbox)

    ante_stack, storm_stack = (load_chirps_stack() if need_rain else ([], []))

    lulc_files = sorted(LULC_DIR.glob("*.tif"))
    if not lulc_files:
        sys.exit(f"ERROR: No ESA WorldCover GeoTIFFs found in {LULC_DIR}")
    print(f"Using {len(lulc_files)} WorldCover tile(s): {[p.name for p in lulc_files]}")

    offs = np.arange(-HALF, HALF + 1)
    prob_grids = {}

    with ExitStack() as stack:
        src = stack.enter_context(rasterio.open(DEM_PATH))
        if src.crs is None or src.crs.to_epsg() != 4326:
            sys.exit(f"ERROR: Expected DEM in EPSG:4326, got {src.crs}")
        if src.transform.b != 0 or src.transform.d != 0:
            sys.exit("ERROR: Rotated DEM transform is not supported.")

        lulc_sources = [stack.enter_context(rasterio.open(p)) for p in lulc_files]

        src_crs = src.crs
        res_lon = abs(src.transform.a)
        res_lat = abs(src.transform.e)
        src_rows = np.arange(1, src.height - 1, STRIDE)
        src_cols = np.arange(1, src.width - 1, STRIDE)
        out_h, out_w = len(src_rows), len(src_cols)

        cx0, cy0 = src.xy(int(src_rows[0]), int(src_cols[0]))
        out_res_x = src.transform.a * STRIDE
        out_res_y = src.transform.e * STRIDE
        out_transform = Affine(
            out_res_x, 0.0, cx0 - out_res_x / 2.0,
            0.0, out_res_y, cy0 - out_res_y / 2.0,
        )
        col_lons = cx0 + np.arange(out_w, dtype=np.float64) * out_res_x
        row_lats = cy0 + np.arange(out_h, dtype=np.float64) * out_res_y

        shapes = [(geom, idx) for idx, geom in enumerate(gdf.geometry, start=1)]
        dist_id_grid = rasterize(
            shapes=shapes,
            out_shape=(out_h, out_w),
            transform=out_transform,
            fill=0,
            dtype=np.uint8,
        )
        print(
            f"Output grid: {out_w} x {out_h} (~{STRIDE * 30} m) | "
            f"Pixels inside 7 districts: {int((dist_id_grid > 0).sum()):,}"
        )

        for m in models_to_run:
            prob_grids[m["tag"]] = np.full((out_h, out_w), np.nan, dtype=np.float32)

        valid_counts = {m["tag"]: 0 for m in models_to_run}

        for o_start in range(0, out_h, CHUNK_OUT_ROWS):
            o_end = min(o_start + CHUNK_OUT_ROWS, out_h)
            chunk_mask = dist_id_grid[o_start:o_end, :] > 0
            if not chunk_mask.any():
                continue

            r_first = int(src_rows[o_start])
            r_last = int(src_rows[o_end - 1])
            win_top = r_first - HALF
            win_h = (r_last - r_first) + 2 * HALF + 1

            arr = src.read(
                1,
                window=Window(-HALF, win_top, src.width + 2 * HALF, win_h),
                boundless=True,
                masked=True,
            )
            z_all = np.ma.filled(arr.astype(np.float64), np.nan)
            loc_r_lut = src_rows[o_start:o_end] - win_top
            loc_c_lut = src_cols + HALF

            vr_all, vc_all = np.where(chunk_mask)
            n_chunk = len(vr_all)

            for b_start in range(0, n_chunk, BATCH_POINTS):
                b_end = min(b_start + BATCH_POINTS, n_chunk)
                b_vr = vr_all[b_start:b_end]
                b_vc = vc_all[b_start:b_end]

                r_idx = loc_r_lut[b_vr]
                c_idx = loc_c_lut[b_vc]
                rr = r_idx[:, None, None] + offs[None, :, None]
                cc = c_idx[:, None, None] + offs[None, None, :]
                patches = z_all[rr, cc]

                p3_ok = np.all(
                    np.isfinite(patches[:, HALF - 1 : HALF + 2, HALF - 1 : HALF + 2]),
                    axis=(1, 2),
                )
                if not p3_ok.any():
                    continue

                patches = patches[p3_ok]
                b_vr = b_vr[p3_ok]
                b_vc = b_vc[p3_ok]

                lat_v = row_lats[o_start + b_vr]
                lon_v = col_lons[b_vc]
                m_lat, m_lon = meters_per_degree(lat_v)
                dx = res_lon * m_lon
                dy = res_lat * m_lat

                feat_dict = {}
                feat_dict.update(compute_terrain_features(patches, dx, dy))
                feat_dict.update(sample_lulc_batch(lon_v, lat_v, lulc_sources))
                feat_dict.update(compute_osm_batch(lon_v, lat_v, osm_idx))
                if need_rain:
                    feat_dict.update(sample_chirps_batch(lon_v, lat_v, ante_stack, storm_stack))

                for m in models_to_run:
                    fcols = m["features"]
                    missing = [c for c in fcols if c not in feat_dict]
                    if missing:
                        sys.exit(f"ERROR: [{m['tag']}] model expects missing features: {missing}")

                    X_mat = np.column_stack([feat_dict[c] for c in fcols])
                    row_ok = np.all(np.isfinite(X_mat), axis=1)
                    if not row_ok.any():
                        continue

                    X_df = pd.DataFrame({c: feat_dict[c][row_ok] for c in fcols})
                    probs = m["model"].predict_proba(X_df)[:, 1].astype(np.float32)
                    prob_grids[m["tag"]][o_start + b_vr[row_ok], b_vc[row_ok]] = probs
                    valid_counts[m["tag"]] += len(probs)

            status_str = " | ".join(f"{k}={v:,}" for k, v in valid_counts.items())
            print(f"  Predicted rows {o_end}/{out_h} ({status_str})")

    print("")
    for m in models_to_run:
        save_geotiff(m["out_tif"], prob_grids[m["tag"]], src_crs, out_transform)

    # Load Day 9 map for exact pixel-for-pixel comparison
    day9_grid = None
    if DAY9_TIF.exists():
        with rasterio.open(DAY9_TIF) as d9_src:
            t_ok = np.allclose(
                [d9_src.transform.a, d9_src.transform.c, d9_src.transform.e, d9_src.transform.f],
                [out_transform.a, out_transform.c, out_transform.e, out_transform.f],
                atol=1e-6,
            )
            if d9_src.shape == (out_h, out_w) and t_ok:
                day9_grid = np.ma.filled(d9_src.read(1, masked=True).astype(np.float32), np.nan)
                day9_grid[day9_grid < -100.0] = np.nan
            else:
                print(f"NOTE: Skipping Day 9 comparison ({DAY9_TIF} grid differs).")

    # District-level statistical summary
    m_lat_rows, m_lon_rows = meters_per_degree(row_lats)
    px_area_rows = (abs(out_res_x) * m_lon_rows * abs(out_res_y) * m_lat_rows) / 1e6

    merged = {d: {"district": d} for d in dist_names}
    if day9_grid is not None:
        d9_m = district_metrics(day9_grid, dist_id_grid, dist_names, px_area_rows, "day9")
        for d, vals in d9_m.items():
            merged[d].update(vals)

    for tag in ("static", "full"):
        if tag in prob_grids:
            tm = district_metrics(prob_grids[tag], dist_id_grid, dist_names, px_area_rows, tag)
            for d, vals in tm.items():
                merged[d].update(vals)

    summary_df = pd.DataFrame(list(merged.values()))
    if day9_grid is not None and "full_high_plus_pct" in summary_df.columns:
        summary_df["diff_full_vs_d9_pp"] = (
            summary_df["full_high_plus_pct"] - summary_df["day9_high_plus_pct"]
        ).round(2)
    if day9_grid is not None and "static_high_plus_pct" in summary_df.columns:
        summary_df["diff_static_vs_d9_pp"] = (
            summary_df["static_high_plus_pct"] - summary_df["day9_high_plus_pct"]
        ).round(2)

    sort_col = "full_high_plus_pct" if "full_high_plus_pct" in summary_df.columns else "static_high_plus_pct"
    summary_df = summary_df.sort_values(sort_col, ascending=False).reset_index(drop=True)
    csv_path = DOC_DIR / "day12_district_risk_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    show_cols = ["district"]
    for c in [
        "day9_high_plus_pct",
        "static_mean_prob",
        "static_high_plus_pct",
        "full_mean_prob",
        "full_high_plus_pct",
        "diff_full_vs_d9_pp",
    ]:
        if c in summary_df.columns:
            show_cols.append(c)
    print("\nDay 12 District Summary (High + Very High >= 0.50):")
    print(summary_df[show_cols].to_string(index=False))

    # Map extent & colormaps
    extent = [
        out_transform.c,
        out_transform.c + out_w * out_transform.a,
        out_transform.f + out_h * out_transform.e,
        out_transform.f,
    ]
    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_bad(color="#F2F2F2")
    diff_cmap = plt.get_cmap("RdBu_r").copy()
    diff_cmap.set_bad(color="#F2F2F2")

    model_info = {m["tag"]: m for m in models_to_run}

    # ---------- Chart 1: Day 12 Static vs Full Maps ----------
    if "static" in prob_grids and "full" in prob_grids:
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.8))
        fig.suptitle(
            "Day 12: Structural Susceptibility (32 feats) vs Cyclone Ditwah Hazard (35 feats)",
            fontsize=13,
            fontweight="bold",
        )
        for ax, tag, title_lbl in [
            (
                axes[0],
                "static",
                f"Static: Terrain + OSM + LULC (32 feats)\n{model_info['static']['name']} | AUC={model_info['static']['auc']:.3f}",
            ),
            (
                axes[1],
                "full",
                f"Full: + Ditwah Rainfall (35 feats)\n{model_info['full']['name']} | AUC={model_info['full']['auc']:.3f}",
            ),
        ]:
            im = ax.imshow(prob_grids[tag], extent=extent, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
            gdf.boundary.plot(ax=ax, color="#222222", linewidth=0.75)
            add_district_labels(ax, dist_names, gdf)
            ax.set_title(title_lbl, fontsize=10.3, fontweight="bold")
            ax.set_xlabel("Longitude (°E)")
            if ax is axes[0]:
                ax.set_ylabel("Latitude (°N)")
            ax.grid(alpha=0.22, linestyle="--")
            cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.025)
            cb.set_label("Susceptibility / Hazard (0–1)", fontsize=8.8)

        fig.tight_layout(rect=[0, 0, 1, 0.92])
        maps_path = DOC_DIR / "day12_trigger_risk_maps.png"
        fig.savefig(maps_path, dpi=150)
        plt.close(fig)

    # ---------- Chart 2: Day 9 vs Day 12 Comparison ----------
    comp_tag = "full" if "full" in prob_grids else "static"
    comp_path = DOC_DIR / "day12_day9_vs_day12_comparison.png"
    if day9_grid is not None:
        comp_grid = prob_grids[comp_tag]
        diff_grid = comp_grid - day9_grid

        both = np.isfinite(comp_grid) & np.isfinite(day9_grid)
        if both.any():
            dv = comp_grid[both] - day9_grid[both]
            print(
                f"\nDay 12 ({comp_tag}) vs Day 9 ({int(both.sum()):,} matched cells):\n"
                f"  Mean prob: Day 9 = {day9_grid[both].mean():.4f} | Day 12 = {comp_grid[both].mean():.4f}\n"
                f"  Mean diff (Day 12 - Day 9): {dv.mean():+.4f} | Mean |diff|: {np.abs(dv).mean():.4f}"
            )

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2))
        fig.suptitle(
            f"Day 9 (Terrain 23) vs Day 12 ({comp_tag.title()} Trigger-Aware Model)",
            fontsize=13.5,
            fontweight="bold",
        )
        panels = [
            (axes[0], day9_grid, cmap, 0.0, 1.0, "Day 9 Terrain Only (23 feats)", "Probability (0–1)"),
            (
                axes[1],
                comp_grid,
                cmap,
                0.0,
                1.0,
                f"Day 12 {comp_tag.title()} ({len(model_info[comp_tag]['features'])} feats)",
                "Probability (0–1)",
            ),
            (
                axes[2],
                diff_grid,
                diff_cmap,
                -0.35,
                0.35,
                "Difference (Day 12 − Day 9)",
                "Red = Higher | Blue = Lower",
            ),
        ]
        for ax, data, cm, vmin, vmax, title, clbl in panels:
            im = ax.imshow(data, extent=extent, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
            gdf.boundary.plot(ax=ax, color="#222222", linewidth=0.7)
            add_district_labels(ax, dist_names, gdf)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Longitude (°E)")
            if ax is axes[0]:
                ax.set_ylabel("Latitude (°N)")
            ax.grid(alpha=0.22, linestyle="--")
            cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
            cb.set_label(clbl, fontsize=8.5)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(comp_path, dpi=150)
        plt.close(fig)

    # ---------- Chart 3: District Grouped Bar Comparison ----------
    plot_df = summary_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot_df))
    series = []
    if "day9_high_plus_pct" in plot_df.columns:
        series.append(("day9_high_plus_pct", "Day 9: Terrain (23)", "#4C78A8"))
    if "static_high_plus_pct" in plot_df.columns:
        series.append(("static_high_plus_pct", "Day 12: Static (32)", "#54A24B"))
    if "full_high_plus_pct" in plot_df.columns:
        series.append(("full_high_plus_pct", "Day 12: Full + Ditwah Rain (35)", "#E45756"))

    bar_h = 0.78 / max(len(series), 1)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for i, (col, label, color) in enumerate(series):
        offset = (i - (len(series) - 1) / 2.0) * bar_h
        vals = plot_df[col].to_numpy()
        ax.barh(y_pos + offset, vals, height=bar_h, color=color, label=label)
        for j, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(v + 0.8, y_pos[j] + offset, f"{v:.1f}%", va="center", fontsize=7.6)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["district"])
    ax.set_xlim(0, 108)
    ax.set_xlabel("Share of District in High + Very High Risk (Probability ≥ 0.50)")
    ax.set_title(
        "Day 12: High-Risk Share by District Across Feature Generations",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, -0.20), ncol=len(series), fontsize=8.8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    chart_path = DOC_DIR / "day12_district_risk_chart.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved public doc outputs:")
    print(f"  - {csv_path}")
    if "static" in prob_grids and "full" in prob_grids:
        print(f"  - {DOC_DIR / 'day12_trigger_risk_maps.png'}")
    if day9_grid is not None:
        print(f"  - {comp_path}")
    print(f"  - {chart_path}")


if __name__ == "__main__":
    main()