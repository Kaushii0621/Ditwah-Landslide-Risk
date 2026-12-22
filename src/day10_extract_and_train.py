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
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# Input paths
FEATURES_DAY8_CSV = Path("data/processed/day8_multiscale_features.csv")
MODEL_DAY8_PATH = Path("models/day8_best_upgraded_model.joblib")
AOI_PATH = Path("data/processed/day3_aoi_districts.geojson")

RAIN_DIR = Path("data/raw/rainfall")
LULC_DIR = Path("data/raw/lulc")
OSM_GPKG = Path("data/raw/osm/sri-lanka.gpkg")

# Output paths
OUT_FEATURES_CSV = Path("data/processed/day10_full_features.csv")
OUT_FULL_MODEL = Path("models/day10_best_full_model.joblib")
OUT_STATIC_MODEL = Path("models/day10_best_static_model.joblib")
DOC_DIR = Path("doc")

# Verified layer names inside data/raw/osm/sri-lanka.gpkg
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

# Cyclone Ditwah windows
ANTE_START = "2025-11-12"
ANTE_END = "2025-11-25"
STORM_START = "2025-11-26"
STORM_END = "2025-11-30"

BASE_FEATURES_FALLBACK = [
    "elevation_m",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "curvature",
    "local_relief_m",
]
MULTISCALE_FEATURES_FALLBACK = [
    "tri_90m",
    "prof_curv",
    "plan_curv",
    "tpi_150m",
    "tpi_330m",
    "tpi_450m",
    "relief_150m",
    "relief_330m",
    "relief_450m",
    "elev_std_330m",
    "elev_pct_rank_450m",
    "slope_mean_150m",
    "slope_std_150m",
    "slope_max_150m",
    "slope_mean_330m",
    "slope_std_330m",
    "slope_diff_30_330",
]

OSM_FEATURES = ["dist_road_m", "dist_major_road_m", "dist_water_m"]
LULC_FEATURES = [
    "lulc_tree",
    "lulc_grass_shrub",
    "lulc_cropland",
    "lulc_builtup",
    "lulc_bare",
    "lulc_water_wet",
]
RAIN_FEATURES = ["rain_ante_14d_mm", "rain_storm_5d_mm", "rain_peak_1d_mm"]

LULC_NAMES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare/sparse",
    70: "Snow/ice",
    80: "Permanent water",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss/lichen",
}

LON_CANDIDATES = ("lon", "longitude", "x", "lng")
LAT_CANDIDATES = ("lat", "latitude", "y")
LABEL_CANDIDATES = ("label", "target", "y", "landslide", "is_landslide", "class")
DISTRICT_CANDIDATES = (
    "district",
    "shapename",
    "adm2_en",
    "adm2",
    "district_name",
    "name",
    "region",
)


def find_col(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def get_day8_features(df_cols):
    if MODEL_DAY8_PATH.exists():
        bundle = joblib.load(MODEL_DAY8_PATH)
        if isinstance(bundle, dict) and "features" in bundle:
            feats = list(bundle["features"])
            missing = [c for c in feats if c not in df_cols]
            if not missing:
                return feats
            print(f"WARNING: Missing Day 8 bundle features {missing}; using fallback.")
    fallback = BASE_FEATURES_FALLBACK + MULTISCALE_FEATURES_FALLBACK
    missing = [c for c in fallback if c not in df_cols]
    if missing:
        sys.exit(f"ERROR: Missing expected terrain features in {FEATURES_DAY8_CSV}: {missing}")
    return fallback


def extract_chirps_features(lons, lats):
    print("\n[1/3] Extracting CHIRPS v3.0 rainfall features...")
    tifs = sorted(RAIN_DIR.glob("*.tif"))
    if not tifs:
        sys.exit(f"ERROR: No CHIRPS GeoTIFFs found in {RAIN_DIR}")

    date_re = re.compile(r"(\d{4}-\d{2}-\d{2})")
    ante_files, storm_files = [], []
    for p in tifs:
        m = date_re.search(p.name)
        if not m:
            continue
        d_str = m.group(1)
        if ANTE_START <= d_str <= ANTE_END:
            ante_files.append((d_str, p))
        elif STORM_START <= d_str <= STORM_END:
            storm_files.append((d_str, p))

    print(f"  Found {len(ante_files)} antecedent files ({ANTE_START} to {ANTE_END})")
    print(f"  Found {len(storm_files)} storm files ({STORM_START} to {STORM_END})")
    if not ante_files or not storm_files:
        sys.exit("ERROR: Missing antecedent or storm CHIRPS files.")

    coords = list(zip(lons, lats))

    def sample_stack(file_list):
        stack = np.full((len(file_list), len(lons)), np.nan, dtype=np.float64)
        for i, (_, p) in enumerate(file_list):
            with rasterio.open(p) as src:
                nodata = src.nodata
                vals = np.array([v[0] for v in src.sample(coords)], dtype=np.float64)
                if nodata is not None:
                    vals[vals == nodata] = np.nan
                vals[~np.isfinite(vals)] = np.nan
                vals[vals < 0.0] = np.nan
                stack[i] = vals
        return stack

    ante_stack = sample_stack(ante_files)
    storm_stack = sample_stack(storm_files)

    ante_cnt = np.isfinite(ante_stack).sum(axis=0)
    storm_cnt = np.isfinite(storm_stack).sum(axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rain_ante = np.where(ante_cnt > 0, np.nansum(ante_stack, axis=0), np.nan)
        rain_storm = np.where(storm_cnt > 0, np.nansum(storm_stack, axis=0), np.nan)
        rain_peak = np.where(storm_cnt > 0, np.nanmax(storm_stack, axis=0), np.nan)

    print(
        f"  Valid rainfall coverage: ante={int(np.isfinite(rain_ante).sum())}/{len(lons)}, "
        f"storm={int(np.isfinite(rain_storm).sum())}/{len(lons)}"
    )
    print(
        f"  Storm 5d range: {np.nanmin(rain_storm):.1f} - {np.nanmax(rain_storm):.1f} mm | "
        f"Peak 1d range: {np.nanmin(rain_peak):.1f} - {np.nanmax(rain_peak):.1f} mm"
    )
    return {
        "rain_ante_14d_mm": rain_ante,
        "rain_storm_5d_mm": rain_storm,
        "rain_peak_1d_mm": rain_peak,
    }


def extract_lulc_features(lons, lats):
    print("\n[2/3] Extracting ESA WorldCover 10 m LULC features...")
    tiles = sorted(LULC_DIR.glob("*.tif"))
    if not tiles:
        sys.exit(f"ERROR: No WorldCover GeoTIFFs found in {LULC_DIR}")

    lulc_code = np.full(len(lons), 0, dtype=np.int32)
    for tile in tiles:
        with rasterio.open(tile) as src:
            b = src.bounds
            mask = (
                (lons >= b.left)
                & (lons <= b.right)
                & (lats >= b.bottom)
                & (lats <= b.top)
                & (lulc_code <= 0)
            )
            idxs = np.where(mask)[0]
            if len(idxs) == 0:
                continue
            coords = list(zip(lons[idxs], lats[idxs]))
            vals = np.array([int(v[0]) for v in src.sample(coords)], dtype=np.int32)
            valid = vals > 0
            lulc_code[idxs[valid]] = vals[valid]
            print(f"  {tile.name}: filled {int(valid.sum())} points")

    covered = int((lulc_code > 0).sum())
    print(f"  Total LULC coverage: {covered}/{len(lons)}")
    if covered == 0:
        sys.exit("ERROR: No sample points overlapped any WorldCover tile.")

    valid_mask = lulc_code > 0
    names = [LULC_NAMES.get(int(c), "Unknown") if c > 0 else "Missing" for c in lulc_code]

    out = {
        "lulc_code": np.where(valid_mask, lulc_code.astype(float), np.nan),
        "lulc_name": names,
        "lulc_tree": np.where(valid_mask, (lulc_code == 10).astype(float), np.nan),
        "lulc_grass_shrub": np.where(
            valid_mask, np.isin(lulc_code, [20, 30]).astype(float), np.nan
        ),
        "lulc_cropland": np.where(valid_mask, (lulc_code == 40).astype(float), np.nan),
        "lulc_builtup": np.where(valid_mask, (lulc_code == 50).astype(float), np.nan),
        "lulc_bare": np.where(valid_mask, (lulc_code == 60).astype(float), np.nan),
        "lulc_water_wet": np.where(
            valid_mask, np.isin(lulc_code, [80, 90, 95]).astype(float), np.nan
        ),
    }

    vc = pd.Series(names).value_counts()
    print("  Top LULC classes:")
    for k, v in vc.head(8).items():
        print(f"    {k:22s}: {v}")
    return out


def nearest_distance_m(pts_utm, target_utm, n_points):
    if target_utm is None or len(target_utm) == 0:
        return np.full(n_points, np.nan, dtype=np.float64)
    tgt = target_utm[["geometry"]].reset_index(drop=True)
    joined = gpd.sjoin_nearest(pts_utm, tgt, how="left", distance_col="dist_m")
    # Deduplicate equidistant matches to preserve 1-to-1 sample alignment.
    dists = joined.groupby(level=0)["dist_m"].min().reindex(range(n_points))
    return dists.to_numpy(dtype=np.float64)


def read_osm_layer_utm(layer_name, bbox_4326):
    gdf = gpd.read_file(OSM_GPKG, layer=layer_name, bbox=bbox_4326)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    gdf = gdf[gdf.geometry.notnull() & (~gdf.geometry.is_empty)].copy()
    if len(gdf) == 0:
        return gdf.to_crs(epsg=32644)
    return gdf.to_crs(epsg=32644)


def extract_osm_features(lons, lats):
    print(f"\n[3/3] Extracting OSM distance features from {OSM_GPKG}...")
    if not OSM_GPKG.exists():
        sys.exit(f"ERROR: OSM GeoPackage not found: {OSM_GPKG}")

    pad = 0.15
    if AOI_PATH.exists():
        aoi = gpd.read_file(AOI_PATH)
        if aoi.crs is None:
            aoi = aoi.set_crs(epsg=4326)
        elif aoi.crs.to_epsg() != 4326:
            aoi = aoi.to_crs(epsg=4326)
        b = aoi.total_bounds
    else:
        b = (lons.min(), lats.min(), lons.max(), lats.max())

    bbox = (float(b[0] - pad), float(b[1] - pad), float(b[2] + pad), float(b[3] + pad))
    n = len(lons)
    pts_utm = gpd.GeoDataFrame(
        index=range(n),
        geometry=gpd.points_from_xy(lons, lats),
        crs="EPSG:4326",
    ).to_crs(epsg=32644)

    print(f"  Reading {OSM_ROADS_LAYER} within AOI bbox...")
    roads = read_osm_layer_utm(OSM_ROADS_LAYER, bbox)
    print(f"    Loaded {len(roads):,} road features")
    if "fclass" in roads.columns:
        veh_roads = roads[~roads["fclass"].isin(NON_ROAD_FCLASSES)]
        maj_roads = roads[roads["fclass"].isin(MAJOR_ROAD_FCLASSES)]
        if len(veh_roads) == 0:
            veh_roads = roads
        if len(maj_roads) == 0:
            maj_roads = veh_roads
    else:
        veh_roads = roads
        maj_roads = roads
    print(f"    Vehicular/cut roads: {len(veh_roads):,} | Major roads: {len(maj_roads):,}")

    dist_road = nearest_distance_m(pts_utm, veh_roads, n)
    dist_major = nearest_distance_m(pts_utm, maj_roads, n)

    print(f"  Reading {OSM_WATERWAYS_LAYER} within AOI bbox...")
    waterways = read_osm_layer_utm(OSM_WATERWAYS_LAYER, bbox)
    print(f"    Loaded {len(waterways):,} waterway features")
    dist_stream = nearest_distance_m(pts_utm, waterways, n)

    dist_water_a = np.full(n, np.nan, dtype=np.float64)
    try:
        print(f"  Reading {OSM_WATER_POLY_LAYER} within AOI bbox...")
        water_a = read_osm_layer_utm(OSM_WATER_POLY_LAYER, bbox)
        print(f"    Loaded {len(water_a):,} water polygon features")
        if len(water_a) > 0:
            dist_water_a = nearest_distance_m(pts_utm, water_a, n)
    except Exception as exc:
        print(f"    NOTE: Skipping {OSM_WATER_POLY_LAYER} ({exc})")

    dist_water = np.fmin(dist_stream, dist_water_a)

    print(
        f"  Median distances: road={np.nanmedian(dist_road):.0f} m | "
        f"major_road={np.nanmedian(dist_major):.0f} m | "
        f"water={np.nanmedian(dist_water):.0f} m"
    )
    return {
        "dist_road_m": dist_road,
        "dist_major_road_m": dist_major,
        "dist_water_m": dist_water,
    }


def build_model(kind):
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1,
        )
    if kind == "et":
        return ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=350,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
    if kind == "xgb" and HAS_XGB:
        return XGBClassifier(
            n_estimators=350,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.5,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    if kind == "ensemble":
        ests = [
            ("rf", build_model("rf")),
            ("et", build_model("et")),
            ("hgb", build_model("hgb")),
        ]
        if HAS_XGB:
            ests.append(("xgb", build_model("xgb")))
        return VotingClassifier(estimators=ests, voting="soft", n_jobs=1)
    raise ValueError(f"Unknown model kind: {kind}")


def evaluate_spatial(X_df, y, groups, kind, splits):
    oof = np.zeros(len(y), dtype=np.float64)
    fold_aucs = []
    for tr_idx, va_idx in splits:
        mdl = build_model(kind)
        mdl.fit(X_df.iloc[tr_idx], y[tr_idx])
        p = mdl.predict_proba(X_df.iloc[va_idx])[:, 1]
        oof[va_idx] = p
        if len(np.unique(y[va_idx])) == 2:
            fold_aucs.append(roc_auc_score(y[va_idx], p))

    oof_auc = roc_auc_score(y, oof)
    pr_auc = average_precision_score(y, oof)
    brier = brier_score_loss(y, oof)
    f1_05 = f1_score(y, (oof >= 0.50).astype(int))
    return {
        "oof_prob": oof,
        "oof_roc_auc": oof_auc,
        "mean_fold_auc": float(np.mean(fold_aucs)),
        "std_fold_auc": float(np.std(fold_aucs)),
        "pr_auc": pr_auc,
        "brier": brier,
        "f1_050": f1_05,
    }


def find_best_threshold(y_true, y_prob):
    best_thr, best_f1 = 0.50, -1.0
    for thr in np.linspace(0.25, 0.75, 101):
        sc = f1_score(y_true, (y_prob >= thr).astype(int))
        if sc > best_f1:
            best_f1 = sc
            best_thr = float(thr)
    return best_thr, float(best_f1)


def feature_color(feat_name, base_set):
    if feat_name in RAIN_FEATURES:
        return "#F58518"  # Orange - CHIRPS Rainfall
    if feat_name in OSM_FEATURES:
        return "#E45756"  # Red - OSM Distance
    if feat_name in LULC_FEATURES:
        return "#54A24B"  # Green - WorldCover LULC
    if feat_name in base_set:
        return "#4C78A8"  # Blue - Base Terrain (Day 4)
    return "#72B7B2"  # Teal - Multi-scale Terrain (Day 8)


def main():
    if not FEATURES_DAY8_CSV.exists():
        sys.exit(f"ERROR: Day 8 features file not found: {FEATURES_DAY8_CSV}")

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FULL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUT_FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_DAY8_CSV)
    lon_col = find_col(df.columns, LON_CANDIDATES)
    lat_col = find_col(df.columns, LAT_CANDIDATES)
    label_col = find_col(df.columns, LABEL_CANDIDATES)
    dist_col = find_col(df.columns, DISTRICT_CANDIDATES)

    for cname, found in [
        ("longitude", lon_col),
        ("latitude", lat_col),
        ("label", label_col),
        ("district", dist_col),
    ]:
        if found is None:
            sys.exit(f"ERROR: Could not find {cname} column in {FEATURES_DAY8_CSV}")

    df = df.reset_index(drop=True)
    terrain_feats = get_day8_features(df.columns)
    print(
        f"Loaded {len(df):,} rows from {FEATURES_DAY8_CSV} | "
        f"Terrain features: {len(terrain_feats)} | XGBoost available: {HAS_XGB}"
    )

    lons = df[lon_col].to_numpy(dtype=np.float64)
    lats = df[lat_col].to_numpy(dtype=np.float64)

    # Extract all three trigger layers offline
    rain_dict = extract_chirps_features(lons, lats)
    lulc_dict = extract_lulc_features(lons, lats)
    osm_dict = extract_osm_features(lons, lats)

    for k, v in {**rain_dict, **lulc_dict, **osm_dict}.items():
        df[k] = v

    df.to_csv(OUT_FEATURES_CSV, index=False)
    print(f"\nSaved private extracted dataset -> {OUT_FEATURES_CSV}")

    # Feature sets for clean ablation
    static_feats = terrain_feats + OSM_FEATURES + LULC_FEATURES
    rain_only_feats = terrain_feats + RAIN_FEATURES
    full_feats = terrain_feats + OSM_FEATURES + LULC_FEATURES + RAIN_FEATURES

    # Common complete-case rows so every model is judged on the exact same samples & folds
    req_cols = list(dict.fromkeys(full_feats + [label_col, dist_col]))
    before_n = len(df)
    work = df.dropna(subset=req_cols).reset_index(drop=True)
    dropped = before_n - len(work)
    print(f"Complete rows for fair Spatial CV: {len(work):,} (dropped {dropped} rows with NaN)")

    y = work[label_col].astype(int).to_numpy()
    groups = work[dist_col].astype(str).to_numpy()
    n_dist = len(np.unique(groups))
    if n_dist < 2:
        sys.exit("ERROR: Need at least 2 districts for District GroupKFold.")

    gkf = GroupKFold(n_splits=n_dist)
    splits = list(gkf.split(work, y, groups))
    print(f"Running {n_dist}-fold District GroupKFold across {n_dist} districts...")

    specs = [
        ("Terrain Only (23) - RF", terrain_feats, "rf", "baseline"),
        ("Terrain Only (23) - Ensemble", terrain_feats, "ensemble", "baseline"),
        ("Terrain + Static (32) - Ensemble", static_feats, "ensemble", "static"),
        ("Terrain + Rainfall (26) - Ensemble", rain_only_feats, "ensemble", "ablation"),
        ("Full (35) - RF", full_feats, "rf", "full"),
        ("Full (35) - Extra Trees", full_feats, "et", "full"),
        ("Full (35) - HistGradientBoosting", full_feats, "hgb", "full"),
    ]
    if HAS_XGB:
        specs.append(("Full (35) - XGBoost", full_feats, "xgb", "full"))
    specs.append(("Full (35) - Soft Ensemble", full_feats, "ensemble", "full"))

    results = []
    oof_store = {}
    for name, feats, kind, group_tag in specs:
        res = evaluate_spatial(work[feats], y, groups, kind, splits)
        oof_store[name] = res["oof_prob"]
        thr, f1_opt = find_best_threshold(y, res["oof_prob"])
        row = {
            "model": name,
            "suite": group_tag,
            "n_features": len(feats),
            "oof_roc_auc": round(res["oof_roc_auc"], 4),
            "mean_fold_auc": round(res["mean_fold_auc"], 4),
            "std_fold_auc": round(res["std_fold_auc"], 4),
            "pr_auc": round(res["pr_auc"], 4),
            "brier_score": round(res["brier"], 4),
            "f1_at_050": round(res["f1_050"], 4),
            "best_thr": round(thr, 3),
            "f1_at_best_thr": round(f1_opt, 4),
            "_kind": kind,
            "_feats": feats,
        }
        results.append(row)
        print(
            f"  {name:34s} | AUC={res['oof_roc_auc']:.4f} | "
            f"PR-AUC={res['pr_auc']:.4f} | Brier={res['brier']:.4f} | "
            f"F1@0.50={res['f1_050']:.4f}"
        )

    res_df = pd.DataFrame(results).sort_values("oof_roc_auc", ascending=False).reset_index(drop=True)
    comp_csv = DOC_DIR / "day10_model_comparison.csv"
    save_cols = [c for c in res_df.columns if not c.startswith("_")]
    res_df[save_cols].to_csv(comp_csv, index=False)

    # Identify best Terrain-Only, Static, and Full models
    base_name = "Terrain Only (23) - Ensemble"
    static_name = "Terrain + Static (32) - Ensemble"
    full_best_row = res_df[res_df["suite"] == "full"].iloc[0]
    full_best_name = full_best_row["model"]
    overall_best_row = res_df.iloc[0]

    base_auc = float(res_df.loc[res_df["model"] == base_name, "oof_roc_auc"].iloc[0])
    static_auc = float(res_df.loc[res_df["model"] == static_name, "oof_roc_auc"].iloc[0])
    full_auc = float(full_best_row["oof_roc_auc"])

    print("\n=== Spatial CV Summary (District GroupKFold) ===")
    print(f"  Day 8 Terrain-Only Ensemble : AUC = {base_auc:.4f}")
    print(f"  Day 10 Terrain+Static (32)  : AUC = {static_auc:.4f} ({static_auc - base_auc:+.4f})")
    print(
        f"  Best Full Model             : {full_best_name} | "
        f"AUC = {full_auc:.4f} ({full_auc - base_auc:+.4f})"
    )
    print(f"  Overall Winner              : {overall_best_row['model']} (AUC={overall_best_row['oof_roc_auc']:.4f})")
    if full_auc < static_auc:
        print(
            "  NOTE: Static triggers beat rainfall+static under Spatial CV! "
            "Coarse 5.5 km Ditwah rainfall can vary sharply across districts and "
            "hurt cross-district generalization. Keep BOTH models for thesis analysis."
        )

    # District-level AUC breakdown
    dist_rows = []
    for d in sorted(np.unique(groups)):
        mask = groups == d
        yd = y[mask]
        if len(np.unique(yd)) < 2:
            continue
        auc_base = roc_auc_score(yd, oof_store[base_name][mask])
        auc_stat = roc_auc_score(yd, oof_store[static_name][mask])
        auc_full = roc_auc_score(yd, oof_store[full_best_name][mask])
        dist_rows.append(
            {
                "district": d,
                "n_samples": int(mask.sum()),
                "auc_terrain_only_23": round(auc_base, 4),
                "auc_static_32": round(auc_stat, 4),
                "auc_full_35": round(auc_full, 4),
                "diff_static_vs_t23": round(auc_stat - auc_base, 4),
                "diff_full_vs_t23": round(auc_full - auc_base, 4),
            }
        )
    dist_df = pd.DataFrame(dist_rows).sort_values("auc_full_35", ascending=False)
    dist_csv = DOC_DIR / "day10_district_auc.csv"
    dist_df.to_csv(dist_csv, index=False)
    print("\nDistrict-level Spatial CV AUC:")
    print(dist_df.to_string(index=False))

    # Fit and save final Full and Static models on all complete rows
    print(f"\nFitting final Full model ({full_best_name}) on {len(work):,} rows...")
    best_full_mdl = build_model(full_best_row["_kind"])
    best_full_mdl.fit(work[full_feats], y)
    joblib.dump(
        {
            "model": best_full_mdl,
            "model_name": full_best_name,
            "features": full_feats,
            "spatial_oof_auc": float(full_best_row["oof_roc_auc"]),
            "spatial_oof_brier": float(full_best_row["brier_score"]),
            "best_threshold": float(full_best_row["best_thr"]),
        },
        OUT_FULL_MODEL,
    )
    print(f"Saved private model -> {OUT_FULL_MODEL}")

    static_row = res_df.loc[res_df["model"] == static_name].iloc[0]
    print(f"Fitting final Static model ({static_name}) on {len(work):,} rows...")
    best_static_mdl = build_model(static_row["_kind"])
    best_static_mdl.fit(work[static_feats], y)
    joblib.dump(
        {
            "model": best_static_mdl,
            "model_name": static_name,
            "features": static_feats,
            "spatial_oof_auc": float(static_row["oof_roc_auc"]),
            "spatial_oof_brier": float(static_row["brier_score"]),
            "best_threshold": float(static_row["best_thr"]),
        },
        OUT_STATIC_MODEL,
    )
    print(f"Saved private model -> {OUT_STATIC_MODEL}")

    # ---------- Chart 1: ROC Curve Comparison ----------
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    roc_list = [
        ("Terrain Only (23) - RF", "#888888", ":"),
        (base_name, "#4C78A8", "--"),
        (static_name, "#54A24B", "-"),
        (full_best_name, "#E45756", "-"),
    ]
    if "Full (35) - Soft Ensemble" != full_best_name:
        roc_list.append(("Full (35) - Soft Ensemble", "#F58518", "-."))

    for mname, color, ls in roc_list:
        if mname not in oof_store:
            continue
        fpr, tpr, _ = roc_curve(y, oof_store[mname])
        auc_v = roc_auc_score(y, oof_store[mname])
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.0, label=f"{mname} (AUC = {auc_v:.3f})")

    ax.plot([0, 1], [0, 1], color="#BBBBBB", linestyle="--", linewidth=1.0, label="Random (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        f"Day 10: Terrain vs Static vs Ditwah Trigger Models\n(District GroupKFold, k={n_dist})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    roc_path = DOC_DIR / "day10_roc_comparison.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 2: Top 20 Feature Importance ----------
    print("\nComputing permutation importance (Top 20) on best Full model...")
    perm = permutation_importance(
        best_full_mdl,
        work[full_feats],
        y,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": full_feats,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    top_imp = imp_df.head(20).iloc[::-1].reset_index(drop=True)
    base_set = set(BASE_FEATURES_FALLBACK)
    colors = [feature_color(f, base_set) for f in top_imp["feature"]]

    fig, ax = plt.subplots(figsize=(10.0, 6.8))
    ax.barh(
        np.arange(len(top_imp)),
        top_imp["importance_mean"],
        xerr=top_imp["importance_std"],
        color=colors,
        capsize=2.5,
        edgecolor="#333333",
        linewidth=0.5,
    )
    ax.set_yticks(np.arange(len(top_imp)))
    ax.set_yticklabels(top_imp["feature"], fontsize=9)
    ax.set_xlabel("Mean ROC-AUC Drop When Shuffled (In-Sample Reference)")
    ax.set_title(
        f"Day 10: Top 20 Feature Importances — {full_best_name}",
        fontsize=11.8,
        fontweight="bold",
        pad=10,
    )
    legend_handles = [
        Patch(facecolor="#4C78A8", label="Base Terrain (6)"),
        Patch(facecolor="#72B7B2", label="Multi-scale Terrain (17)"),
        Patch(facecolor="#E45756", label="OSM Distance (3)"),
        Patch(facecolor="#54A24B", label="WorldCover LULC (6)"),
        Patch(facecolor="#F58518", label="CHIRPS Rainfall (3)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(axis="x", alpha=0.28, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    imp_path = DOC_DIR / "day10_feature_importance.png"
    fig.savefig(imp_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 3: Trigger Factor EDA (Landslide vs Non-Landslide) ----------
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    fig.suptitle(
        "Day 10: Trigger Factor Distributions (Landslide vs Non-Landslide)",
        fontsize=13,
        fontweight="bold",
    )
    eda_specs = [
        ("rain_storm_5d_mm", "Storm Rainfall Nov 26-30 (mm)", False),
        ("rain_ante_14d_mm", "Antecedent Rainfall Nov 12-25 (mm)", False),
        ("dist_road_m", "Distance to Nearest Road (m)", True),
        ("dist_water_m", "Distance to Nearest River/Water (m)", True),
    ]
    for ax, (col, title, clip_hi) in zip(axes.ravel(), eda_specs):
        v0 = work.loc[y == 0, col].to_numpy()
        v1 = work.loc[y == 1, col].to_numpy()
        hi = np.percentile(work[col], 98) if clip_hi else np.max(work[col])
        lo = 0.0 if clip_hi else np.min(work[col])
        bins = np.linspace(lo, max(hi, lo + 1.0), 28)
        ax.hist(np.clip(v0, lo, hi), bins=bins, alpha=0.55, density=True, color="#2A9D8F", label="Non-Landslide (0)")
        ax.hist(np.clip(v1, lo, hi), bins=bins, alpha=0.55, density=True, color="#D1495B", label="Landslide (1)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8.2, frameon=True)
        ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    eda_path = DOC_DIR / "day10_trigger_eda.png"
    fig.savefig(eda_path, dpi=150)
    plt.close(fig)

    print("\nSaved public doc outputs:")
    print(f"  - {comp_csv}")
    print(f"  - {dist_csv}")
    print(f"  - {roc_path}")
    print(f"  - {imp_path}")
    print(f"  - {eda_path}")


if __name__ == "__main__":
    main()