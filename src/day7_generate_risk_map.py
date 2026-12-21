from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEM_PATH = Path("data/raw/dem/srtm_gl1_ditwah_30m.tif")
AOI_PATH = Path("data/processed/day3_aoi_districts.geojson")
MODEL_PATH = Path("models/day6_best_terrain_model.joblib")

OUTPUT_TIF = Path("data/processed/day7_risk_prob_map.tif")
DOC_DIR = Path("doc")

# 6 => ~180 m output grid while computing 3x3 features at native 30 m DEM spacing.
STRIDE = 6
CHUNK_OUT_ROWS = 100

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


def meters_per_degree(lat_deg):
    """WGS84 local arc length (meters per degree) matching Day 4 extraction."""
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


def main():
    for path in (DEM_PATH, AOI_PATH, MODEL_PATH):
        if not path.exists():
            sys.exit(f"ERROR: Required file not found: {path}")

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_TIF.parent.mkdir(parents=True, exist_ok=True)

    # Load saved Day 6 model bundle
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        sys.exit(f"ERROR: Unexpected model format in {MODEL_PATH}")

    model = bundle["model"]
    model_name = bundle.get("model_name", "Baseline Model")
    feat_cols = list(bundle["features"])
    spatial_auc = bundle.get("spatial_oof_auc", np.nan)
    print(f"Loaded model: {model_name} (Spatial CV AUC = {spatial_auc:.4f})")
    print(f"Model features: {feat_cols}")

    # Load 7-district AOI polygons
    gdf = gpd.read_file(AOI_PATH)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    gdf = gdf[gdf.geometry.notnull() & (~gdf.geometry.is_empty)].reset_index(drop=True)

    dist_col = find_col(gdf.columns, DISTRICT_CANDIDATES)
    if dist_col is not None:
        dist_names = [str(x).strip() for x in gdf[dist_col]]
    else:
        dist_names = [f"District_{i}" for i in range(1, len(gdf) + 1)]
    print(f"Loaded {len(gdf)} districts: {', '.join(dist_names)}")

    with rasterio.open(DEM_PATH) as src:
        if src.crs is None or src.crs.to_epsg() != 4326:
            sys.exit(f"ERROR: Expected DEM in EPSG:4326, got {src.crs}")
        if src.transform.b != 0 or src.transform.d != 0:
            sys.exit("ERROR: Rotated DEM transform is not supported.")

        src_crs = src.crs
        res_lon = abs(src.transform.a)
        res_lat = abs(src.transform.e)

        src_rows = np.arange(1, src.height - 1, STRIDE)
        src_cols = np.arange(1, src.width - 1, STRIDE)
        out_h = len(src_rows)
        out_w = len(src_cols)

        cx0, cy0 = src.xy(int(src_rows[0]), int(src_cols[0]))
        out_res_x = src.transform.a * STRIDE
        out_res_y = src.transform.e * STRIDE
        out_transform = Affine(
            out_res_x,
            0.0,
            cx0 - out_res_x / 2.0,
            0.0,
            out_res_y,
            cy0 - out_res_y / 2.0,
        )
        row_lats = cy0 + np.arange(out_h, dtype=np.float64) * out_res_y
        print(
            f"Output grid: {out_w} x {out_h} (STRIDE={STRIDE}, "
            f"~{STRIDE * 30} m spacing, native 30 m terrain window)"
        )

        # Rasterize 1..N district IDs onto the output grid
        shapes = [(geom, idx) for idx, geom in enumerate(gdf.geometry, start=1)]
        dist_id_grid = rasterize(
            shapes=shapes,
            out_shape=(out_h, out_w),
            transform=out_transform,
            fill=0,
            dtype=np.uint8,
        )
        aoi_pixels = int((dist_id_grid > 0).sum())
        print(f"Pixels inside the 7 districts: {aoi_pixels:,}")

        prob_grid = np.full((out_h, out_w), np.nan, dtype=np.float32)
        predicted_count = 0

        for o_start in range(0, out_h, CHUNK_OUT_ROWS):
            o_end = min(o_start + CHUNK_OUT_ROWS, out_h)
            chunk_mask = dist_id_grid[o_start:o_end, :] > 0
            if not chunk_mask.any():
                continue

            r_first = int(src_rows[o_start])
            r_last = int(src_rows[o_end - 1])
            win_top = r_first - 1
            win_h = r_last - r_first + 3

            arr = src.read(1, window=Window(0, win_top, src.width, win_h), masked=True)
            z_all = np.ma.filled(arr.astype(np.float64), np.nan)

            loc_r = (src_rows[o_start:o_end] - win_top)[:, None]
            loc_c = src_cols[None, :]

            z1 = z_all[loc_r - 1, loc_c - 1]
            z2 = z_all[loc_r - 1, loc_c]
            z3 = z_all[loc_r - 1, loc_c + 1]
            z4 = z_all[loc_r, loc_c - 1]
            z5 = z_all[loc_r, loc_c]
            z6 = z_all[loc_r, loc_c + 1]
            z7 = z_all[loc_r + 1, loc_c - 1]
            z8 = z_all[loc_r + 1, loc_c]
            z9 = z_all[loc_r + 1, loc_c + 1]

            valid = (
                chunk_mask
                & np.isfinite(z1)
                & np.isfinite(z2)
                & np.isfinite(z3)
                & np.isfinite(z4)
                & np.isfinite(z5)
                & np.isfinite(z6)
                & np.isfinite(z7)
                & np.isfinite(z8)
                & np.isfinite(z9)
            )
            if not valid.any():
                continue

            vr, vc = np.where(valid)
            z1_v, z2_v, z3_v = z1[vr, vc], z2[vr, vc], z3[vr, vc]
            z4_v, z5_v, z6_v = z4[vr, vc], z5[vr, vc], z6[vr, vc]
            z7_v, z8_v, z9_v = z7[vr, vc], z8[vr, vc], z9[vr, vc]

            lat_v = row_lats[o_start + vr]
            m_lat, m_lon = meters_per_degree(lat_v)
            dx = res_lon * m_lon
            dy = res_lat * m_lat

            dz_dx = ((z3_v + 2.0 * z6_v + z9_v) - (z1_v + 2.0 * z4_v + z7_v)) / (8.0 * dx)
            dz_dy = ((z1_v + 2.0 * z2_v + z3_v) - (z7_v + 2.0 * z8_v + z9_v)) / (8.0 * dy)
            slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

            flat = slope_deg < 0.01
            aspect_deg = (np.degrees(np.arctan2(-dz_dx, -dz_dy)) + 360.0) % 360.0
            aspect_rad = np.radians(aspect_deg)
            aspect_sin = np.where(flat, 0.0, np.sin(aspect_rad))
            aspect_cos = np.where(flat, 0.0, np.cos(aspect_rad))

            d2z_dx2 = (z4_v - 2.0 * z5_v + z6_v) / (dx * dx)
            d2z_dy2 = (z2_v - 2.0 * z5_v + z8_v) / (dy * dy)
            curvature = d2z_dx2 + d2z_dy2

            local_relief_m = (
                np.maximum.reduce([z1_v, z2_v, z3_v, z4_v, z5_v, z6_v, z7_v, z8_v, z9_v])
                - np.minimum.reduce([z1_v, z2_v, z3_v, z4_v, z5_v, z6_v, z7_v, z8_v, z9_v])
            )

            feat_dict = {
                "elevation_m": z5_v,
                "slope_deg": slope_deg,
                "aspect_deg": np.where(flat, -1.0, aspect_deg),
                "aspect_sin": aspect_sin,
                "aspect_cos": aspect_cos,
                "curvature": curvature,
                "local_relief_m": local_relief_m,
            }
            missing = [c for c in feat_cols if c not in feat_dict]
            if missing:
                sys.exit(f"ERROR: Model expects unsupported features: {missing}")

            X_chunk = pd.DataFrame({c: feat_dict[c] for c in feat_cols})
            probs = model.predict_proba(X_chunk)[:, 1].astype(np.float32)

            chunk_out = prob_grid[o_start:o_end, :]
            chunk_out[vr, vc] = probs
            predicted_count += len(probs)
            print(f"  Predicted rows {o_end}/{out_h} (valid total: {predicted_count:,})")

    # Save private GeoTIFF risk raster
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": -9999.0,
        "width": out_w,
        "height": out_h,
        "count": 1,
        "crs": src_crs,
        "transform": out_transform,
        "compress": "deflate",
    }
    tif_data = np.where(np.isfinite(prob_grid), prob_grid, -9999.0).astype(np.float32)
    with rasterio.open(OUTPUT_TIF, "w", **profile) as dst:
        dst.write(tif_data, 1)

    tif_mb = OUTPUT_TIF.stat().st_size / (1024.0 * 1024.0)
    print(f"\nSaved GeoTIFF -> {OUTPUT_TIF} ({tif_mb:.2f} MB)")

    # Compute district-level summary statistics (4 risk tiers aligned with 0.50 threshold)
    m_lat_rows, m_lon_rows = meters_per_degree(row_lats)
    px_area_km2_rows = (abs(out_res_x) * m_lon_rows * abs(out_res_y) * m_lat_rows) / 1e6

    summary_rows = []
    for d_id, d_name in enumerate(dist_names, start=1):
        rr, cc = np.where((dist_id_grid == d_id) & np.isfinite(prob_grid))
        if len(rr) == 0:
            continue
        p = prob_grid[rr, cc]
        areas = px_area_km2_rows[rr]
        tot_area = float(areas.sum())

        low = p < 0.25
        mod = (p >= 0.25) & (p < 0.50)
        high = (p >= 0.50) & (p < 0.75)
        vhigh = p >= 0.75

        summary_rows.append(
            {
                "district": d_name,
                "valid_cells": int(len(p)),
                "area_sqkm_est": round(tot_area, 1),
                "mean_prob": round(float(p.mean()), 4),
                "p90_prob": round(float(np.percentile(p, 90)), 4),
                "pct_low": round(float(low.mean() * 100.0), 2),
                "pct_moderate": round(float(mod.mean() * 100.0), 2),
                "pct_high": round(float(high.mean() * 100.0), 2),
                "pct_very_high": round(float(vhigh.mean() * 100.0), 2),
                "high_plus_sqkm_est": round(float(areas[high | vhigh].sum()), 1),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df["high_plus_pct"] = summary_df["pct_high"] + summary_df["pct_very_high"]
    summary_df = summary_df.sort_values("high_plus_pct", ascending=False).drop(
        columns="high_plus_pct"
    )
    csv_path = DOC_DIR / "day7_district_risk_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    print("\nDistrict Susceptibility Summary (sorted by High + Very High %):")
    print(
        summary_df[
            ["district", "area_sqkm_est", "mean_prob", "pct_low", "pct_moderate", "pct_high", "pct_very_high"]
        ].to_string(index=False)
    )

    # ---------- Chart 1: Susceptibility Risk Map ----------
    left = out_transform.c
    right = out_transform.c + out_w * out_transform.a
    top = out_transform.f
    bottom = out_transform.f + out_h * out_transform.e
    extent = [left, right, bottom, top]

    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_bad(color="#F2F2F2")

    fig, ax = plt.subplots(figsize=(9, 8.2))
    im = ax.imshow(
        prob_grid,
        extent=extent,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    gdf.boundary.plot(ax=ax, color="#222222", linewidth=0.9)

    for d_name, geom in zip(dist_names, gdf.geometry):
        rp = geom.representative_point()
        ax.text(
            rp.x,
            rp.y,
            d_name,
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#444444", alpha=0.78),
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.03)
    cbar.set_label("Predicted Landslide Susceptibility (0 = Low, 1 = High)")
    ax.set_title(
        f"Day 7: Terrain-Based Landslide Susceptibility Map\n"
        f"{model_name} (Spatial CV AUC = {spatial_auc:.3f}) | ~{STRIDE * 30} m grid",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    map_path = DOC_DIR / "day7_risk_map.png"
    fig.savefig(map_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 2: District Stacked Risk Breakdown ----------
    plot_df = summary_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    p_low = plot_df["pct_low"].to_numpy()
    p_mod = plot_df["pct_moderate"].to_numpy()
    p_high = plot_df["pct_high"].to_numpy()
    p_vhigh = plot_df["pct_very_high"].to_numpy()

    ax.barh(y_pos, p_low, color="#2A9D8F", label="Low (< 0.25)")
    ax.barh(y_pos, p_mod, left=p_low, color="#E9C46A", label="Moderate (0.25–0.50)")
    ax.barh(y_pos, p_high, left=p_low + p_mod, color="#F4A261", label="High (0.50–0.75)")
    ax.barh(
        y_pos,
        p_vhigh,
        left=p_low + p_mod + p_high,
        color="#D1495B",
        label="Very High (≥ 0.75)",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["district"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of district terrain (%)")
    ax.set_title(
        "Day 7: Terrain Susceptibility Class Breakdown by District",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=9, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    fig.tight_layout()
    chart_path = DOC_DIR / "day7_district_risk_chart.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved public doc outputs:")
    print(f"  - {csv_path}")
    print(f"  - {map_path}")
    print(f"  - {chart_path}")


if __name__ == "__main__":
    main()