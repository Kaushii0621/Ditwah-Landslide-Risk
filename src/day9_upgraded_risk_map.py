from pathlib import Path
import sys
import warnings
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
MODEL_PATH = Path("models/day8_best_upgraded_model.joblib")
DAY7_TIF = Path("data/processed/day7_risk_prob_map.tif")

OUTPUT_TIF = Path("data/processed/day9_upgraded_risk_prob_map.tif")
DOC_DIR = Path("doc")

# Keep STRIDE = 6 (~180 m output grid) to align pixel-for-pixel with Day 7 map.
STRIDE = 6
HALF = 7  # 15 x 15 native 30 m DEM patch (~450 m x 450 m), matching Day 8
CHUNK_OUT_ROWS = 40
BATCH_POINTS = 10000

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
    """WGS84 local arc length (meters per degree) matching Day 4, 7 & 8."""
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


def compute_batch_features(patches, dx, dy):
    """Vectorized 23-feature calculation matching Day 4 (6 base) + Day 8 (17 multi-scale)."""
    p3 = patches[:, HALF - 1 : HALF + 2, HALF - 1 : HALF + 2]
    z1, z2, z3 = p3[:, 0, 0], p3[:, 0, 1], p3[:, 0, 2]
    z4, z5, z6 = p3[:, 1, 0], p3[:, 1, 1], p3[:, 1, 2]
    z7, z8, z9 = p3[:, 2, 0], p3[:, 2, 1], p3[:, 2, 2]

    # --- 6 Base terrain features (Day 4 parity) ---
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

    # --- 3 micro-terrain features (Day 8 parity) ---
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
        np.clip((d2z_dx2 * p * p + 2.0 * s_xy * p * q + d2z_dy2 * q * q) / denom_prof, -0.2, 0.2),
        0.0,
    )
    plan_curv = np.where(
        steep,
        np.clip((d2z_dx2 * q * q - 2.0 * s_xy * p * q + d2z_dy2 * p * p) / denom_plan, -0.2, 0.2),
        0.0,
    )

    # --- Multi-scale elevation windows: 5x5 (~150m), 11x11 (~330m), 15x15 (~450m) ---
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

        # --- Multi-scale Horn slope grid (13x13, centered at [6, 6]) ---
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

    slope_diff_30_330 = slope_deg - s_mean_330

    return {
        "elevation_m": z5,
        "slope_deg": slope_deg,
        "aspect_deg": np.where(flat, -1.0, aspect_deg),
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
        "slope_diff_30_330": slope_diff_30_330,
    }


def add_district_labels(ax, dist_names, gdf):
    for d_name, geom in zip(dist_names, gdf.geometry):
        rp = geom.representative_point()
        ax.text(
            rp.x,
            rp.y,
            d_name,
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="center",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#444444", alpha=0.76),
        )


def main():
    for path in (DEM_PATH, AOI_PATH, MODEL_PATH):
        if not path.exists():
            sys.exit(f"ERROR: Required file not found: {path}")

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_TIF.parent.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        sys.exit(f"ERROR: Unexpected model bundle format in {MODEL_PATH}")

    model = bundle["model"]
    model_name = bundle.get("model_name", "Upgraded Model")
    feat_cols = list(bundle["features"])
    spatial_auc = bundle.get("spatial_oof_auc", np.nan)
    spatial_brier = bundle.get("spatial_oof_brier", np.nan)
    best_thr = bundle.get("best_threshold", 0.50)

    print(
        f"Loaded model: {model_name} | Features: {len(feat_cols)} "
        f"| Spatial CV AUC = {spatial_auc:.4f} | Brier = {spatial_brier:.4f} "
        f"| Best F1 thr = {best_thr:.2f}"
    )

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

    offs = np.arange(-HALF, HALF + 1)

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
            f"~{STRIDE * 30} m spacing, native 30 m 15x15 patches)"
        )

        shapes = [(geom, idx) for idx, geom in enumerate(gdf.geometry, start=1)]
        dist_id_grid = rasterize(
            shapes=shapes,
            out_shape=(out_h, out_w),
            transform=out_transform,
            fill=0,
            dtype=np.uint8,
        )
        print(f"Pixels inside the 7 districts: {int((dist_id_grid > 0).sum()):,}")

        prob_grid = np.full((out_h, out_w), np.nan, dtype=np.float32)
        predicted_total = 0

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
                m_lat, m_lon = meters_per_degree(lat_v)
                dx = res_lon * m_lon
                dy = res_lat * m_lat

                feat_dict = compute_batch_features(patches, dx, dy)
                missing = [c for c in feat_cols if c not in feat_dict]
                if missing:
                    sys.exit(f"ERROR: Model expects unsupported features: {missing}")

                X_mat = np.column_stack([feat_dict[c] for c in feat_cols])
                row_ok = np.all(np.isfinite(X_mat), axis=1)
                if not row_ok.any():
                    continue

                X_df = pd.DataFrame({c: feat_dict[c][row_ok] for c in feat_cols})
                probs = model.predict_proba(X_df)[:, 1].astype(np.float32)

                prob_grid[o_start + b_vr[row_ok], b_vc[row_ok]] = probs
                predicted_total += len(probs)

            print(f"  Predicted rows {o_end}/{out_h} (valid total: {predicted_total:,})")

    # Save private GeoTIFF for Day 11 Dashboard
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
    print(f"\nSaved private GeoTIFF -> {OUTPUT_TIF} ({tif_mb:.2f} MB)")

    # Load Day 7 raster if available and grid-aligned for direct comparison
    day7_grid = None
    if DAY7_TIF.exists():
        with rasterio.open(DAY7_TIF) as d7_src:
            t_match = np.allclose(
                [d7_src.transform.a, d7_src.transform.c, d7_src.transform.e, d7_src.transform.f],
                [out_transform.a, out_transform.c, out_transform.e, out_transform.f],
                atol=1e-6,
            )
            if d7_src.shape == (out_h, out_w) and t_match:
                day7_grid = np.ma.filled(d7_src.read(1, masked=True).astype(np.float32), np.nan)
                both = np.isfinite(prob_grid) & np.isfinite(day7_grid)
                if both.any():
                    diff_v = prob_grid[both] - day7_grid[both]
                    print(
                        f"\nDay 9 vs Day 7 comparison ({int(both.sum()):,} matched cells):\n"
                        f"  Mean prob: Day 7 = {day7_grid[both].mean():.4f} | Day 9 = {prob_grid[both].mean():.4f}\n"
                        f"  Mean diff (Day 9 - Day 7): {diff_v.mean():+.4f} | Mean |diff|: {np.abs(diff_v).mean():.4f}\n"
                        f"  Cells >= +0.10 higher risk: {(diff_v >= 0.10).mean() * 100:.2f}%\n"
                        f"  Cells <= -0.10 lower risk : {(diff_v <= -0.10).mean() * 100:.2f}%"
                    )
            else:
                print(f"NOTE: Skipping pixel comparison ({DAY7_TIF} grid differs from Day 9).")

    # District-level risk breakdown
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
        high_plus_pct = float((high | vhigh).mean() * 100.0)

        row = {
            "district": d_name,
            "valid_cells": int(len(p)),
            "area_sqkm_est": round(tot_area, 1),
            "mean_prob": round(float(p.mean()), 4),
            "p90_prob": round(float(np.percentile(p, 90)), 4),
            "pct_low": round(float(low.mean() * 100.0), 2),
            "pct_moderate": round(float(mod.mean() * 100.0), 2),
            "pct_high": round(float(high.mean() * 100.0), 2),
            "pct_very_high": round(float(vhigh.mean() * 100.0), 2),
            "high_plus_pct": round(high_plus_pct, 2),
            "high_plus_sqkm_est": round(float(areas[high | vhigh].sum()), 1),
        }

        if day7_grid is not None:
            p7 = day7_grid[rr, cc]
            ok7 = np.isfinite(p7)
            if ok7.any():
                d7_mean = float(p7[ok7].mean())
                d7_hp = float((p7[ok7] >= 0.50).mean() * 100.0)
                row["day7_mean_prob"] = round(d7_mean, 4)
                row["day7_high_plus_pct"] = round(d7_hp, 2)
                row["diff_high_plus_pct"] = round(high_plus_pct - d7_hp, 2)

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values("high_plus_pct", ascending=False)
    csv_path = DOC_DIR / "day9_district_risk_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    show_cols = [
        "district",
        "area_sqkm_est",
        "mean_prob",
        "pct_low",
        "pct_moderate",
        "pct_high",
        "pct_very_high",
        "high_plus_pct",
    ]
    if "diff_high_plus_pct" in summary_df.columns:
        show_cols += ["day7_high_plus_pct", "diff_high_plus_pct"]
    print("\nDay 9 District Susceptibility Summary (sorted by High + Very High %):")
    print(summary_df[show_cols].to_string(index=False))

    # Map extent
    left = out_transform.c
    right = out_transform.c + out_w * out_transform.a
    top = out_transform.f
    bottom = out_transform.f + out_h * out_transform.e
    extent = [left, right, bottom, top]

    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_bad(color="#F2F2F2")

    # ---------- Chart 1: Standalone Day 9 Upgraded Susceptibility Map ----------
    fig, ax = plt.subplots(figsize=(9, 8.2))
    im = ax.imshow(prob_grid, extent=extent, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
    gdf.boundary.plot(ax=ax, color="#222222", linewidth=0.9)
    add_district_labels(ax, dist_names, gdf)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.03)
    cbar.set_label("Predicted Landslide Susceptibility (0 = Low, 1 = High)")
    ax.set_title(
        f"Day 9: Upgraded Landslide Susceptibility Map\n"
        f"{model_name} (Spatial CV AUC = {spatial_auc:.3f}) | ~{STRIDE * 30} m grid",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    map_path = DOC_DIR / "day9_upgraded_risk_map.png"
    fig.savefig(map_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 2: Day 7 vs Day 9 Side-by-Side Comparison ----------
    comp_path = DOC_DIR / "day9_day7_vs_day9_comparison.png"
    if day7_grid is not None:
        diff_grid = prob_grid - day7_grid
        diff_cmap = plt.get_cmap("RdBu_r").copy()
        diff_cmap.set_bad(color="#F2F2F2")

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2))
        fig.suptitle(
            "Day 7 (6 Base Features) vs Day 9 (23 Multi-Scale Features + Upgraded Model)",
            fontsize=13.5,
            fontweight="bold",
        )

        panels = [
            (axes[0], day7_grid, cmap, 0.0, 1.0, "Day 7 Baseline RF (6 feats)", "Susceptibility (0–1)"),
            (axes[1], prob_grid, cmap, 0.0, 1.0, f"Day 9 {model_name}", "Susceptibility (0–1)"),
            (
                axes[2],
                diff_grid,
                diff_cmap,
                -0.35,
                0.35,
                "Difference (Day 9 − Day 7)",
                "Red = Higher | Blue = Lower",
            ),
        ]
        for ax, data, cm, vmin, vmax, title, clbl in panels:
            im_p = ax.imshow(data, extent=extent, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
            gdf.boundary.plot(ax=ax, color="#222222", linewidth=0.7)
            add_district_labels(ax, dist_names, gdf)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Longitude (°E)")
            if ax is axes[0]:
                ax.set_ylabel("Latitude (°N)")
            ax.grid(alpha=0.22, linestyle="--")
            cb = fig.colorbar(im_p, ax=ax, fraction=0.042, pad=0.025)
            cb.set_label(clbl, fontsize=8.5)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(comp_path, dpi=150)
        plt.close(fig)

    # ---------- Chart 3: District Stacked Risk Breakdown ----------
    plot_df = summary_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    p_low = plot_df["pct_low"].to_numpy()
    p_mod = plot_df["pct_moderate"].to_numpy()
    p_high = plot_df["pct_high"].to_numpy()
    p_vhigh = plot_df["pct_very_high"].to_numpy()

    ax.barh(y_pos, p_low, color="#2A9D8F", label="Low (< 0.25)")
    ax.barh(y_pos, p_mod, left=p_low, color="#E9C46A", label="Moderate (0.25–0.50)")
    ax.barh(y_pos, p_high, left=p_low + p_mod, color="#F4A261", label="High (0.50–0.75)")
    ax.barh(y_pos, p_vhigh, left=p_low + p_mod + p_high, color="#D1495B", label="Very High (≥ 0.75)")

    for i, r in plot_df.iterrows():
        hp = r["high_plus_pct"]
        if "diff_high_plus_pct" in plot_df.columns and pd.notna(r["diff_high_plus_pct"]):
            lbl = f"{hp:.1f}% ({r['diff_high_plus_pct']:+.1f} pp)"
        else:
            lbl = f"{hp:.1f}%"
        ax.text(101.2, i, lbl, va="center", ha="left", fontsize=8.5, fontweight="bold", color="#222222")

    ax.axvline(100, color="#666666", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["district"])
    ax.set_xlim(0, 122)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of district terrain (%)  |  Labels show High+Very High (and change vs Day 7)")
    ax.set_title(
        f"Day 9: Upgraded Susceptibility Breakdown by District ({model_name})",
        fontsize=11.8,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=4, fontsize=9, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    chart_path = DOC_DIR / "day9_district_risk_chart.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved public doc outputs:")
    print(f"  - {csv_path}")
    print(f"  - {map_path}")
    if day7_grid is not None:
        print(f"  - {comp_path}")
    print(f"  - {chart_path}")


if __name__ == "__main__":
    main()