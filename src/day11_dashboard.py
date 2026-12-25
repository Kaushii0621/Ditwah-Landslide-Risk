import base64
import copy
import io
import json
from pathlib import Path

import folium
from folium.features import GeoJsonTooltip
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import Point, shape
import streamlit as st
from streamlit_folium import st_folium

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 1. Project File Paths ----------
BASE_DIR = Path(".")
PROC_DIR = BASE_DIR / "data" / "processed"
DOC_DIR = BASE_DIR / "doc"
AOI_PATH = PROC_DIR / "day3_aoi_districts.geojson"

DAY12_FULL_TIF = PROC_DIR / "day12_full_risk_prob_map.tif"
DAY12_STATIC_TIF = PROC_DIR / "day12_static_risk_prob_map.tif"
DAY9_TIF = PROC_DIR / "day9_upgraded_risk_prob_map.tif"
DAY7_TIF = PROC_DIR / "day7_risk_prob_map.tif"

DISTRICT_CANDIDATES = (
    "district",
    "shapename",
    "adm2_en",
    "adm2",
    "district_name",
    "name",
    "region",
)

st.set_page_config(
    page_title="Cyclone Ditwah Landslide Risk Dashboard",
    page_icon="⛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------- 2. Helper Functions ----------
def find_col(columns, candidates):
    """Find the first matching column name regardless of upper/lower case."""
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def meters_per_degree(lat_deg):
    """Convert latitude/longitude degrees into real meters (matching Days 4–12)."""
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


def classify_risk(prob):
    """Map a 0–1 susceptibility probability to a standard risk class."""
    if prob is None or not np.isfinite(prob):
        return "No Data"
    if prob < 0.25:
        return "Low"
    if prob < 0.50:
        return "Moderate"
    if prob < 0.75:
        return "High"
    return "Very High"


def risk_color(risk_label):
    return {
        "Low": "#1a9850",
        "Moderate": "#d9a404",
        "High": "#e86f2c",
        "Very High": "#d73027",
    }.get(risk_label, "#475569")


@st.cache_data(show_spinner=False)
def load_aoi_data(aoi_path_str, aoi_mtime):
    """Load the 7 district boundaries as clean GeoJSON dict (cache-safe)."""
    gdf = gpd.read_file(aoi_path_str)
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

    clean_gdf = gpd.GeoDataFrame(
        {"district": dist_names},
        geometry=gdf.geometry,
        crs="EPSG:4326",
    )
    geojson_fc = json.loads(clean_gdf.to_json())

    bounds_per_district = {}
    for name, geom in zip(dist_names, clean_gdf.geometry):
        minx, miny, maxx, maxy = geom.bounds
        bounds_per_district[name] = [[float(miny), float(minx)], [float(maxy), float(maxx)]]

    rp = clean_gdf.geometry.iloc[0].representative_point()
    default_point = (float(rp.y), float(rp.x))
    return geojson_fc, dist_names, bounds_per_district, default_point


@st.cache_data(show_spinner=False)
def load_raster_only(tif_path_str, tif_mtime):
    """Fast cached read of a GeoTIFF probability grid for point sampling."""
    with rasterio.open(tif_path_str) as src:
        arr = np.ma.filled(src.read(1, masked=True).astype(np.float32), np.nan)
        arr[arr < -100.0] = np.nan
        t = src.transform
        transform_tuple = (t.a, t.b, t.c, t.d, t.e, t.f)
        b = src.bounds
        bounds_tuple = (float(b.left), float(b.bottom), float(b.right), float(b.top))
    return arr, transform_tuple, bounds_tuple


@st.cache_data(show_spinner=False)
def load_raster_and_mask(tif_path_str, tif_mtime, aoi_path_str, aoi_mtime):
    """Read a GeoTIFF probability map and match each pixel to its district ID."""
    arr, transform_tuple, bounds_tuple = load_raster_only(tif_path_str, tif_mtime)

    gdf = gpd.read_file(aoi_path_str)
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

    shapes = [(geom, idx) for idx, geom in enumerate(gdf.geometry, start=1)]
    dist_id_grid = rasterize(
        shapes=shapes,
        out_shape=arr.shape,
        transform=Affine(*transform_tuple),
        fill=0,
        dtype=np.uint8,
    )
    return arr, transform_tuple, bounds_tuple, dist_names, dist_id_grid


def sample_point_prob(arr, transform_tuple, lon, lat):
    """Read the pixel value at an exact (lon, lat) coordinate directly from RAM."""
    a, _, c, _, e, f = transform_tuple
    col = int(np.floor((lon - c) / a))
    row = int(np.floor((lat - f) / e))
    if 0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]:
        val = float(arr[row, col])
        return val if np.isfinite(val) else None
    return None


def find_district_for_point(geojson_fc, lon, lat):
    """Check offline which of the 7 districts contains the given GPS coordinate."""
    pt = Point(lon, lat)
    for feat in geojson_fc["features"]:
        if shape(feat["geometry"]).covers(pt):
            return feat["properties"]["district"]
    return None


def compute_pixel_areas(shape_hw, transform_tuple):
    """Compute real pixel area (sq km) for every raster row."""
    a, _, _, _, e, f = transform_tuple
    row_lats = f + (np.arange(shape_hw[0], dtype=np.float64) + 0.5) * e
    m_lat, m_lon = meters_per_degree(row_lats)
    return (abs(a) * m_lon * abs(e) * m_lat) / 1e6


def compute_live_stats(arr, transform_tuple, dist_id_grid, dist_names, threshold):
    """Calculate district-level landslide risk table live for the chosen threshold."""
    px_area_rows = compute_pixel_areas(arr.shape, transform_tuple)
    rows = []
    for d_id, d_name in enumerate(dist_names, start=1):
        rr, cc = np.where((dist_id_grid == d_id) & np.isfinite(arr))
        if len(rr) == 0:
            continue
        p = arr[rr, cc]
        areas = px_area_rows[rr]
        high_mask = p >= threshold

        rows.append(
            {
                "district": d_name,
                "valid_cells": int(len(p)),
                "area_sqkm": round(float(areas.sum()), 1),
                "mean_prob": round(float(p.mean()), 4),
                "p90_prob": round(float(np.percentile(p, 90)), 4),
                "pct_low": round(float((p < 0.25).mean() * 100.0), 2),
                "pct_moderate": round(
                    float(((p >= 0.25) & (p < 0.50)).mean() * 100.0), 2
                ),
                "pct_high": round(
                    float(((p >= 0.50) & (p < 0.75)).mean() * 100.0), 2
                ),
                "pct_very_high": round(float((p >= 0.75).mean() * 100.0), 2),
                "above_thr_pct": round(float(high_mask.mean() * 100.0), 2),
                "above_thr_sqkm": round(float(areas[high_mask].sum()), 1),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("above_thr_pct", ascending=False).reset_index(drop=True)


def compute_diff_stats(diff_arr, transform_tuple, dist_id_grid, dist_names):
    """Calculate district-level comparison stats for (Map A - Map B)."""
    px_area_rows = compute_pixel_areas(diff_arr.shape, transform_tuple)
    rows = []
    for d_id, d_name in enumerate(dist_names, start=1):
        rr, cc = np.where((dist_id_grid == d_id) & np.isfinite(diff_arr))
        if len(rr) == 0:
            continue
        d = diff_arr[rr, cc]
        areas = px_area_rows[rr]
        rows.append(
            {
                "district": d_name,
                "area_sqkm": round(float(areas.sum()), 1),
                "mean_diff": round(float(d.mean()), 4),
                "mean_abs_diff": round(float(np.abs(d).mean()), 4),
                "pct_higher_010": round(float((d >= 0.10).mean() * 100.0), 2),
                "pct_lower_010": round(float((d <= -0.10).mean() * 100.0), 2),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("mean_diff", ascending=False).reset_index(drop=True)


def raster_to_png_data_uri(
    arr,
    is_diff=False,
    hotspot_only=False,
    threshold=0.50,
    mask_keep=None,
):
    """Convert a 2D risk grid into a transparent base64 PNG kept purely in memory."""
    data = arr.copy()
    if mask_keep is not None:
        data[~mask_keep] = np.nan
    if not is_diff and hotspot_only:
        data[data < threshold] = np.nan

    valid = np.isfinite(data)
    if is_diff:
        cmap = plt.get_cmap("RdBu_r")
        norm = np.clip((data + 0.35) / 0.70, 0.0, 1.0)
    else:
        cmap = plt.get_cmap("RdYlGn_r")
        norm = np.clip(data, 0.0, 1.0)

    safe_norm = np.where(valid, norm, 0.0)
    rgba = (cmap(safe_norm) * 255.0).astype(np.uint8)
    rgba[~valid, 3] = 0

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def legend_html(is_diff, name_a="", name_b=""):
    """Floating HTML legend shown inside the bottom-right corner of the map."""
    if is_diff:
        return f"""
        <div style="position: fixed; bottom: 26px; right: 26px; z-index: 9999;
             background: rgba(255,255,255,0.93); padding: 10px 12px; border-radius: 8px;
             border: 1px solid #cbd5e1; font-size: 12px; line-height: 1.5; color: #1e293b;">
          <b>{name_a} − {name_b} Difference</b><br>
          <span style="display:inline-block;width:12px;height:12px;background:#b2182b;margin-right:6px;"></span>Higher in {name_a} (+0.35)<br>
          <span style="display:inline-block;width:12px;height:12px;background:#f7f7f7;border:1px solid #999;margin-right:6px;"></span>No change (0.00)<br>
          <span style="display:inline-block;width:12px;height:12px;background:#2166ac;margin-right:6px;"></span>Lower in {name_a} (−0.35)
        </div>
        """
    return """
    <div style="position: fixed; bottom: 26px; right: 26px; z-index: 9999;
         background: rgba(255,255,255,0.93); padding: 10px 12px; border-radius: 8px;
         border: 1px solid #cbd5e1; font-size: 12px; line-height: 1.5; color: #1e293b;">
      <b>Landslide Susceptibility</b><br>
      <span style="display:inline-block;width:12px;height:12px;background:#1a9850;margin-right:6px;"></span>Low (&lt; 0.25)<br>
      <span style="display:inline-block;width:12px;height:12px;background:#fee08b;margin-right:6px;"></span>Moderate (0.25–0.50)<br>
      <span style="display:inline-block;width:12px;height:12px;background:#fc8d59;margin-right:6px;"></span>High (0.50–0.75)<br>
      <span style="display:inline-block;width:12px;height:12px;background:#d73027;margin-right:6px;"></span>Very High (≥ 0.75)
    </div>
    """


def discover_prob_maps():
    """Return available single-layer probability GeoTIFF maps in newest-first order."""
    items = [
        ("Day 12 Full (+ Ditwah Rainfall, 35 feats)", DAY12_FULL_TIF),
        ("Day 12 Static (Terrain + OSM + LULC, 32 feats)", DAY12_STATIC_TIF),
        ("Day 9 Upgraded (23 Multi-Scale Features)", DAY9_TIF),
        ("Day 7 Baseline (6 Base Features)", DAY7_TIF),
    ]
    return [(label, p) for label, p in items if p.exists()]


def discover_maps():
    """Return probability maps plus live pairwise comparison (diff) layers."""
    found = {}
    for label, p in discover_prob_maps():
        found[label] = ("prob", p, None, label, "")

    comparisons = [
        ("Comparison: Day 12 Full − Day 9 (Trigger Effect)", DAY12_FULL_TIF, DAY9_TIF, "D12 Full", "D9"),
        ("Comparison: Day 12 Static − Day 9 (OSM + LULC)", DAY12_STATIC_TIF, DAY9_TIF, "D12 Static", "D9"),
        ("Comparison: Day 12 Full − Static (Rainfall Effect)", DAY12_FULL_TIF, DAY12_STATIC_TIF, "D12 Full", "D12 Static"),
        ("Comparison: Day 9 − Day 7 (Multi-Scale Effect)", DAY9_TIF, DAY7_TIF, "D9", "D7"),
    ]
    for label, p_a, p_b, name_a, name_b in comparisons:
        if p_a.exists() and p_b.exists():
            found[label] = ("diff", p_a, p_b, name_a, name_b)
    return found


def make_stacked_chart(stats_df, threshold):
    """Draw a clean horizontal stacked bar chart of district risk classes."""
    plot_df = stats_df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(9.5, 4.6))

    p_low = plot_df["pct_low"].to_numpy()
    p_mod = plot_df["pct_moderate"].to_numpy()
    p_high = plot_df["pct_high"].to_numpy()
    p_vhigh = plot_df["pct_very_high"].to_numpy()

    ax.barh(y, p_low, color="#2A9D8F", label="Low (< 0.25)")
    ax.barh(y, p_mod, left=p_low, color="#E9C46A", label="Moderate (0.25–0.50)")
    ax.barh(y, p_high, left=p_low + p_mod, color="#F4A261", label="High (0.50–0.75)")
    ax.barh(y, p_vhigh, left=p_low + p_mod + p_high, color="#D1495B", label="Very High (≥ 0.75)")

    for i, r in plot_df.iterrows():
        ax.text(
            101.0,
            i,
            f"≥{threshold:.2f}: {r['above_thr_pct']:.1f}%",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1e293b",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["district"])
    ax.set_xlim(0, 124)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of District Terrain (%)")
    ax.set_title("Risk Class Distribution by District", fontweight="bold", pad=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.26), ncol=4, fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def show_csv_if_exists(path, title):
    if path.exists():
        st.subheader(title)
        df = pd.read_csv(path)
        st.dataframe(df, hide_index=True)
        return True
    return False


def show_img_if_exists(path, caption):
    if path.exists():
        st.image(str(path), caption=caption)
        return True
    return False


# ---------- 3. Main App Check ----------
st.title("Cyclone Ditwah Landslide Risk Assessment")
st.caption(
    "Offline, privacy-focused spatial decision dashboard for 7 affected Sri Lankan districts "
    "(SRTM GL1 30 m DEM · CHIRPS v3.0 · ESA WorldCover 10 m · OSM GeoPackage)"
)

if not AOI_PATH.exists():
    st.error(f"AOI boundary file missing: `{AOI_PATH}`. Run Day 3 first.")
    st.stop()

available_maps = discover_maps()
prob_maps = discover_prob_maps()
if not available_maps:
    st.error(
        "No risk GeoTIFF maps found inside `data/processed/`. "
        "Run Day 7, Day 9, or Day 12 map generation scripts first."
    )
    st.stop()

geojson_fc, aoi_dist_names, bounds_per_district, default_pt = load_aoi_data(
    str(AOI_PATH), AOI_PATH.stat().st_mtime
)

# ---------- 4. Sidebar Controls ----------
st.sidebar.header("Dashboard Controls")
selected_map_label = st.sidebar.selectbox("Risk Map Layer", list(available_maps.keys()))
map_mode, map_path_a, map_path_b, name_a, name_b = available_maps[selected_map_label]

district_options = ["All 7 Districts"] + sorted(aoi_dist_names)
selected_district = st.sidebar.selectbox("Focus District", district_options)

threshold = st.sidebar.slider(
    "High-Risk Probability Threshold",
    min_value=0.20,
    max_value=0.85,
    value=0.50,
    step=0.05,
    help="Pixels with susceptibility >= this value are counted as High-Risk area.",
)
opacity = st.sidebar.slider("Map Layer Opacity", 0.20, 1.00, 0.85, 0.05)

hotspot_only = False
if map_mode == "prob":
    hotspot_only = st.sidebar.checkbox(
        "Show only High-Risk Hotspots (≥ threshold)",
        value=False,
    )

use_online_tiles = st.sidebar.checkbox(
    "Enable Online OSM Basemap (requires internet)",
    value=False,
    help="Keep OFF for 100% offline privacy mode.",
)

st.sidebar.markdown("---")
if use_online_tiles:
    st.sidebar.warning("Online tiles ON — map background fetches from OpenStreetMap.")
else:
    st.sidebar.success("OFFLINE PRIVACY MODE — zero external network calls.")

# ---------- 5. Load Selected Map ----------
arr_main, t_main, bounds_main, map_dist_names, dist_id_grid = load_raster_and_mask(
    str(map_path_a), map_path_a.stat().st_mtime, str(AOI_PATH), AOI_PATH.stat().st_mtime
)

is_diff = map_mode == "diff"
diff_ready = True
diff_df = pd.DataFrame()
stats_df = pd.DataFrame()

if is_diff:
    arr_base, t_base, _ = load_raster_only(str(map_path_b), map_path_b.stat().st_mtime)
    if arr_base.shape != arr_main.shape or not np.allclose(t_base, t_main, atol=1e-6):
        st.error(
            f"Grid mismatch: `{map_path_a.name}` and `{map_path_b.name}` "
            "do not align pixel-for-pixel."
        )
        diff_ready = False
        display_arr = arr_main
    else:
        display_arr = arr_main - arr_base
else:
    display_arr = arr_main

mask_keep = None
if selected_district != "All 7 Districts" and selected_district in map_dist_names:
    d_idx = map_dist_names.index(selected_district) + 1
    mask_keep = dist_id_grid == d_idx

if is_diff and diff_ready:
    diff_df = compute_diff_stats(display_arr, t_main, dist_id_grid, map_dist_names)
elif not is_diff:
    stats_df = compute_live_stats(
        display_arr, t_main, dist_id_grid, map_dist_names, threshold
    )

overlay_bounds = [
    [bounds_main[1], bounds_main[0]],
    [bounds_main[3], bounds_main[2]],
]

# ---------- 6. Tabs Layout ----------
tab_map, tab_point, tab_stats, tab_models, tab_about = st.tabs(
    [
        "Interactive Risk Map",
        "Point Risk Checker",
        "District Analytics",
        "Model Evaluation & Triggers",
        "Offline & Privacy Info",
    ]
)

with tab_map:
    if is_diff and diff_ready:
        view_df = (
            diff_df
            if selected_district == "All 7 Districts"
            else diff_df[diff_df["district"] == selected_district]
        )
        valid_mask = np.isfinite(display_arr) & (dist_id_grid > 0)
        if mask_keep is not None:
            valid_mask = valid_mask & mask_keep
        vals = display_arr[valid_mask]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Scope", selected_district)
        c2.metric(f"Mean Diff ({name_a} − {name_b})", f"{vals.mean():+.4f}" if len(vals) else "N/A")
        c3.metric("Higher Risk (≥ +0.10)", f"{(vals >= 0.10).mean()*100:.1f}%" if len(vals) else "N/A")
        c4.metric("Lower Risk (≤ −0.10)", f"{(vals <= -0.10).mean()*100:.1f}%" if len(vals) else "N/A")
    elif not is_diff:
        view_df = (
            stats_df
            if selected_district == "All 7 Districts"
            else stats_df[stats_df["district"] == selected_district]
        )
        tot_area = float(view_df["area_sqkm"].sum()) if not view_df.empty else 0.0
        hp_area = float(view_df["above_thr_sqkm"].sum()) if not view_df.empty else 0.0
        hp_pct = (hp_area / tot_area * 100.0) if tot_area > 0 else 0.0
        mean_risk = (
            float(np.average(view_df["mean_prob"], weights=view_df["valid_cells"]))
            if not view_df.empty
            else 0.0
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Scope", selected_district)
        c2.metric("Mean Susceptibility", f"{mean_risk:.3f}")
        c3.metric(f"Area ≥ {threshold:.2f} Risk", f"{hp_area:,.1f} km²")
        c4.metric(f"Share ≥ {threshold:.2f} Risk", f"{hp_pct:.1f}%")

    if not (is_diff and not diff_ready):
        if use_online_tiles:
            m = folium.Map(tiles="OpenStreetMap", control_scale=True)
        else:
            m = folium.Map(tiles=None, control_scale=True, prefer_canvas=True)
            m.get_root().header.add_child(
                folium.Element(
                    "<style>.leaflet-container { background: #F1F5F9 !important; }</style>"
                )
            )

        png_uri = raster_to_png_data_uri(
            display_arr,
            is_diff=is_diff,
            hotspot_only=hotspot_only,
            threshold=threshold,
            mask_keep=mask_keep,
        )
        folium.raster_layers.ImageOverlay(
            name=selected_map_label,
            image=png_uri,
            bounds=overlay_bounds,
            opacity=opacity,
            interactive=False,
            cross_origin=False,
            zindex=2,
        ).add_to(m)

        fc_copy = copy.deepcopy(geojson_fc)
        if is_diff:
            lookup = diff_df.set_index("district").to_dict("index") if not diff_df.empty else {}
            tooltip_fields = ["district", "area_sqkm", "mean_diff", "pct_higher_010", "pct_lower_010"]
            tooltip_aliases = [
                "District:",
                "Area (km²):",
                f"Mean Diff ({name_a} − {name_b}):",
                "Higher ≥ +0.10 (%):",
                "Lower ≤ −0.10 (%):",
            ]
        else:
            lookup = stats_df.set_index("district").to_dict("index") if not stats_df.empty else {}
            tooltip_fields = [
                "district",
                "area_sqkm",
                "mean_prob",
                "above_thr_pct",
                "above_thr_sqkm",
            ]
            tooltip_aliases = [
                "District:",
                "Area (km²):",
                "Mean Risk:",
                f"Risk ≥ {threshold:.2f} (%):",
                f"Risk ≥ {threshold:.2f} (km²):",
            ]

        for feat in fc_copy["features"]:
            dname = feat["properties"]["district"]
            if dname in lookup:
                feat["properties"].update(lookup[dname])
            for k in tooltip_fields:
                feat["properties"].setdefault(k, "N/A")

        def style_fn(feature):
            dname = feature["properties"]["district"]
            if selected_district != "All 7 Districts" and dname == selected_district:
                return {"fillOpacity": 0.0, "color": "#0f172a", "weight": 2.8}
            return {"fillOpacity": 0.0, "color": "#334155", "weight": 1.2}

        folium.GeoJson(
            fc_copy,
            name="District Boundaries",
            style_function=style_fn,
            tooltip=GeoJsonTooltip(
                fields=tooltip_fields,
                aliases=tooltip_aliases,
                localize=True,
                sticky=True,
            ),
        ).add_to(m)

        for feat in fc_copy["features"]:
            dname = feat["properties"]["district"]
            if selected_district != "All 7 Districts" and dname != selected_district:
                continue
            b_list = bounds_per_district.get(dname)
            if b_list:
                c_lat = (b_list[0][0] + b_list[1][0]) / 2.0
                c_lon = (b_list[0][1] + b_list[1][1]) / 2.0
                folium.Marker(
                    location=[c_lat, c_lon],
                    icon=folium.DivIcon(
                        html=(
                            f'<div style="font-size:10px;font-weight:700;color:#0f172a;'
                            f'background:rgba(255,255,255,0.78);padding:1px 5px;'
                            f'border-radius:4px;border:1px solid #64748b;'
                            f'white-space:nowrap;transform:translate(-50%,-50%);">'
                            f'{dname}</div>'
                        )
                    ),
                ).add_to(m)

        if selected_district != "All 7 Districts" and selected_district in bounds_per_district:
            m.fit_bounds(bounds_per_district[selected_district])
        else:
            m.fit_bounds(overlay_bounds)

        folium.LayerControl(collapsed=True).add_to(m)
        m.get_root().html.add_child(folium.Element(legend_html(is_diff, name_a, name_b)))

        st_folium(
            m,
            key="main_risk_map",
            height=580,
            use_container_width=True,
            returned_objects=[],
        )
        st.caption(
            "Tip: Hover over any district to see live statistics. Switch the sidebar layer "
            "to inspect Day 12 − Day 9 trigger shifts or isolate High-Risk hotspots."
        )

with tab_point:
    st.subheader("Offline GPS Point Risk Checker")
    st.write(
        "Enter any latitude and longitude inside the 7 study districts to compare its "
        "landslide risk across all saved model generations. Everything runs locally on your machine."
    )

    col_lat, col_lon = st.columns(2)
    with col_lat:
        pt_lat = st.number_input(
            "Latitude (°N)",
            min_value=5.80000,
            max_value=9.90000,
            value=round(default_pt[0], 5),
            step=0.00500,
            format="%.5f",
            key="pt_lat",
        )
    with col_lon:
        pt_lon = st.number_input(
            "Longitude (°E)",
            min_value=79.50000,
            max_value=82.00000,
            value=round(default_pt[1], 5),
            step=0.00500,
            format="%.5f",
            key="pt_lon",
        )

    hit_district = find_district_for_point(geojson_fc, pt_lon, pt_lat)
    point_rows = []
    for label, p_path in prob_maps:
        p_arr, p_t, _ = load_raster_only(str(p_path), p_path.stat().st_mtime)
        val = sample_point_prob(p_arr, p_t, pt_lon, pt_lat)
        point_rows.append(
            {
                "Model Map Layer": label,
                "Probability": f"{val:.4f}" if val is not None else "No Data",
                "Risk Class": classify_risk(val),
                f"≥ {threshold:.2f} Alert?": (
                    "YES (High Risk)" if (val is not None and val >= threshold) else "No"
                )
                if val is not None
                else "N/A",
                "_val": val,
            }
        )

    pt_df = pd.DataFrame(point_rows)
    if hit_district is None:
        st.warning(
            f"Coordinates `({pt_lat:.5f}, {pt_lon:.5f})` fall outside the 7 study district boundaries. "
            "Move the coordinates inside your study area."
        )
    else:
        latest_val = pt_df.iloc[0]["_val"] if not pt_df.empty else None
        latest_cls = classify_risk(latest_val)
        pc1, pc2, pc3 = st.columns(3)
        pc1.metric("Matched District", hit_district)
        pc2.metric("Latest Model Probability", f"{latest_val:.3f}" if latest_val is not None else "N/A")
        pc3.metric("Risk Class", latest_cls)

        if latest_val is not None and latest_val >= threshold:
            st.error(
                f"Alert: At threshold {threshold:.2f}, this location is flagged as "
                f"**{latest_cls}** risk under `{pt_df.iloc[0]['Model Map Layer']}`."
            )
        elif latest_val is not None:
            st.success(
                f"Below threshold ({threshold:.2f}): Classified as **{latest_cls}** risk "
                f"under `{pt_df.iloc[0]['Model Map Layer']}`."
            )

    if not pt_df.empty:
        st.dataframe(pt_df.drop(columns=["_val"]), hide_index=True)

    # Focused offline pin map centered on the checked coordinate
    if use_online_tiles:
        pm = folium.Map(location=[pt_lat, pt_lon], zoom_start=11, tiles="OpenStreetMap", control_scale=True)
    else:
        pm = folium.Map(location=[pt_lat, pt_lon], zoom_start=11, tiles=None, control_scale=True, prefer_canvas=True)
        pm.get_root().header.add_child(
            folium.Element(
                "<style>.leaflet-container { background: #F1F5F9 !important; }</style>"
            )
        )

    if not (is_diff and not diff_ready):
        pt_png_uri = raster_to_png_data_uri(
            display_arr,
            is_diff=is_diff,
            hotspot_only=False,
            threshold=threshold,
            mask_keep=None,
        )
        folium.raster_layers.ImageOverlay(
            name=selected_map_label,
            image=pt_png_uri,
            bounds=overlay_bounds,
            opacity=opacity,
            interactive=False,
            cross_origin=False,
            zindex=2,
        ).add_to(pm)

    folium.GeoJson(
        geojson_fc,
        name="District Boundaries",
        style_function=lambda _: {"fillOpacity": 0.0, "color": "#334155", "weight": 1.3},
    ).add_to(pm)

    pin_color = risk_color(classify_risk(pt_df.iloc[0]["_val"])) if (hit_district and not pt_df.empty) else "#0f172a"
    folium.CircleMarker(
        location=[pt_lat, pt_lon],
        radius=9,
        color="#0f172a",
        weight=2.5,
        fill=True,
        fill_color=pin_color,
        fill_opacity=0.95,
        tooltip=f"{hit_district or 'Outside AOI'} ({pt_lat:.4f}, {pt_lon:.4f})",
    ).add_to(pm)

    pm.get_root().html.add_child(folium.Element(legend_html(is_diff, name_a, name_b)))
    st_folium(
        pm,
        key="point_checker_map",
        height=440,
        use_container_width=True,
        returned_objects=[],
    )
    st.caption(
        "Note: Susceptibility values reflect ~180 m raster grid cells (not site-specific geotechnical surveys). "
        "Coordinates remain strictly inside local RAM and are never logged or transmitted."
    )

with tab_stats:
    if is_diff and not diff_ready:
        st.warning("Cannot compute comparison table because the two GeoTIFF grids do not match.")
    elif is_diff and diff_ready:
        st.subheader(f"District Comparison: {name_a} − {name_b}")
        st.dataframe(diff_df, hide_index=True)
        csv_bytes = diff_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Comparison CSV",
            data=csv_bytes,
            file_name="ditwah_district_layer_diff.csv",
            mime="text/csv",
        )
    else:
        st.subheader(f"Live District Summary (Threshold ≥ {threshold:.2f})")
        st.dataframe(stats_df, hide_index=True)
        csv_bytes = stats_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Live Summary CSV",
            data=csv_bytes,
            file_name=f"ditwah_district_risk_thr_{int(threshold*100)}.csv",
            mime="text/csv",
        )

        if not stats_df.empty:
            fig = make_stacked_chart(stats_df, threshold)
            st.pyplot(fig)
            plt.close(fig)

    show_csv_if_exists(
        DOC_DIR / "day12_district_risk_summary.csv",
        "Saved Day 12 District Summary (Day 9 vs Static 32 vs Full 35)",
    )
    show_csv_if_exists(
        DOC_DIR / "day9_district_risk_summary.csv",
        "Saved Day 9 vs Day 7 Summary",
    )

with tab_models:
    has_d12 = show_csv_if_exists(
        DOC_DIR / "day12_district_risk_summary.csv",
        "Day 12 Trigger-Aware Spatial Risk Summary",
    )
    if has_d12:
        show_img_if_exists(
            DOC_DIR / "day12_trigger_risk_maps.png",
            "Day 12: Static (32 feats) vs Full Ditwah Hazard (35 feats)",
        )
        c12a, c12b = st.columns(2)
        with c12a:
            show_img_if_exists(
                DOC_DIR / "day12_day9_vs_day12_comparison.png",
                "Day 9 (Terrain 23) vs Day 12 Comparison",
            )
        with c12b:
            show_img_if_exists(
                DOC_DIR / "day12_district_risk_chart.png",
                "Day 12 High-Risk Share Across Feature Generations",
            )
        st.markdown("---")

    has_d10 = show_csv_if_exists(
        DOC_DIR / "day10_model_comparison.csv",
        "Day 10 Spatial CV Comparison (Terrain vs Static vs Cyclone Ditwah Triggers)",
    )
    show_csv_if_exists(DOC_DIR / "day10_district_auc.csv", "Day 10 District-Level Spatial CV AUC")

    if has_d10:
        col_a, col_b = st.columns(2)
        with col_a:
            show_img_if_exists(DOC_DIR / "day10_roc_comparison.png", "Day 10 ROC Comparison")
        with col_b:
            show_img_if_exists(DOC_DIR / "day10_feature_importance.png", "Day 10 Top 20 Features")
        show_img_if_exists(DOC_DIR / "day10_trigger_eda.png", "Day 10 Trigger Factor Distributions")
        st.markdown("---")

    show_csv_if_exists(DOC_DIR / "day8_model_comparison.csv", "Day 8 Multi-Scale Terrain CV Comparison")
    show_csv_if_exists(DOC_DIR / "day8_district_auc.csv", "Day 8 District-Level Spatial CV AUC")

    col1, col2 = st.columns(2)
    with col1:
        show_img_if_exists(
            DOC_DIR / "day9_day7_vs_day9_comparison.png",
            "Day 7 (6 feats) vs Day 9 (23 feats) Risk Maps",
        )
        show_img_if_exists(
            DOC_DIR / "day8_upgrade_roc_comparison.png",
            "Day 8 ROC Comparison",
        )
    with col2:
        show_img_if_exists(
            DOC_DIR / "day9_district_risk_chart.png",
            "Day 9 District Risk Chart",
        )
        show_img_if_exists(
            DOC_DIR / "day8_feature_importance.png",
            "Day 8 Feature Importance",
        )
    show_img_if_exists(
        DOC_DIR / "day8_calibration_and_threshold.png",
        "Day 8 Calibration & Threshold Curve",
    )

with tab_about:
    st.subheader("System Status & Local Data Inventory")
    st.write(
        "- **Privacy:** All raster processing, risk filtering, GPS point checks, and statistical summaries "
        "run locally on this machine. No coordinates or files are logged or uploaded anywhere.\n"
        "- **Offline Map Mode:** Enabled by default (`tiles=None`). District polygons and "
        "GeoTIFF susceptibility overlays are rendered completely from local files.\n"
        "- **Git Policy:** Keep `data/` and `models/` local and untracked; only `src/`, `doc/`, "
        "`README.md`, and `requirements.txt` should be pushed to GitHub."
    )

    inventory_rows = []
    check_files = [
        AOI_PATH,
        DAY12_FULL_TIF,
        DAY12_STATIC_TIF,
        DAY9_TIF,
        DAY7_TIF,
        PROC_DIR / "day10_full_features.csv",
        BASE_DIR / "models" / "day8_best_upgraded_model.joblib",
        BASE_DIR / "models" / "day10_best_static_model.joblib",
        BASE_DIR / "models" / "day10_best_full_model.joblib",
    ]
    for p in check_files:
        exists = p.exists()
        size_mb = round(p.stat().st_size / (1024 * 1024), 2) if exists else 0.0
        inventory_rows.append(
            {
                "File": str(p),
                "Status": "READY" if exists else "MISSING",
                "Size (MB)": size_mb,
            }
        )
    st.dataframe(pd.DataFrame(inventory_rows), hide_index=True)