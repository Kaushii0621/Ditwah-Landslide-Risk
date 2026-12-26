from pathlib import Path
import sqlite3
import sys

import geopandas as gpd
import matplotlib
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
import shapely

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 1. Paths & Settings ----------
AOI_PATH = Path("data/processed/day3_aoi_districts.geojson")
OSM_GPKG = Path("data/raw/osm/sri-lanka.gpkg")
DOC_DIR = Path("doc")

RISK_MAP_CANDIDATES = [
    ("Day 12 Full (+ Ditwah Rainfall, 35 feats)", Path("data/processed/day12_full_risk_prob_map.tif")),
    ("Day 12 Static (Terrain + OSM + LULC, 32 feats)", Path("data/processed/day12_static_risk_prob_map.tif")),
    ("Day 9 Upgraded (Terrain 23 feats)", Path("data/processed/day9_upgraded_risk_prob_map.tif")),
]

ROADS_LAYER = "gis_osm_roads_free"
BUILDINGS_LAYER = "gis_osm_buildings_a_free"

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

DISTRICT_CANDIDATES = (
    "district",
    "shapename",
    "adm2_en",
    "adm2",
    "district_name",
    "name",
    "region",
)

HIGH_THR = 0.50
VHIGH_THR = 0.75
SEG_MAX_M = 90.0  # Split roads every <= 90 m (half of ~180 m raster cell)


# ---------- 2. Helper Functions ----------
def find_col(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def get_gpkg_layers(gpkg_path):
    with sqlite3.connect(gpkg_path) as conn:
        return {row[0] for row in conn.execute("SELECT table_name FROM gpkg_contents")}


def df_to_markdown(df):
    """Convert a DataFrame to a clean Markdown table without extra packages."""
    if df is None or df.empty:
        return "_No records available._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = [str(v).replace("|", "/") for v in row.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def sample_grid(risk_arr, transform, lons, lats):
    """Read risk probabilities at (lon, lat) arrays directly from RAM."""
    h, w = risk_arr.shape
    cols = np.floor((lons - transform.c) / transform.a).astype(np.int64)
    rows = np.floor((lats - transform.f) / transform.e).astype(np.int64)
    ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    out = np.full(len(lons), np.nan, dtype=np.float32)
    out[ok] = risk_arr[rows[ok], cols[ok]]
    return out


def analyze_district_roads(d_name, d_geom_4326, risk_arr, transform, to_ll):
    """Clip roads to one district, segmentize in meters, and measure exposed km."""
    bbox = tuple(float(v) for v in d_geom_4326.bounds)
    roads = gpd.read_file(OSM_GPKG, layer=ROADS_LAYER, bbox=bbox)
    if roads.empty:
        return None, None, None, None

    if roads.crs is None:
        roads = roads.set_crs(epsg=4326)
    elif roads.crs.to_epsg() != 4326:
        roads = roads.to_crs(epsg=4326)

    roads = roads[roads.geometry.notnull() & (~roads.geometry.is_empty)].copy()
    roads = gpd.clip(roads, d_geom_4326)
    if roads.empty:
        return None, None, None, None

    roads = roads.explode(index_parts=False).reset_index(drop=True)
    roads = roads[roads.geometry.geom_type == "LineString"].reset_index(drop=True)
    if roads.empty:
        return None, None, None, None

    if "fclass" in roads.columns:
        fclasses = roads["fclass"].fillna("unknown").astype(str)
        roads = roads[~fclasses.isin(NON_ROAD_FCLASSES)].reset_index(drop=True)
        if roads.empty:
            return None, None, None, None
        fclass_arr = roads["fclass"].fillna("unknown").astype(str).to_numpy()
        is_maj_arr = np.isin(fclass_arr, list(MAJOR_ROAD_FCLASSES))
    else:
        fclass_arr = np.full(len(roads), "road", dtype=object)
        is_maj_arr = np.ones(len(roads), dtype=bool)

    if "name" in roads.columns:
        names_arr = roads["name"].fillna("").astype(str).str.strip().to_numpy()
    else:
        names_arr = np.full(len(roads), "", dtype=object)

    # Project to UTM 44N (meters) and split long lines into <= 90 m sub-segments
    roads_utm = roads.to_crs(epsg=32644)
    seg_geoms = shapely.segmentize(roads_utm.geometry.to_numpy(), max_segment_length=SEG_MAX_M)
    coords, line_idx = shapely.get_coordinates(seg_geoms, return_index=True)

    same_line = line_idx[:-1] == line_idx[1:]
    if not same_line.any():
        return None, None, None, None

    p1 = coords[:-1][same_line]
    p2 = coords[1:][same_line]
    parent_idx = line_idx[:-1][same_line]

    seg_len_km = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1]) / 1000.0
    mid_x = 0.5 * (p1[:, 0] + p2[:, 0])
    mid_y = 0.5 * (p1[:, 1] + p2[:, 1])

    m_lon, m_lat = to_ll.transform(mid_x, mid_y)
    probs = sample_grid(risk_arr, transform, m_lon, m_lat)

    valid = np.isfinite(probs)
    high_plus = valid & (probs >= HIGH_THR)
    vhigh = valid & (probs >= VHIGH_THR)
    maj = is_maj_arr[parent_idx]

    maj_valid_km = float(seg_len_km[maj & valid].sum())
    maj_hp_km = float(seg_len_km[maj & high_plus].sum())
    maj_vh_km = float(seg_len_km[maj & vhigh].sum())

    all_valid_km = float(seg_len_km[valid].sum())
    all_hp_km = float(seg_len_km[high_plus].sum())
    all_vh_km = float(seg_len_km[vhigh].sum())

    stats = {
        "district": d_name,
        "all_roads_km": round(all_valid_km, 1),
        "all_high_plus_km": round(all_hp_km, 1),
        "all_vhigh_km": round(all_vh_km, 1),
        "all_high_plus_pct": round(all_hp_km / all_valid_km * 100.0, 2) if all_valid_km > 0 else 0.0,
        "major_roads_km": round(maj_valid_km, 1),
        "major_high_plus_km": round(maj_hp_km, 1),
        "major_vhigh_km": round(maj_vh_km, 1),
        "major_high_plus_pct": round(maj_hp_km / maj_valid_km * 100.0, 2) if maj_valid_km > 0 else 0.0,
    }

    # Named major road corridor summary
    seg_names = names_arr[parent_idx]
    named_mask = maj & valid & (seg_names != "")
    named_df = None
    if named_mask.any():
        named_df = pd.DataFrame(
            {
                "district": d_name,
                "road_name": seg_names[named_mask],
                "fclass": fclass_arr[parent_idx[named_mask]],
                "total_km": seg_len_km[named_mask],
                "high_plus_km": seg_len_km[named_mask] * (probs[named_mask] >= HIGH_THR),
                "vhigh_km": seg_len_km[named_mask] * (probs[named_mask] >= VHIGH_THR),
                "risk_v": probs[named_mask],
            }
        )

    # Extract coordinates of major roads for the hotspot map
    maj_idx = np.where(maj & valid)[0]
    maj_low_segs, maj_hp_segs, maj_vh_segs = None, None, None
    if len(maj_idx) > 0:
        x1, y1 = to_ll.transform(p1[maj_idx, 0], p1[maj_idx, 1])
        x2, y2 = to_ll.transform(p2[maj_idx, 0], p2[maj_idx, 1])
        seg_ll = np.stack([np.column_stack([x1, y1]), np.column_stack([x2, y2])], axis=1)
        mp = probs[maj_idx]
        maj_low_segs = seg_ll[mp < HIGH_THR]
        maj_hp_segs = seg_ll[(mp >= HIGH_THR) & (mp < VHIGH_THR)]
        maj_vh_segs = seg_ll[mp >= VHIGH_THR]

    return stats, named_df, (maj_low_segs, maj_hp_segs, maj_vh_segs), len(roads)


def analyze_district_buildings(d_geom_4326, risk_arr, transform):
    """Count mapped OSM building footprints inside High / Very High risk pixels."""
    bbox = tuple(float(v) for v in d_geom_4326.bounds)
    blds = gpd.read_file(OSM_GPKG, layer=BUILDINGS_LAYER, bbox=bbox)
    if blds.empty:
        return 0, 0, 0

    if blds.crs is None:
        blds = blds.set_crs(epsg=4326)
    elif blds.crs.to_epsg() != 4326:
        blds = blds.to_crs(epsg=4326)

    blds = blds[blds.geometry.notnull() & (~blds.geometry.is_empty)]
    pts = blds.geometry.representative_point()
    inside = pts[pts.within(d_geom_4326)]
    if inside.empty:
        return 0, 0, 0

    probs = sample_grid(
        risk_arr,
        transform,
        inside.x.to_numpy(dtype=np.float64),
        inside.y.to_numpy(dtype=np.float64),
    )
    valid = np.isfinite(probs)
    n_valid = int(valid.sum())
    n_hp = int((valid & (probs >= HIGH_THR)).sum())
    n_vh = int((valid & (probs >= VHIGH_THR)).sum())
    return n_valid, n_hp, n_vh


# ---------- 3. Main Execution ----------
def main():
    if not hasattr(shapely, "segmentize") or not hasattr(shapely, "get_coordinates"):
        sys.exit("ERROR: Please upgrade shapely>=2.0 in .venv before running Day 14.")
    if not AOI_PATH.exists():
        sys.exit(f"ERROR: AOI boundary not found: {AOI_PATH}")
    if not OSM_GPKG.exists():
        sys.exit(f"ERROR: OSM GeoPackage not found: {OSM_GPKG}")

    risk_label, risk_path = None, None
    for lbl, p in RISK_MAP_CANDIDATES:
        if p.exists():
            risk_label, risk_path = lbl, p
            break
    if risk_path is None:
        sys.exit("ERROR: No Day 12 or Day 9 GeoTIFF risk map found in data/processed/.")

    layers = get_gpkg_layers(OSM_GPKG)
    if ROADS_LAYER not in layers:
        sys.exit(f"ERROR: Layer '{ROADS_LAYER}' not found inside {OSM_GPKG}.")
    has_buildings = BUILDINGS_LAYER in layers

    print(f"Using risk map : {risk_path} ({risk_label})")
    print(f"OSM buildings  : {'AVAILABLE' if has_buildings else 'NOT FOUND (skipping)'}")

    DOC_DIR.mkdir(parents=True, exist_ok=True)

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

    with rasterio.open(risk_path) as src:
        risk_arr = np.ma.filled(src.read(1, masked=True).astype(np.float32), np.nan)
        risk_arr[risk_arr < -100.0] = np.nan
        transform = src.transform
        h, w = risk_arr.shape
        extent = [
            transform.c,
            transform.c + w * transform.a,
            transform.f + h * transform.e,
            transform.f,
        ]
        target_crs = src.crs or "EPSG:4326"

    to_ll = Transformer.from_crs("EPSG:32644", target_crs, always_xy=True)

    exposure_rows = []
    named_parts = []
    low_all, hp_all, vh_all = [], [], []

    print(f"\nAnalyzing OSM exposure across {len(dist_names)} districts...")
    for d_name, geom in zip(dist_names, gdf.geometry):
        geom_ok = geom if geom.is_valid else geom.buffer(0)
        stats, named_df, seg_pack, n_roads = analyze_district_roads(
            d_name, geom_ok, risk_arr, transform, to_ll
        )
        if stats is None:
            print(f"  {d_name:15s}: no roads intersected")
            continue

        if has_buildings:
            b_tot, b_hp, b_vh = analyze_district_buildings(geom_ok, risk_arr, transform)
            stats["buildings_mapped"] = b_tot
            stats["buildings_high_plus"] = b_hp
            stats["buildings_vhigh"] = b_vh
            stats["buildings_high_plus_pct"] = (
                round(b_hp / b_tot * 100.0, 2) if b_tot > 0 else 0.0
            )

        exposure_rows.append(stats)
        if named_df is not None:
            named_parts.append(named_df)
        if seg_pack is not None:
            sl, shp, svh = seg_pack
            if sl is not None and len(sl):
                low_all.append(sl)
            if shp is not None and len(shp):
                hp_all.append(shp)
            if svh is not None and len(svh):
                vh_all.append(svh)

        extra = (
            f" | buildings≥0.50: {stats['buildings_high_plus']:,}/{stats['buildings_mapped']:,}"
            if has_buildings
            else ""
        )
        print(
            f"  {d_name:15s}: {n_roads:6,} roads | "
            f"major≥0.50: {stats['major_high_plus_km']:5.1f}/{stats['major_roads_km']:5.1f} km "
            f"({stats['major_high_plus_pct']:.1f}%){extra}"
        )

    if not exposure_rows:
        sys.exit("ERROR: No road exposure data computed.")

    exp_df = (
        pd.DataFrame(exposure_rows)
        .sort_values("major_high_plus_km", ascending=False)
        .reset_index(drop=True)
    )
    exp_csv = DOC_DIR / "day14_exposure_summary.csv"
    exp_df.to_csv(exp_csv, index=False, encoding="utf-8")

    # Top named exposed major roads
    top_roads_df = pd.DataFrame()
    top_roads_csv = DOC_DIR / "day14_top_exposed_roads.csv"
    if named_parts:
        all_named = pd.concat(named_parts, ignore_index=True)
        grp = (
            all_named.groupby(["district", "road_name", "fclass"], as_index=False)
            .agg(
                total_km=("total_km", "sum"),
                high_plus_km=("high_plus_km", "sum"),
                vhigh_km=("vhigh_km", "sum"),
                max_risk=("risk_v", "max"),
            )
            .sort_values(["vhigh_km", "high_plus_km"], ascending=False)
            .head(20)
            .reset_index(drop=True)
        )
        for col in ("total_km", "high_plus_km", "vhigh_km"):
            grp[col] = grp[col].round(2)
        grp["max_risk"] = grp["max_risk"].round(3)
        top_roads_df = grp
        top_roads_df.to_csv(top_roads_csv, index=False, encoding="utf-8")

    # ---------- Chart 1: District Road Exposure Bar Chart ----------
    plot_df = exp_df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_df))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True)
    fig.suptitle(
        f"Day 14: Road Network Exposure to High Landslide Risk\n({risk_label})",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Major roads (km)
    ax0 = axes[0]
    m_hp = plot_df["major_high_plus_km"].to_numpy()
    m_vh = plot_df["major_vhigh_km"].to_numpy()
    ax0.barh(y, m_hp - m_vh, color="#F4A261", label="High (0.50–0.75)")
    ax0.barh(y, m_vh, left=m_hp - m_vh, color="#D1495B", label="Very High (≥ 0.75)")
    for i, val in enumerate(m_hp):
        ax0.text(val + max(m_hp.max() * 0.02, 0.5), i, f"{val:.1f} km", va="center", fontsize=8.4)
    ax0.set_yticks(y)
    ax0.set_yticklabels(plot_df["district"])
    ax0.set_xlim(0, max(m_hp.max() * 1.24, 5.0))
    ax0.set_xlabel("Exposed Major Road Length (km)")
    ax0.set_title("Major Corridors (Primary/Secondary/Tertiary)", fontsize=10.5, fontweight="bold")
    ax0.legend(loc="lower right", fontsize=8.5)
    ax0.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: All vehicular roads (km)
    ax1 = axes[1]
    a_hp = plot_df["all_high_plus_km"].to_numpy()
    a_vh = plot_df["all_vhigh_km"].to_numpy()
    ax1.barh(y, a_hp - a_vh, color="#F4A261", label="High (0.50–0.75)")
    ax1.barh(y, a_vh, left=a_hp - a_vh, color="#D1495B", label="Very High (≥ 0.75)")
    for i, val in enumerate(a_hp):
        ax1.text(val + max(a_hp.max() * 0.02, 1.0), i, f"{val:.1f} km", va="center", fontsize=8.4)
    ax1.set_xlim(0, max(a_hp.max() * 1.24, 10.0))
    ax1.set_xlabel("Exposed All Vehicular Road Length (km)")
    ax1.set_title("All Vehicular Roads (incl. Local/Tracks)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    chart_path = DOC_DIR / "day14_road_exposure_chart.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 2: Exposed Major Roads Hotspot Map ----------
    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_bad(color="#F2F2F2")

    fig, ax = plt.subplots(figsize=(9.2, 8.6))
    im = ax.imshow(
        risk_arr,
        extent=extent,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        alpha=0.88,
        interpolation="nearest",
    )
    gdf.boundary.plot(ax=ax, color="#1F2937", linewidth=0.85, zorder=2)

    if low_all:
        ax.add_collection(
            LineCollection(np.concatenate(low_all), colors="#475569", linewidths=0.55, alpha=0.55, zorder=3)
        )
    if hp_all:
        ax.add_collection(
            LineCollection(np.concatenate(hp_all), colors="#0F172A", linewidths=1.35, alpha=0.92, zorder=4)
        )
    if vh_all:
        ax.add_collection(
            LineCollection(np.concatenate(vh_all), colors="#00E5FF", linewidths=1.45, alpha=0.95, zorder=5)
        )

    for d_name, geom in zip(dist_names, gdf.geometry):
        rp = geom.representative_point()
        ax.text(
            rp.x,
            rp.y,
            d_name,
            fontsize=8.2,
            fontweight="bold",
            ha="center",
            va="center",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#334155", alpha=0.82),
            zorder=6,
        )

    cb = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025)
    cb.set_label("Landslide Hazard Probability (0–1)", fontsize=9.5)

    handles = [
        Line2D([0], [0], color="#475569", lw=1.0, alpha=0.75, label="Major Roads (< 0.50)"),
        Line2D([0], [0], color="#0F172A", lw=2.0, label="Exposed Major Roads (0.50–0.75)"),
        Line2D([0], [0], color="#00E5FF", lw=2.2, label="Very High-Risk Major Roads (≥ 0.75)"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.92)
    ax.set_title(
        f"Day 14: Major Road Exposure Hotspots\n({risk_label})",
        fontsize=12.0,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(alpha=0.22, linestyle="--")
    fig.tight_layout()
    map_path = DOC_DIR / "day14_exposure_hotspot_map.png"
    fig.savefig(map_path, dpi=160)
    plt.close(fig)

    # ---------- Final Auto-Compiled Research Report ----------
    report_lines = [
        "# Cyclone Ditwah Landslide Risk Assessment — Final Quantitative Report",
        "",
        f"- **Risk map used for exposure analysis:** `{risk_path}` ({risk_label})",
        f"- **Study districts analyzed:** {len(exp_df)} ({', '.join(exp_df['district'].tolist())})",
        f"- **Road segmentation resolution:** <= {int(SEG_MAX_M)} m (UTM Zone 44N, `EPSG:32644`)",
        f"- **Thresholds:** High (`>= {HIGH_THR:.2f}`), Very High (`>= {VHIGH_THR:.2f}`)",
        "",
        "## 1. Totals Across All Analyzed Districts",
        "",
        f"- **All vehicular roads exposed (>= 0.50):** {exp_df['all_high_plus_km'].sum():,.1f} / {exp_df['all_roads_km'].sum():,.1f} km "
        f"({exp_df['all_high_plus_km'].sum() / max(exp_df['all_roads_km'].sum(), 1e-6) * 100:.1f}%)",
        f"- **Major corridors exposed (>= 0.50):** {exp_df['major_high_plus_km'].sum():,.1f} / {exp_df['major_roads_km'].sum():,.1f} km "
        f"({exp_df['major_high_plus_km'].sum() / max(exp_df['major_roads_km'].sum(), 1e-6) * 100:.1f}%)",
        f"- **Major corridors in Very High risk (>= 0.75):** {exp_df['major_vhigh_km'].sum():,.1f} km",
    ]
    if has_buildings:
        tot_b = int(exp_df["buildings_mapped"].sum())
        hp_b = int(exp_df["buildings_high_plus"].sum())
        vh_b = int(exp_df["buildings_vhigh"].sum())
        pct_b = (hp_b / tot_b * 100.0) if tot_b > 0 else 0.0
        report_lines.append(
            f"- **Mapped OSM buildings exposed (>= 0.50 / >= 0.75):** {hp_b:,} ({pct_b:.1f}%) / {vh_b:,} out of {tot_b:,} buildings"
        )

    report_lines += [
        "",
        "## 2. District Infrastructure Exposure (Day 14)",
        "",
        df_to_markdown(exp_df),
        "",
    ]

    if not top_roads_df.empty:
        report_lines += [
            "## 3. Top 20 Exposed Named Major Roads",
            "",
            df_to_markdown(top_roads_df),
            "",
        ]

    # Automatically attach saved Days 8–12 evaluation tables verbatim
    for section_title, csv_file in [
        ("4. Day 10 Spatial CV Comparison (Terrain vs Static vs Ditwah Triggers)", DOC_DIR / "day10_model_comparison.csv"),
        ("5. Day 10 District-Level Spatial CV AUC", DOC_DIR / "day10_district_auc.csv"),
        ("6. Day 12 District Risk Summary (Day 9 vs Static 32 vs Full 35)", DOC_DIR / "day12_district_risk_summary.csv"),
        ("7. Day 8 Multi-Scale Terrain CV Comparison", DOC_DIR / "day8_model_comparison.csv"),
    ]:
        if csv_file.exists():
            sdf = pd.read_csv(csv_file)
            report_lines += [f"## {section_title}", "", df_to_markdown(sdf), ""]

    report_lines += [
        "## Limitations",
        "",
        "- OSM coverage varies across rural Sri Lankan highlands; mapped building counts and road totals represent lower bounds.",
        "- Susceptibility probabilities reflect regional ~180 m raster grid screening cells, not site-specific geotechnical surveys.",
        "",
    ]

    report_path = DOC_DIR / "day14_final_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n=== Day 14 Totals ===")
    print(f"  All roads >= 0.50   : {exp_df['all_high_plus_km'].sum():,.1f} / {exp_df['all_roads_km'].sum():,.1f} km")
    print(f"  Major roads >= 0.50 : {exp_df['major_high_plus_km'].sum():,.1f} / {exp_df['major_roads_km'].sum():,.1f} km")
    print(f"  Major roads >= 0.75 : {exp_df['major_vhigh_km'].sum():,.1f} km")
    if has_buildings:
        print(
            f"  Buildings >= 0.50   : {int(exp_df['buildings_high_plus'].sum()):,} / "
            f"{int(exp_df['buildings_mapped'].sum()):,} "
            f"(>= 0.75: {int(exp_df['buildings_vhigh'].sum()):,})"
        )

    print("\nSaved public doc outputs:")
    print(f"  - {exp_csv}")
    if not top_roads_df.empty:
        print(f"  - {top_roads_csv}")
    print(f"  - {chart_path}")
    print(f"  - {map_path}")
    print(f"  - {report_path}")


if __name__ == "__main__":
    main()