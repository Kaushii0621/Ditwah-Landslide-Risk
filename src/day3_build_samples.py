from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely import STRtree, contains_xy, points
import matplotlib.pyplot as plt

# === Day 3 settings ===
MIN_LANDSLIDES = 20       # Keeps core affected districts (>= 20 polygons)
MANUAL_DISTRICTS = []     # Optional override, e.g. ["Badulla District", "Kandy District"]
BUFFER_M = 200            # Min distance (meters) from ANY landslide polygon for y=0 points
NEG_PER_POS = 1           # 1:1 balanced classes per district
RANDOM_SEED = 42          # Fixed seed for reproducible sampling

# === Paths ===
aoi_path = Path("data/raw/sri_lanka_districts.geojson")
summary_path = Path("data/processed/ditwah_district_summary.csv")
out_data = Path("data/processed")
out_doc = Path("doc")
out_data.mkdir(parents=True, exist_ok=True)
out_doc.mkdir(parents=True, exist_ok=True)

shp_matches = sorted(Path("data/raw/accimt_ditwah").rglob("*.shp"))
if not shp_matches:
    raise FileNotFoundError("No .shp file found inside data/raw/accimt_ditwah")
ls_path = shp_matches[0]

# 1. Pick AOI districts from the Day 2 summary
summary = pd.read_csv(summary_path)
if MANUAL_DISTRICTS:
    selected_districts = MANUAL_DISTRICTS
else:
    valid = summary[summary["district"] != "Unmatched (boundary edge)"]
    selected_districts = valid.loc[
        valid["landslide_count"] >= MIN_LANDSLIDES, "district"
    ].tolist()

if not selected_districts:
    raise ValueError("No districts selected — lower MIN_LANDSLIDES or check MANUAL_DISTRICTS.")

print(f"Selected AOI districts ({len(selected_districts)}): {selected_districts}")

# 2. Load district polygons & ALL landslides in UTM Zone 44N (meters)
aoi_all = gpd.read_file(aoi_path).to_crs("EPSG:32644")
missing_names = [d for d in selected_districts if d not in set(aoi_all["shapeName"])]
if missing_names:
    raise ValueError(f"District names not found in AOI shapeName: {missing_names}")

aoi = aoi_all[aoi_all["shapeName"].isin(selected_districts)].copy()
ls_all = gpd.read_file(ls_path).to_crs("EPSG:32644").reset_index(drop=True)
ls_all["area_ha"] = ls_all.geometry.area / 10_000

# Spatial index over ALL 4,225 polygons so border negatives stay clear too
ls_tree = STRtree(ls_all.geometry.values)

# 3. Positive samples (y = 1) using representative_point() strictly inside each polygon
pos_pts = gpd.GeoDataFrame(
    ls_all[["Id", "area_ha"]].copy(),
    geometry=ls_all.geometry.representative_point(),
    crs="EPSG:32644",
)
pos_in_aoi = gpd.sjoin(
    pos_pts,
    aoi[["shapeName", "geometry"]],
    how="inner",
    predicate="within",
).drop(columns=["index_right"]).rename(columns={"shapeName": "district"})
pos_in_aoi = pos_in_aoi[~pos_in_aoi.index.duplicated(keep="first")].copy()

pos_in_aoi["label"] = 1
pos_in_aoi["sample_type"] = "positive_accimt"
print(f"Positive samples (y=1) inside AOI: {len(pos_in_aoi)}")

# 4. Negative samples (y = 0) matched per district outside the 200 m buffer
rng = np.random.default_rng(RANDOM_SEED)
neg_rows = []
neg_id = 1

for _, dist_row in aoi.sort_values("shapeName").iterrows():
    dist_name = dist_row["shapeName"]
    dist_geom = dist_row.geometry
    n_pos = int((pos_in_aoi["district"] == dist_name).sum())
    n_target = n_pos * NEG_PER_POS
    if n_target == 0:
        continue

    minx, miny, maxx, maxy = dist_geom.bounds
    batch_size = max(n_target * 8, 2000)
    collected = []

    for _ in range(40):
        need = n_target - len(collected)
        if need <= 0:
            break
        xs = rng.uniform(minx, maxx, size=batch_size)
        ys = rng.uniform(miny, maxy, size=batch_size)
        inside = contains_xy(dist_geom, xs, ys)
        if not inside.any():
            continue

        cand = points(xs[inside], ys[inside])
        near_idx, _ = ls_tree.query(cand, predicate="dwithin", distance=BUFFER_M)
        far_mask = np.ones(len(cand), dtype=bool)
        far_mask[near_idx] = False
        kept = cand[far_mask]

        for pt in kept[:need]:
            collected.append(pt)

    if len(collected) < n_target:
        print(f"[!] {dist_name}: collected {len(collected)}/{n_target} negative points.")

    for pt in collected:
        neg_rows.append({
            "Id": -neg_id,
            "area_ha": 0.0,
            "district": dist_name,
            "label": 0,
            "sample_type": f"negative_buf{BUFFER_M}m",
            "geometry": pt,
        })
        neg_id += 1

neg_gdf = gpd.GeoDataFrame(neg_rows, crs="EPSG:32644")
print(f"Negative samples (y=0) generated: {len(neg_gdf)}")

# 5. Combine, save UTM/WGS84 coordinates, and export
samples_utm = gpd.GeoDataFrame(
    pd.concat([pos_in_aoi, neg_gdf], ignore_index=True),
    geometry="geometry",
    crs="EPSG:32644",
)
samples_wgs84 = samples_utm.to_crs("EPSG:4326")

export_df = pd.DataFrame({
    "sample_id": np.arange(1, len(samples_utm) + 1),
    "source_id": samples_utm["Id"],
    "district": samples_utm["district"],
    "label": samples_utm["label"],
    "sample_type": samples_utm["sample_type"],
    "area_ha": samples_utm["area_ha"].round(4),
    "lon": samples_wgs84.geometry.x.round(6),
    "lat": samples_wgs84.geometry.y.round(6),
    "utm_x": samples_utm.geometry.x.round(2),
    "utm_y": samples_utm.geometry.y.round(2),
})
export_df.to_csv(out_data / "day3_samples.csv", index=False)

# Save selected AOI polygons + print bounding box for Day 4 DEM download
aoi_wgs84 = aoi[["shapeName", "geometry"]].to_crs("EPSG:4326")
aoi_wgs84.to_file(out_data / "day3_aoi_districts.geojson", driver="GeoJSON")
min_lon, min_lat, max_lon, max_lat = aoi_wgs84.total_bounds
print("\nAOI Bounding Box (for Day 4 DEM download):")
print(f"  lon: {min_lon - 0.05:.3f} to {max_lon + 0.05:.3f}")
print(f"  lat: {min_lat - 0.05:.3f} to {max_lat + 0.05:.3f}")

# 6. Per-district balance check
balance = (
    export_df.groupby(["district", "label"])
    .size()
    .unstack(fill_value=0)
    .rename(columns={0: "neg_y0", 1: "pos_y1"})
)
balance["total"] = balance["neg_y0"] + balance["pos_y1"]
print("\n=== Per-District Sample Balance ===")
print(balance.sort_values("total", ascending=False).to_string())

# 7. Save verification map
fig, ax = plt.subplots(figsize=(8, 8))
aoi_all.to_crs("EPSG:4326").plot(ax=ax, color="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.5)
aoi_wgs84.plot(ax=ax, color="#e2e8f0", edgecolor="#334155", linewidth=0.9)

neg_plot = samples_wgs84[samples_wgs84["label"] == 0]
pos_plot = samples_wgs84[samples_wgs84["label"] == 1]
neg_plot.plot(ax=ax, color="#2563eb", markersize=4, alpha=0.55, label=f"Non-landslide y=0 (n={len(neg_plot)})")
pos_plot.plot(ax=ax, color="#dc2626", markersize=5, alpha=0.75, label=f"Landslide y=1 (n={len(pos_plot)})")

ax.set_xlim(min_lon - 0.12, max_lon + 0.12)
ax.set_ylim(min_lat - 0.12, max_lat + 0.12)
ax.set_title(f"Day 3 Samples: AOI + {BUFFER_M} m Exclusion Buffer")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.legend(loc="upper right")
plt.tight_layout()

fig_path = out_doc / "day3_samples_preview.png"
plt.savefig(fig_path, dpi=150)
print("\nSaved samples -> data/processed/day3_samples.csv")
print("Saved AOI -> data/processed/day3_aoi_districts.geojson")
print(f"Saved preview map -> {fig_path}")