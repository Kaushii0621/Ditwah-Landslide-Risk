from pathlib import Path
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt

aoi_path = Path("data/raw/sri_lanka_districts.geojson")
shp_matches = sorted(Path("data/raw/accimt_ditwah").rglob("*.shp"))
if not shp_matches:
    raise FileNotFoundError("No .shp file found inside data/raw/accimt_ditwah")
print("Found .shp files:", [str(p) for p in shp_matches])
ls_path = shp_matches[0]
print(f"Using landslide file: {ls_path}")

out_data = Path("data/processed")
out_data.mkdir(parents=True, exist_ok=True)
out_doc = Path("doc")
out_doc.mkdir(parents=True, exist_ok=True)

# 1. Load and project to UTM Zone 44N (EPSG:32644) for accurate metric area & centroids
aoi = gpd.read_file(aoi_path).to_crs("EPSG:32644")
ls = gpd.read_file(ls_path).to_crs("EPSG:32644")

ls["area_m2"] = ls.geometry.area
ls["area_ha"] = ls["area_m2"] / 10_000

print(f"Total landslide polygons: {len(ls)} (unique Id values: {ls['Id'].nunique()})")
print(f"Total mapped area: {ls['area_m2'].sum() / 1_000_000:.2f} km2 ({ls['area_ha'].sum():.1f} ha)")
print(f"Polygon size (ha) -> min: {ls['area_ha'].min():.4f} | median: {ls['area_ha'].median():.4f} | max: {ls['area_ha'].max():.2f}")

# 2. Match each landslide centroid to one district (avoids double-counting border overlaps)
centroids = gpd.GeoDataFrame(
    ls[["Id", "area_m2", "area_ha"]].copy(),
    geometry=ls.geometry.centroid,
    crs="EPSG:32644",
)
joined = gpd.sjoin(
    centroids,
    aoi[["shapeName", "geometry"]],
    how="left",
    predicate="within",
).drop(columns=["index_right"])

joined["district"] = joined["shapeName"].fillna("Unmatched (boundary edge)")
unmatched = (joined["shapeName"].isna()).sum()
print(f"Unmatched centroids (outside simplified ADM2): {unmatched}")

# 3. Aggregate counts & area by district
summary = (
    joined.groupby("district", as_index=False)
    .agg(
        landslide_count=("Id", "count"),
        total_area_ha=("area_ha", "sum"),
        median_area_ha=("area_ha", "median"),
    )
    .sort_values("landslide_count", ascending=False)
    .reset_index(drop=True)
)
summary["total_area_ha"] = summary["total_area_ha"].round(2)
summary["median_area_ha"] = summary["median_area_ha"].round(4)

print("\n=== Landslides by District ===")
print(summary.to_string(index=False))

# Save aggregated district table (safe summary) and local centroid points (keep out of Git)
summary.to_csv(out_data / "ditwah_district_summary.csv", index=False)
pts_wgs84 = joined.to_crs("EPSG:4326")
pts_export = pd.DataFrame({
    "id": pts_wgs84["Id"],
    "district": pts_wgs84["district"],
    "lon": pts_wgs84.geometry.x.round(6),
    "lat": pts_wgs84.geometry.y.round(6),
    "area_m2": pts_wgs84["area_m2"].round(2),
    "area_ha": pts_wgs84["area_ha"].round(4),
})
pts_export.to_csv(out_data / "ditwah_landslide_centroids.csv", index=False)

# 4. Two-panel visual: Choropleth map + bar chart
aoi_plot = aoi.to_crs("EPSG:4326").merge(
    summary.rename(columns={"district": "shapeName"}),
    on="shapeName",
    how="left",
)
aoi_plot["landslide_count"] = aoi_plot["landslide_count"].fillna(0)

top = summary[summary["district"] != "Unmatched (boundary edge)"].head(12).sort_values("landslide_count")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.1, 1]})
aoi_plot.plot(
    column="landslide_count",
    ax=ax1,
    cmap="OrRd",
    edgecolor="#475569",
    linewidth=0.5,
    legend=True,
    legend_kwds={"label": "Mapped Landslides (count)", "shrink": 0.75},
)
ax1.set_title("Cyclone Ditwah Landslides by District")
ax1.set_xlabel("Longitude")
ax1.set_ylabel("Latitude")

ax2.barh(top["district"], top["landslide_count"], color="#dc2626", alpha=0.85)
ax2.set_title("Top Affected Districts (Polygon Count)")
ax2.set_xlabel("Number of Mapped Polygons")
ax2.grid(axis="x", linestyle="--", alpha=0.4)

plt.tight_layout()
fig_path = out_doc / "day2_district_summary.png"
plt.savefig(fig_path, dpi=150)
print(f"\nSaved summary table -> data/processed/ditwah_district_summary.csv")
print(f"Saved local centroids -> data/processed/ditwah_landslide_centroids.csv")
print(f"Saved chart -> {fig_path}")