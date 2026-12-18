from pathlib import Path
import geopandas as gpd
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

raw_dir = Path("data/raw")
doc_dir = Path("doc")
doc_dir.mkdir(exist_ok=True)

# 1. List all files inside data/raw/
print("=== Files in data/raw ===")
files = sorted(f for f in raw_dir.rglob("*") if f.is_file() and "__MACOSX" not in f.parts)
for f in files:
    print(f" - {f.relative_to(raw_dir)} ({f.stat().st_size / 1024:.1f} KB)")

# 2. Load district boundary (AOI)
aoi_candidates = [f for f in files if f.name == "sri_lanka_districts.geojson"]
if not aoi_candidates:
    aoi_candidates = [
        f for f in files
        if f.suffix.lower() == ".geojson"
        and any(k in f.name.lower() for k in ("adm2", "district", "lka"))
    ]

aoi = None
aoi_resolved = None
if aoi_candidates:
    aoi_resolved = aoi_candidates[0].resolve()
    aoi = gpd.read_file(aoi_candidates[0]).to_crs("EPSG:4326")
    print(f"\n=== AOI Loaded: {aoi_candidates[0].relative_to(raw_dir)} ===")
    print(f"Polygons: {len(aoi)} | CRS: {aoi.crs} | Columns: {list(aoi.columns)}")

# 3. Inspect vector landslide files (.shp, .geojson, .gpkg, .kml)
vector_exts = {".shp", ".geojson", ".gpkg", ".kml"}
vector_files = [
    f for f in files
    if f.suffix.lower() in vector_exts and f.resolve() != aoi_resolved
]

landslide_gdf = None
for vf in vector_files:
    print(f"\n=== Vector File: {vf.relative_to(raw_dir)} ===")
    gdf = gpd.read_file(vf)
    print(f"Rows: {len(gdf)} | CRS: {gdf.crs}")
    print(f"Geometry types: {gdf.geom_type.value_counts().to_dict()}")
    print(f"Columns: {list(gdf.columns)}")
    print(f"Null: {gdf.geometry.isna().sum()} | Empty: {gdf.geometry.is_empty.sum()} | Invalid: {(~gdf.geometry.is_valid).sum()}")
    print(f"Bounds: {gdf.total_bounds.round(4)}")
    if landslide_gdf is None and len(gdf) > 0:
        landslide_gdf = gdf.copy()

# 4. Report any raster, CSV, or archive files
for rf in [f for f in files if f.suffix.lower() in {".tif", ".tiff"}]:
    with rasterio.open(rf) as src:
        print(f"\n=== Raster File: {rf.relative_to(raw_dir)} ===")
        print(f"Size: {src.width}x{src.height} | Bands: {src.count} | CRS: {src.crs}")

for cf in [f for f in files if f.suffix.lower() == ".csv"]:
    df = pd.read_csv(cf)
    print(f"\n=== CSV File: {cf.relative_to(raw_dir)} ===")
    print(f"Rows: {len(df)} | Columns: {list(df.columns)}")

archives = [f for f in files if f.suffix.lower() in {".zip", ".rar", ".7z", ".kmz"}]
if archives:
    print("\n=== Archives found ===")
    for a in archives:
        print(f" - {a.relative_to(raw_dir)}")

# 5. Plot AOI + landslide overlay preview
if aoi is not None:
    fig, ax = plt.subplots(figsize=(7, 9))
    aoi.plot(ax=ax, color="#eef2f6", edgecolor="#475569", linewidth=0.6)

    if landslide_gdf is not None and landslide_gdf.crs is not None:
        ls_plot = landslide_gdf.to_crs("EPSG:4326")
        ls_plot = ls_plot[~ls_plot.geometry.is_empty & ls_plot.geometry.notna()]
        if ls_plot.geom_type.isin(["Polygon", "MultiPolygon"]).any():
            ls_plot.plot(ax=ax, facecolor="red", edgecolor="red", linewidth=0.5, alpha=0.8)
            # Project to UTM 44N (EPSG:32644) for accurate centroids
            centroids = ls_plot.to_crs("EPSG:32644").geometry.centroid.to_crs("EPSG:4326")
            centroids.plot(ax=ax, color="#dc2626", markersize=6, alpha=0.75, label=f"ACCIMT Landslides (n={len(ls_plot)})")
        else:
            ls_plot.plot(ax=ax, color="#dc2626", markersize=8, alpha=0.75, label=f"ACCIMT Landslides (n={len(ls_plot)})")
        ax.legend(loc="upper right")
        ax.set_title("Day 2 Check: Cyclone Ditwah Landslides over Sri Lanka Districts")
    else:
        ax.set_title("Day 2 Check: Sri Lanka ADM2 Districts (no landslide CRS plotted)")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    out_path = doc_dir / "day2_aoi_preview.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved preview map to {out_path}")