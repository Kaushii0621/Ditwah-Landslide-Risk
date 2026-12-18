from pathlib import Path
import pandas as pd
import geopandas as gpd
from shapely import STRtree

samples_path = Path("data/processed/day3_samples.csv")
aoi_path = Path("data/processed/day3_aoi_districts.geojson")
shp_matches = sorted(Path("data/raw/accimt_ditwah").rglob("*.shp"))
if not shp_matches:
    raise FileNotFoundError("No .shp file found inside data/raw/accimt_ditwah")

df = pd.read_csv(samples_path)
print(f"Total rows: {len(df)} | Unique sample_id: {df['sample_id'].nunique()}")
print(f"Missing values:\n{df[['district', 'label', 'lon', 'lat', 'utm_x', 'utm_y']].isna().sum().to_string()}")
print(f"\nClass counts:\n{df['label'].value_counts().sort_index().to_string()}")

bal = df.groupby(["district", "label"]).size().unstack(fill_value=0)
unbalanced = bal[bal.get(0, 0) != bal.get(1, 0)]
print(f"\nUnbalanced districts: {len(unbalanced)}")

pts = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["utm_x"], df["utm_y"]),
    crs="EPSG:32644",
)
ls = gpd.read_file(shp_matches[0]).to_crs("EPSG:32644")
aoi = gpd.read_file(aoi_path).to_crs("EPSG:32644")

# 1. Negative buffer check against ALL 4,225 polygons
tree = STRtree(ls.geometry.values)
neg = pts[pts["label"] == 0]
_, neg_dists = tree.query_nearest(neg.geometry.values, return_distance=True, all_matches=False)
print(f"\nMin distance from y=0 to ANY landslide: {neg_dists.min():.2f} m (median: {pd.Series(neg_dists).median():.1f} m)")
print(f"y=0 buffer violations (< 200 m): {(neg_dists < 200).sum()}")

# 2. Positive placement check (must sit inside a mapped landslide polygon)
pos = pts[pts["label"] == 1]
_, pos_dists = tree.query_nearest(pos.geometry.values, return_distance=True, all_matches=False)
print(f"y=1 outside landslide polygon (> 0.01 m): {(pos_dists > 0.01).sum()}")

# 3. AOI boundary containment check
inside_aoi = pts.geometry.within(aoi.union_all())
print(f"Points outside selected AOI districts: {(~inside_aoi).sum()}")

# 4. Day 4 DEM bounding box readout
min_lon, min_lat, max_lon, max_lat = aoi.to_crs("EPSG:4326").total_bounds
print(f"\nDay 4 DEM Bounding Box (+0.05 deg pad):")
print(f"  lon: {min_lon - 0.05:.3f} to {max_lon + 0.05:.3f}")
print(f"  lat: {min_lat - 0.05:.3f} to {max_lat + 0.05:.3f}")