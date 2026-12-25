# Cyclone Ditwah Landslide Risk Assessment (Sri Lanka)

An **offline-first, privacy-focused** machine learning and geospatial decision-support pipeline for mapping landslide susceptibility and Cyclone Ditwah (November 2025) hazard across 7 affected Sri Lankan districts.

## Key Features

- **100% Offline Inference & Visualization:** Once public datasets are downloaded once locally, all feature extraction, spatial cross-validation, GeoTIFF risk mapping, GPS point checking, and the interactive dashboard run locally with zero external network calls.
- **Privacy-Preserving by Design:** Raw rasters, district sample datasets, and trained model binaries stay strictly local inside ignored `data/` and `models/` directories. The dashboard uses `tiles=None` by default and keeps rendered map overlays in memory only.
- **Honest Spatial Validation:** All models are evaluated using **District-level `GroupKFold`** so held-out districts never leak into training folds.
- **Iterative Feature Engineering (6 → 35 Features):** Progressively benchmarks baseline terrain, multi-scale geomorphology, infrastructure/land-cover exposure, and Cyclone Ditwah rainfall triggers.

## Data Sources

| Layer | Dataset | Resolution / Window | Role |
| :--- | :--- | :--- | :--- |
| Terrain | SRTM GL1 DEM | 30 m | Elevation, slope, curvature, TRI, TPI, relief & multi-scale slope stats |
| Rainfall | CHIRPS v3.0 Daily (`sat`) | 0.05° (~5.5 km), Nov 12–30, 2025 | 14-day antecedent (Nov 12–25), 5-day storm (Nov 26–30), peak 1-day rainfall |
| Land Cover | ESA WorldCover 2021 v200 | 10 m | One-hot land-use/land-cover indicators (tree, shrub/grass, crop, built-up, bare, water/wetland) |
| Infrastructure & Water | OpenStreetMap (Geofabrik Sri Lanka GeoPackage) | Vector (`EPSG:32644` distances) | Nearest road, major road, and waterway/water-body distance in meters |

## Feature Generations

1. **Base Terrain (6 features — Days 4–7):** `elevation_m`, `slope_deg`, `aspect_sin`, `aspect_cos`, `curvature`, `local_relief_m`.
2. **Multi-Scale Terrain (23 features — Days 8–9):** Adds micro-terrain (`tri_90m`, `prof_curv`, `plan_curv`) and neighborhood statistics across 150 m, 330 m, and 450 m windows.
3. **Static Susceptibility (32 features — Days 10 & 12):** Adds 3 OSM distance features (`dist_road_m`, `dist_major_road_m`, `dist_water_m`) and 6 ESA WorldCover LULC indicators.
4. **Full Event-Aware Hazard (35 features — Days 10 & 12):** Adds 3 Cyclone Ditwah rainfall triggers (`rain_ante_14d_mm`, `rain_storm_5d_mm`, `rain_peak_1d_mm`).

## Repository Structure

```text
├── src/
│   ├── check_day2_aoi.py               # AOI verification
│   ├── day2_district_summary.py        # District-level sample summary
│   ├── day3_build_samples.py           # Build study sample dataset & AOI GeoJSON
│   ├── day3_verify_samples.py          # Verify spatial alignment & labels
│   ├── day4_extract_terrain.py         # Extract 6 base SRTM terrain features
│   ├── day5_terrain_eda.py             # Exploratory terrain analysis
│   ├── day6_baseline_model.py          # Baseline Random Forest & spatial CV
│   ├── day7_generate_risk_map.py       # Baseline susceptibility GeoTIFF map
│   ├── day8_multiscale_ensemble.py     # Engineer 17 multi-scale terrain features
│   ├── day8_upgrade_model.py           # Train & evaluate 23-feature ensemble
│   ├── day9_upgraded_risk_map.py       # Upgraded terrain GeoTIFF risk map & diffs
│   ├── day10_download_triggers.py      # One-time download (CHIRPS, WorldCover, OSM)
│   ├── day10_extract_and_train.py      # Extract trigger layers & ablation spatial CV
│   ├── day11_dashboard.py              # Offline Streamlit + Folium dashboard & Point Checker
│   └── day12_trigger_risk_map.py       # Static (32) & Full (35) GeoTIFF risk maps
├── doc/                                # Public evaluation tables (CSV) & plots (PNG)
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── data/                               # Local only (gitignored)
└── models/                             # Local only (gitignored)