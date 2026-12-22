import argparse
import datetime as dt
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import zipfile

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

AOI_PATH = Path("data/processed/day3_aoi_districts.geojson")

RAIN_DIR = Path("data/raw/rainfall")
LULC_DIR = Path("data/raw/lulc")
OSM_DIR = Path("data/raw/osm")

# Cyclone Ditwah timeline: 14-day antecedent (Nov 12-25) + storm window (Nov 26-30)
RAIN_START = dt.date(2025, 11, 12)
RAIN_END = dt.date(2025, 11, 30)
RAIN_BBOX_PAD_DEG = 0.25
CHIRPS_BASE = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/sat/cogs"

WORLDCOVER_BASE = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
)
OSM_ZIP_URL = "https://download.geofabrik.de/asia/sri-lanka-latest-free.shp.zip"
OSM_KEEP_PREFIXES = (
    "gis_osm_roads_free_1.",
    "gis_osm_waterways_free_1.",
    "gis_osm_water_a_free_1.",
)

USER_AGENT = "DitwahLandslideResearch/1.0 (offline academic study)"


def get_aoi_bounds():
    if not AOI_PATH.exists():
        sys.exit(f"ERROR: AOI file not found: {AOI_PATH}")
    gdf = gpd.read_file(AOI_PATH)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    bounds = tuple(float(x) for x in gdf.total_bounds)  # minx, miny, maxx, maxy
    print(
        f"AOI bounds (EPSG:4326): lon [{bounds[0]:.3f}, {bounds[2]:.3f}], "
        f"lat [{bounds[1]:.3f}, {bounds[3]:.3f}]"
    )
    return bounds


def stream_download(url, dest_path, timeout=60):
    """Stream-download to a .part file and atomically rename on completion."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None
        downloaded = 0
        last_pct = -1

        with open(part_path, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    pct = int(downloaded * 100 / total_bytes)
                    if pct >= last_pct + 10 or pct == 100:
                        print(
                            f"    {pct:3d}% ({downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} MB)",
                            flush=True,
                        )
                        last_pct = pct
                elif downloaded % (10 * 1024 * 1024) < 1024 * 1024:
                    print(f"    {downloaded / 1e6:.1f} MB downloaded...", flush=True)

    part_path.replace(dest_path)


def download_chirps(bounds):
    print("\n[1/3] CHIRPS v3.0 Daily Rainfall (clipped GeoTIFFs via HTTP range requests)")
    RAIN_DIR.mkdir(parents=True, exist_ok=True)
    minx, miny, maxx, maxy = bounds
    b_left = minx - RAIN_BBOX_PAD_DEG
    b_bottom = miny - RAIN_BBOX_PAD_DEG
    b_right = maxx + RAIN_BBOX_PAD_DEG
    b_top = maxy + RAIN_BBOX_PAD_DEG

    dates = []
    cur = RAIN_START
    while cur <= RAIN_END:
        dates.append(cur)
        cur += dt.timedelta(days=1)

    ok_count, skip_count, fail_count = 0, 0, 0
    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".cog",
        "GDAL_HTTP_TIMEOUT": "25",
        "GDAL_HTTP_MAX_RETRY": "1",
        "GDAL_HTTP_USERAGENT": USER_AGENT,
    }

    with rasterio.Env(**env_opts):
        for idx, d in enumerate(dates, start=1):
            out_tif = RAIN_DIR / f"chirps_v3_sat_{d.isoformat()}.tif"
            if out_tif.exists() and out_tif.stat().st_size > 0:
                skip_count += 1
                continue

            url = (
                f"{CHIRPS_BASE}/{d.year}/"
                f"chirps-v3.0.sat.{d.year}.{d.month:02d}.{d.day:02d}.cog"
            )
            try:
                with rasterio.open(f"/vsicurl/{url}") as src:
                    win = from_bounds(b_left, b_bottom, b_right, b_top, src.transform)
                    col_off = max(0, int(np.floor(win.col_off)))
                    row_off = max(0, int(np.floor(win.row_off)))
                    col_end = min(src.width, int(np.ceil(win.col_off + win.width)))
                    row_end = min(src.height, int(np.ceil(win.row_off + win.height)))
                    read_win = Window(
                        col_off, row_off, col_end - col_off, row_end - row_off
                    )
                    arr = src.read(1, window=read_win).astype(np.float32)
                    out_transform = src.window_transform(read_win)
                    nodata = src.nodata if src.nodata is not None else -9999.0

                    profile = src.profile.copy()
                    profile.update(
                        driver="GTiff",
                        height=arr.shape[0],
                        width=arr.shape[1],
                        transform=out_transform,
                        dtype="float32",
                        nodata=nodata,
                        compress="deflate",
                    )
                    with rasterio.open(out_tif, "w", **profile) as dst:
                        dst.write(arr, 1)

                ok_count += 1
                print(f"  [{idx:02d}/{len(dates)}] Saved {out_tif.name}")
                # CHC fair-use: keep requests polite (~1 req/sec).
                time.sleep(1.2)
            except Exception as exc:
                fail_count += 1
                msg = str(exc)
                print(f"  [{idx:02d}/{len(dates)}] FAILED {d.isoformat()}: {msg}")
                if "429" in msg:
                    print("  Rate limit (HTTP 429) detected — stopping CHIRPS requests.")
                    break
                if fail_count >= 2:
                    print(
                        "  Multiple CHIRPS errors — stopping so we don't hammer the server.\n"
                        "  NOTE: CHC announced maintenance around Dec 21–23 & Dec 28–30, 2026.\n"
                        "  You can re-run later with: python src\\day10_download_triggers.py --skip-lulc --skip-osm"
                    )
                    break
                time.sleep(1.2)

    print(
        f"  CHIRPS summary: {ok_count} downloaded, {skip_count} already existed, "
        f"{fail_count} failed (out of {len(dates)} days)."
    )
    return (ok_count + skip_count) == len(dates)


def worldcover_tiles_for_bounds(bounds):
    minx, miny, maxx, maxy = bounds
    lat_start = int(np.floor(miny / 3.0) * 3)
    lat_end = int(np.floor((maxy - 1e-9) / 3.0) * 3)
    lon_start = int(np.floor(minx / 3.0) * 3)
    lon_end = int(np.floor((maxx - 1e-9) / 3.0) * 3)

    tiles = []
    for lat0 in range(lat_start, lat_end + 1, 3):
        for lon0 in range(lon_start, lon_end + 1, 3):
            ns = "N" if lat0 >= 0 else "S"
            ew = "E" if lon0 >= 0 else "W"
            tiles.append(f"{ns}{abs(lat0):02d}{ew}{abs(lon0):03d}")
    return tiles


def download_lulc(bounds):
    print("\n[2/3] ESA WorldCover 10 m (2021 v200) GeoTIFF tiles")
    LULC_DIR.mkdir(parents=True, exist_ok=True)
    tiles = worldcover_tiles_for_bounds(bounds)
    print(f"  Required 3x3° tiles for your 7 districts: {tiles}")

    ok_count, skip_count, fail_count = 0, 0, 0
    for tile in tiles:
        fname = f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
        dest = LULC_DIR / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  Already exists: {fname} ({dest.stat().st_size / 1e6:.1f} MB)")
            skip_count += 1
            continue

        url = f"{WORLDCOVER_BASE}/{fname}"
        print(f"  Downloading {fname}...")
        try:
            stream_download(url, dest, timeout=120)
            ok_count += 1
            print(f"  Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        except Exception as exc:
            fail_count += 1
            part = dest.with_suffix(dest.suffix + ".part")
            if part.exists():
                part.unlink()
            print(f"  FAILED {fname}: {exc}")
            print(f"  Manual browser link: {url}")

    print(
        f"  WorldCover summary: {ok_count} downloaded, {skip_count} already existed, "
        f"{fail_count} failed."
    )
    return (ok_count + skip_count) == len(tiles)


def extract_osm_layers(zip_path):
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            base = Path(member).name
            if base.startswith(OSM_KEEP_PREFIXES):
                out_path = OSM_DIR / base
                with zf.open(member) as src, open(out_path, "wb") as dst:
                    while True:
                        buf = src.read(1024 * 1024)
                        if not buf:
                            break
                        dst.write(buf)
                extracted.append(base)
    return sorted(extracted)


def download_osm():
    print("\n[3/3] OpenStreetMap Sri Lanka (Geofabrik roads & waterways)")
    OSM_DIR.mkdir(parents=True, exist_ok=True)

    roads_shp = OSM_DIR / "gis_osm_roads_free_1.shp"
    rivers_shp = OSM_DIR / "gis_osm_waterways_free_1.shp"
    if roads_shp.exists() and rivers_shp.exists():
        print("  Already extracted: gis_osm_roads_free_1.shp & gis_osm_waterways_free_1.shp")
        return True

    zip_path = OSM_DIR / "sri-lanka-latest-free.shp.zip"
    if not zip_path.exists():
        print(f"  Downloading {zip_path.name} (may be a few hundred MB)...")
        try:
            stream_download(OSM_ZIP_URL, zip_path, timeout=180)
            print(f"  Saved {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
        except Exception as exc:
            part = zip_path.with_suffix(zip_path.suffix + ".part")
            if part.exists():
                part.unlink()
            print(f"  FAILED OSM download: {exc}")
            print(
                "  Manual option: open https://download.geofabrik.de/asia/sri-lanka/ "
                f"in your browser, download '{zip_path.name}', place it inside '{OSM_DIR}', "
                "and re-run this script."
            )
            return False
    else:
        print(f"  Found existing zip: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")

    print("  Extracting roads and waterways shapefiles only...")
    try:
        files = extract_osm_layers(zip_path)
    except zipfile.BadZipFile as exc:
        print(f"  ERROR: Zip file appears corrupt ({exc}). Delete {zip_path} and re-download.")
        return False

    print(f"  Extracted {len(files)} files into {OSM_DIR}:")
    for f in files:
        print(f"    - {f}")
    return roads_shp.exists() and rivers_shp.exists()


def main():
    parser = argparse.ArgumentParser(description="Download Day 10 trigger factor layers")
    parser.add_argument("--skip-chirps", action="store_true")
    parser.add_argument("--skip-lulc", action="store_true")
    parser.add_argument("--skip-osm", action="store_true")
    args = parser.parse_args()

    bounds = get_aoi_bounds()
    results = {}
    if not args.skip_chirps:
        results["CHIRPS v3.0"] = download_chirps(bounds)
    if not args.skip_lulc:
        results["ESA WorldCover"] = download_lulc(bounds)
    if not args.skip_osm:
        results["OSM Roads/Rivers"] = download_osm()

    print("\n=== Day 10 Download Status ===")
    for name, ok in results.items():
        print(f"  {name:20s}: {'READY' if ok else 'INCOMPLETE'}")
    print("\nReminder: Keep data/raw/ local & private (do NOT git add data/).")


if __name__ == "__main__":
    main()