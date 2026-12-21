from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from rasterio.windows import Window
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

INPUT_PATH = Path("data/processed/day4_terrain_features.csv")
DEM_PATH = Path("data/raw/dem/srtm_gl1_ditwah_30m.tif")
OUT_FEATURES_CSV = Path("data/processed/day8_multiscale_features.csv")
MODEL_PATH = Path("models/day8_best_upgraded_model.joblib")
DOC_DIR = Path("doc")

# Keep lon/lat and raw aspect_deg out so models learn terrain physics, not GPS positions.
BASE_FEATURES = [
    "elevation_m",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "curvature",
    "local_relief_m",
]

NEW_FEATURES = [
    "tri_90m",
    "prof_curv",
    "plan_curv",
    "tpi_150m",
    "tpi_330m",
    "tpi_450m",
    "relief_150m",
    "relief_330m",
    "relief_450m",
    "elev_std_330m",
    "elev_pct_rank_450m",
    "slope_mean_150m",
    "slope_std_150m",
    "slope_max_150m",
    "slope_mean_330m",
    "slope_std_330m",
    "slope_diff_30_330",
]

ALL_FEATURES = BASE_FEATURES + NEW_FEATURES

LABEL_CANDIDATES = ("label", "target", "landslide", "is_landslide", "class", "y")
DISTRICT_CANDIDATES = ("district", "adm2", "shapename", "district_name", "region")
LON_CANDIDATES = ("lon", "longitude", "lng", "x")
LAT_CANDIDATES = ("lat", "latitude", "y")

HALF = 7  # 15 x 15 native 30 m pixels (~450 m x 450 m neighborhood)
PATCH = 2 * HALF + 1
RAM_LIMIT_BYTES = 400 * 1024 * 1024


def find_col(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def meters_per_degree(lat_deg):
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


def safe_elev_stats(sub, zc):
    vals = sub[np.isfinite(sub)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    return float(zc - vals.mean()), float(vals.max() - vals.min()), float(vals.std())


def safe_slope_stats(sub):
    vals = sub[np.isfinite(sub)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    return float(vals.mean()), float(vals.std()), float(vals.max())


def compute_patch_features(patch, dx, dy):
    zc = patch[HALF, HALF]
    if not np.isfinite(zc):
        return {k: np.nan for k in NEW_FEATURES}

    # 3x3 micro-terrain: TRI, profile curvature, plan/tangent curvature
    p3 = patch[HALF - 1 : HALF + 2, HALF - 1 : HALF + 2]
    if np.isfinite(p3).all():
        tri_90m = float(np.sqrt(np.sum((p3 - zc) ** 2)))
        z1, z2, z3 = p3[0, 0], p3[0, 1], p3[0, 2]
        z4, z5, z6 = p3[1, 0], p3[1, 1], p3[1, 2]
        z7, z8, z9 = p3[2, 0], p3[2, 1], p3[2, 2]

        p = (z6 - z4) / (2.0 * dx)
        q = (z2 - z8) / (2.0 * dy)
        r_xx = (z4 - 2.0 * z5 + z6) / (dx * dx)
        t_yy = (z2 - 2.0 * z5 + z8) / (dy * dy)
        s_xy = (z3 - z1 - z9 + z7) / (4.0 * dx * dy)
        p2q2 = p * p + q * q

        if p2q2 >= 1e-4:  # avoid division blow-ups on nearly flat (<0.57 deg) ground
            prof_curv = float(
                np.clip(
                    (r_xx * p * p + 2.0 * s_xy * p * q + t_yy * q * q)
                    / (p2q2 * ((1.0 + p2q2) ** 1.5)),
                    -0.2,
                    0.2,
                )
            )
            plan_curv = float(
                np.clip(
                    (r_xx * q * q - 2.0 * s_xy * p * q + t_yy * p * p)
                    / (p2q2 * np.sqrt(1.0 + p2q2)),
                    -0.2,
                    0.2,
                )
            )
        else:
            prof_curv = 0.0
            plan_curv = 0.0
    else:
        tri_90m = np.nan
        prof_curv = np.nan
        plan_curv = np.nan

    # Multi-scale elevation windows: 5x5 (~150 m), 11x11 (~330 m), 15x15 (~450 m)
    tpi_150, relief_150, _ = safe_elev_stats(patch[5:10, 5:10], zc)
    tpi_330, relief_330, std_330 = safe_elev_stats(patch[2:13, 2:13], zc)
    tpi_450, relief_450, _ = safe_elev_stats(patch, zc)

    vals15 = patch[np.isfinite(patch)]
    elev_pct_450 = float(np.mean(vals15 <= zc)) if vals15.size > 0 else np.nan

    # Multi-scale Horn slope grid (13x13, centered at [6, 6])
    z1g, z2g, z3g = patch[:-2, :-2], patch[:-2, 1:-1], patch[:-2, 2:]
    z4g, z6g = patch[1:-1, :-2], patch[1:-1, 2:]
    z7g, z8g, z9g = patch[2:, :-2], patch[2:, 1:-1], patch[2:, 2:]
    dzdx = ((z3g + 2.0 * z6g + z9g) - (z1g + 2.0 * z4g + z7g)) / (8.0 * dx)
    dzdy = ((z1g + 2.0 * z2g + z3g) - (z7g + 2.0 * z8g + z9g)) / (8.0 * dy)
    slope_grid = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))

    s_mean_150, s_std_150, s_max_150 = safe_slope_stats(slope_grid[5:8, 5:8])
    s_mean_330, s_std_330, _ = safe_slope_stats(slope_grid[2:11, 2:11])
    s_center = slope_grid[6, 6]
    if np.isfinite(s_center) and np.isfinite(s_mean_330):
        slope_diff_30_330 = float(s_center - s_mean_330)
    else:
        slope_diff_30_330 = np.nan

    return {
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


def extract_multiscale_features(dem_path, lons, lats):
    print(f"Extracting {len(NEW_FEATURES)} multi-scale features from {dem_path}...")
    n = len(lons)
    rows_out = []

    with rasterio.open(dem_path) as src:
        if src.crs is None or src.crs.to_epsg() != 4326:
            sys.exit(f"ERROR: Expected DEM in EPSG:4326, got {src.crs}")

        res_lon = abs(src.transform.a)
        res_lat = abs(src.transform.e)
        rows, cols = rowcol(src.transform, lons, lats)
        rows = np.asarray(rows, dtype=int)
        cols = np.asarray(cols, dtype=int)

        m_lat_all, m_lon_all = meters_per_degree(lats)
        dx_all = res_lon * m_lon_all
        dy_all = res_lat * m_lat_all

        total_bytes = src.width * src.height * 4
        if total_bytes <= RAM_LIMIT_BYTES:
            print(f"  Loading DEM into RAM ({total_bytes / 1e6:.1f} MB) for fast extraction...")
            band = np.ma.filled(src.read(1, masked=True).astype(np.float32), np.nan)
            src_h, src_w = band.shape
            for i in range(n):
                r, c = int(rows[i]), int(cols[i])
                patch = np.full((PATCH, PATCH), np.nan, dtype=np.float64)
                r0, r1 = r - HALF, r + HALF + 1
                c0, c1 = c - HALF, c + HALF + 1
                sr0, sr1 = max(0, r0), min(src_h, r1)
                sc0, sc1 = max(0, c0), min(src_w, c1)
                if sr1 > sr0 and sc1 > sc0:
                    patch[sr0 - r0 : sr1 - r0, sc0 - c0 : sc1 - c0] = band[sr0:sr1, sc0:sc1]
                rows_out.append(compute_patch_features(patch, dx_all[i], dy_all[i]))
        else:
            print("  DEM is large; using boundless windowed reads...")
            for i in range(n):
                r, c = int(rows[i]), int(cols[i])
                arr = src.read(
                    1,
                    window=Window(c - HALF, r - HALF, PATCH, PATCH),
                    boundless=True,
                    masked=True,
                )
                patch = np.ma.filled(arr.astype(np.float64), np.nan)
                rows_out.append(compute_patch_features(patch, dx_all[i], dy_all[i]))
                if (i + 1) % 2000 == 0:
                    print(f"  Processed {i + 1}/{n} points...")

    return pd.DataFrame(rows_out)


def build_spatial_groups(df, lon_col, lat_col):
    dist_col = find_col(df.columns, DISTRICT_CANDIDATES)
    if dist_col is not None and df[dist_col].isna().sum() == 0:
        groups = df[dist_col].astype(str).str.strip().to_numpy()
        n_groups = len(np.unique(groups))
        if n_groups >= 3:
            n_splits = min(7, n_groups)
            return groups, n_splits, f"District GroupKFold (k={n_splits})", dist_col

    bx = np.floor(df[lon_col].to_numpy(dtype=float) / 0.15).astype(int)
    by = np.floor(df[lat_col].to_numpy(dtype=float) / 0.15).astype(int)
    groups = np.array([f"{x}_{y}" for x, y in zip(bx, by)])
    n_splits = min(5, len(np.unique(groups)))
    return groups, n_splits, f"Spatial Block CV 0.15 deg (k={n_splits})", None


def make_specs():
    def rf_base():
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1
        )

    def rf_up():
        return RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=4,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        )

    def et_up():
        return ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            max_features=0.6,
            random_state=42,
            n_jobs=-1,
        )

    def hgb_up():
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=42,
        )

    def xgb_up():
        return XGBClassifier(
            n_estimators=350,
            learning_rate=0.04,
            max_depth=5,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.5,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )

    specs = [
        ("Day 6 Baseline RF (6 feats)", BASE_FEATURES, rf_base),
        ("Upgraded RF (23 feats)", ALL_FEATURES, rf_up),
        ("Extra Trees (23 feats)", ALL_FEATURES, et_up),
        ("HistGradientBoosting (23 feats)", ALL_FEATURES, hgb_up),
    ]
    ens_members = [("rf", rf_up), ("et", et_up), ("hgb", hgb_up)]

    if HAS_XGB:
        specs.append(("XGBoost (23 feats)", ALL_FEATURES, xgb_up))
        ens_members.append(("xgb", xgb_up))

    def ensemble_up():
        return VotingClassifier(
            estimators=[(name, fn()) for name, fn in ens_members],
            voting="soft",
        )

    specs.append(("Soft Ensemble (23 feats)", ALL_FEATURES, ensemble_up))
    return specs


def evaluate_spatial(factory, X, y, splitter, groups, compute_perm=False):
    oof_prob = np.zeros(len(y), dtype=float)
    fold_aucs = []
    perm_rows = []

    for tr_idx, va_idx in splitter.split(X, y, groups):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        model = factory()
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_va)[:, 1]
        oof_prob[va_idx] = prob

        if len(np.unique(y_va)) == 2:
            fold_aucs.append(roc_auc_score(y_va, prob))
            if compute_perm:
                pi = permutation_importance(
                    model,
                    X_va,
                    y_va,
                    scoring="roc_auc",
                    n_repeats=5,
                    random_state=42,
                    n_jobs=1,
                )
                perm_rows.append(pi.importances_mean)

    oof_pred = (oof_prob >= 0.5).astype(int)
    return {
        "oof_roc_auc": float(roc_auc_score(y, oof_prob)),
        "oof_pr_auc": float(average_precision_score(y, oof_prob)),
        "oof_brier": float(brier_score_loss(y, oof_prob)),
        "oof_f1": float(f1_score(y, oof_pred, zero_division=0)),
        "oof_precision": float(precision_score(y, oof_pred, zero_division=0)),
        "oof_recall": float(recall_score(y, oof_pred, zero_division=0)),
        "oof_accuracy": float(accuracy_score(y, oof_pred)),
        "fold_auc_mean": float(np.mean(fold_aucs)) if fold_aucs else np.nan,
        "fold_auc_std": float(np.std(fold_aucs)) if fold_aucs else np.nan,
        "oof_prob": oof_prob,
        "perm_matrix": np.vstack(perm_rows) if perm_rows else None,
    }


def main():
    for path in (INPUT_PATH, DEM_PATH):
        if not path.exists():
            sys.exit(f"ERROR: Required file not found: {path}")

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    label_col = find_col(df.columns, LABEL_CANDIDATES)
    lon_col = find_col(df.columns, LON_CANDIDATES)
    lat_col = find_col(df.columns, LAT_CANDIDATES)
    if label_col is None or lon_col is None or lat_col is None:
        sys.exit(f"ERROR: Could not detect label/lon/lat columns. Found: {list(df.columns)}")

    missing_base = [c for c in BASE_FEATURES if c not in df.columns]
    if missing_base:
        sys.exit(f"ERROR: Missing base Day 4 columns: {missing_base}")

    lons = pd.to_numeric(df[lon_col], errors="coerce").to_numpy(dtype=float)
    lats = pd.to_numeric(df[lat_col], errors="coerce").to_numpy(dtype=float)

    new_feat_df = extract_multiscale_features(DEM_PATH, lons, lats)
    merged = pd.concat([df.reset_index(drop=True), new_feat_df], axis=1)
    merged.to_csv(OUT_FEATURES_CSV, index=False)
    print(f"Saved private feature table -> {OUT_FEATURES_CSV} ({merged.shape[0]} rows, {merged.shape[1]} cols)")

    # Clean rows across ALL_FEATURES so Day 6 baseline and upgraded models share identical folds.
    clean_df = merged.copy()
    for col in ALL_FEATURES + [label_col]:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    clean_df = clean_df.dropna(subset=ALL_FEATURES + [label_col]).reset_index(drop=True)
    dropped = len(merged) - len(clean_df)
    print(f"Clean rows for fair benchmark: {len(clean_df)} (dropped {dropped} edge/NaN rows)")

    y = clean_df[label_col].astype(int).to_numpy()
    groups, n_splits, split_name, dist_col = build_spatial_groups(clean_df, lon_col, lat_col)
    splitter = GroupKFold(n_splits=n_splits)
    print(f"Validation scheme: {split_name} | XGBoost available: {HAS_XGB}")

    specs = make_specs()
    results = {}
    metric_rows = []
    baseline_auc = None

    print(f"\n=== Spatial CV Comparison ({split_name}) ===")
    for name, feat_cols, factory in specs:
        res = evaluate_spatial(factory, clean_df[feat_cols].astype(float), y, splitter, groups)
        results[name] = (feat_cols, factory, res)
        if baseline_auc is None:
            baseline_auc = res["oof_roc_auc"]
        gain = res["oof_roc_auc"] - baseline_auc

        print(
            f"{name:32s} | AUC: {res['oof_roc_auc']:.4f} ({gain:+.4f}) "
            f"| PR-AUC: {res['oof_pr_auc']:.4f} | Brier: {res['oof_brier']:.4f} "
            f"| F1@0.50: {res['oof_f1']:.4f} | Rec: {res['oof_recall']:.4f}"
        )
        metric_rows.append(
            {
                "model": name,
                "n_features": len(feat_cols),
                "split_scheme": split_name,
                "oof_roc_auc": round(res["oof_roc_auc"], 4),
                "auc_gain_vs_day6": round(gain, 4),
                "oof_pr_auc": round(res["oof_pr_auc"], 4),
                "oof_brier": round(res["oof_brier"], 4),
                "oof_f1_05": round(res["oof_f1"], 4),
                "oof_precision_05": round(res["oof_precision"], 4),
                "oof_recall_05": round(res["oof_recall"], 4),
                "oof_accuracy_05": round(res["oof_accuracy"], 4),
                "fold_auc_mean": round(res["fold_auc_mean"], 4),
                "fold_auc_std": round(res["fold_auc_std"], 4),
            }
        )

    metrics_path = DOC_DIR / "day8_model_comparison.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)

    # Select winner strictly on honest Spatial CV OOF ROC-AUC
    best_name = max(results.keys(), key=lambda m: results[m][2]["oof_roc_auc"])
    best_feats, best_factory, best_res = results[best_name]
    print(
        f"\nWinner: {best_name} | AUC = {best_res['oof_roc_auc']:.4f} "
        f"({best_res['oof_roc_auc'] - baseline_auc:+.4f} vs Day 6 baseline)"
    )

    # Optimal F1 threshold on honest out-of-fold probabilities
    thresholds = np.linspace(0.25, 0.75, 101)
    f1_curve = [f1_score(y, (best_res["oof_prob"] >= t).astype(int), zero_division=0) for t in thresholds]
    best_idx = int(np.argmax(f1_curve))
    best_thr = float(thresholds[best_idx])
    best_thr_f1 = float(f1_curve[best_idx])
    print(f"Optimal OOF F1 threshold: {best_thr:.2f} -> F1 = {best_thr_f1:.4f} (vs {best_res['oof_f1']:.4f} at 0.50)")

    # Per-district AUC comparison (Day 6 Baseline vs Winner)
    base_name = specs[0][0]
    base_prob = results[base_name][2]["oof_prob"]
    if dist_col is not None:
        dist_rows = []
        for d in sorted(clean_df[dist_col].astype(str).str.strip().unique()):
            mask = clean_df[dist_col].astype(str).str.strip().to_numpy() == d
            yd = y[mask]
            if len(np.unique(yd)) < 2:
                continue
            auc_b = roc_auc_score(yd, base_prob[mask])
            auc_w = roc_auc_score(yd, best_res["oof_prob"][mask])
            dist_rows.append(
                {
                    "district": d,
                    "n_samples": int(mask.sum()),
                    "day6_baseline_auc": round(float(auc_b), 4),
                    "upgraded_auc": round(float(auc_w), 4),
                    "auc_gain": round(float(auc_w - auc_b), 4),
                }
            )
        if dist_rows:
            dist_df = pd.DataFrame(dist_rows).sort_values("auc_gain", ascending=False)
            dist_csv = DOC_DIR / "day8_district_auc.csv"
            dist_df.to_csv(dist_csv, index=False)
            print("\nPer-District Spatial AUC (Day 6 Baseline vs Upgraded Winner):")
            print(dist_df.to_string(index=False))

    # Permutation importance for the winning model
    print(f"\nComputing spatial permutation importance for {best_name}...")
    perm_res = evaluate_spatial(
        best_factory, clean_df[best_feats].astype(float), y, splitter, groups, compute_perm=True
    )

    # Fit final upgraded model on all clean rows
    final_model = best_factory()
    final_model.fit(clean_df[best_feats].astype(float), y)
    joblib.dump(
        {
            "model": final_model,
            "model_name": best_name,
            "features": best_feats,
            "base_features": BASE_FEATURES,
            "new_features": NEW_FEATURES,
            "split_scheme": split_name,
            "spatial_oof_auc": best_res["oof_roc_auc"],
            "spatial_oof_pr_auc": best_res["oof_pr_auc"],
            "spatial_oof_brier": best_res["oof_brier"],
            "spatial_oof_f1_05": best_res["oof_f1"],
            "best_threshold": best_thr,
            "best_threshold_f1": best_thr_f1,
        },
        MODEL_PATH,
    )

    # ---------- Chart 1: ROC Curves Comparison ----------
    palette = ["#7F8C8D", "#2E86AB", "#2A9D8F", "#E9C46A", "#9B59B6", "#D1495B"]
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for (name, _, res_item), color in zip(
        [(n, f, r) for n, (f, _, r) in results.items()], palette
    ):
        fpr, tpr, _ = roc_curve(y, res_item["oof_prob"])
        lw = 2.6 if name == best_name else (2.0 if name == base_name else 1.5)
        ls = "--" if name == base_name else "-"
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=lw,
            linestyle=ls,
            label=f"{name} (AUC = {res_item['oof_roc_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#BBBBBB", linestyle=":", linewidth=1.2, label="Random guess (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        f"Day 8: Baseline vs Upgraded Models ({split_name})",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    roc_path = DOC_DIR / "day8_upgrade_roc_comparison.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 2: Top 15 Permutation Importances ----------
    imp_path = DOC_DIR / "day8_feature_importance.png"
    if perm_res["perm_matrix"] is not None:
        means = perm_res["perm_matrix"].mean(axis=0)
        stds = perm_res["perm_matrix"].std(axis=0)
        order = np.argsort(means)[-15:]  # top 15 features
        top_names = [best_feats[i] for i in order]
        colors = ["#D1495B" if fn in NEW_FEATURES else "#2E86AB" for fn in top_names]

        fig, ax = plt.subplots(figsize=(8.6, 6.2))
        ax.barh(top_names, means[order], xerr=stds[order], color=colors, alpha=0.85, capsize=3)
        ax.axvline(0, color="#333333", linewidth=1.0)
        ax.set_xlabel("Mean drop in ROC-AUC when shuffled")
        ax.set_title(
            f"Day 8: Top Terrain Features ({best_name})\nRed = new multi-scale DEM features | Blue = original Day 4 features",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(imp_path, dpi=150)
        plt.close(fig)

    # ---------- Chart 3: Calibration Curve & F1 vs Threshold ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for lbl, probs, color, ls in [
        ("Day 6 Baseline RF", base_prob, "#7F8C8D", "--"),
        (best_name, best_res["oof_prob"], "#D1495B", "-"),
    ]:
        frac_pos, mean_pred = calibration_curve(y, probs, n_bins=10, strategy="uniform")
        ax1.plot(mean_pred, frac_pos, marker="o", color=color, linestyle=ls, label=lbl)
    ax1.plot([0, 1], [0, 1], color="#AAAAAA", linestyle=":", label="Perfect calibration")
    ax1.set_xlabel("Mean predicted probability")
    ax1.set_ylabel("Observed landslide fraction")
    ax1.set_title("Probability Calibration", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(alpha=0.3, linestyle="--")

    ax2.plot(thresholds, f1_curve, color="#2E86AB", linewidth=2.2, label="OOF F1 score")
    ax2.axvline(0.50, color="#7F8C8D", linestyle="--", label=f"Default 0.50 (F1={best_res['oof_f1']:.3f})")
    ax2.axvline(best_thr, color="#D1495B", linestyle="-", label=f"Best {best_thr:.2f} (F1={best_thr_f1:.3f})")
    ax2.set_xlabel("Classification probability threshold")
    ax2.set_ylabel("F1 score")
    ax2.set_title(f"Threshold Tuning ({best_name})", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(alpha=0.3, linestyle="--")

    fig.tight_layout()
    cal_path = DOC_DIR / "day8_calibration_and_threshold.png"
    fig.savefig(cal_path, dpi=150)
    plt.close(fig)

    print("\nSaved public doc outputs:")
    print(f"  - {metrics_path}")
    print(f"  - {roc_path}")
    print(f"  - {imp_path}")
    print(f"  - {cal_path}")
    print(f"Saved private model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()