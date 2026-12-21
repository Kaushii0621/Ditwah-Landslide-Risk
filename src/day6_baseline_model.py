from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

INPUT_PATH = Path("data/processed/day4_terrain_features.csv")
DOC_DIR = Path("doc")
MODELS_DIR = Path("models")

# Keep lon/lat and raw aspect_deg OUT so the model learns terrain physics, not GPS memorization.
FEATURES = [
    "elevation_m",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "curvature",
    "local_relief_m",
]
PRETTY_NAMES = {
    "elevation_m": "Elevation (m)",
    "slope_deg": "Slope (deg)",
    "aspect_sin": "Aspect (sin)",
    "aspect_cos": "Aspect (cos)",
    "curvature": "Curvature",
    "local_relief_m": "Local Relief (m)",
}

LABEL_CANDIDATES = ("label", "target", "landslide", "is_landslide", "class", "y")
DISTRICT_CANDIDATES = ("district", "adm2", "shapename", "district_name", "region")

LR_COLOR = "#2E86AB"
RF_COLOR = "#D1495B"


def find_col(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def make_model_factories():
    return {
        "Logistic Regression": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
    }


def build_spatial_groups(df: pd.DataFrame):
    dist_col = find_col(df.columns, DISTRICT_CANDIDATES)
    if dist_col is not None and df[dist_col].isna().sum() == 0:
        groups = df[dist_col].astype(str).str.strip().to_numpy()
        n_groups = len(np.unique(groups))
        if n_groups >= 3:
            n_splits = min(7, n_groups)
            label = f"District GroupKFold (k={n_splits})"
            return groups, n_splits, label

    if {"lon", "lat"}.issubset(df.columns):
        bx = np.floor(df["lon"].to_numpy(dtype=float) / 0.15).astype(int)
        by = np.floor(df["lat"].to_numpy(dtype=float) / 0.15).astype(int)
        groups = np.array([f"{x}_{y}" for x, y in zip(bx, by)])
        n_groups = len(np.unique(groups))
        if n_groups >= 3:
            n_splits = min(5, n_groups)
            label = f"Spatial Block CV 0.15 deg (k={n_splits})"
            return groups, n_splits, label

    sys.exit("ERROR: Need a district column or lon/lat columns to build spatial splits.")


def evaluate_cv(model_factory, X: pd.DataFrame, y: np.ndarray, splitter, groups=None, compute_perm=False):
    oof_prob = np.zeros(len(y), dtype=float)
    fold_aucs, fold_f1s, fold_precs, fold_recs, fold_accs = [], [], [], [], []
    perm_rows = []

    for tr_idx, va_idx in splitter.split(X, y, groups):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        model = model_factory()
        model.fit(X_tr, y_tr)

        prob = model.predict_proba(X_va)[:, 1]
        oof_prob[va_idx] = prob
        pred = (prob >= 0.5).astype(int)

        fold_f1s.append(f1_score(y_va, pred, zero_division=0))
        fold_precs.append(precision_score(y_va, pred, zero_division=0))
        fold_recs.append(recall_score(y_va, pred, zero_division=0))
        fold_accs.append(accuracy_score(y_va, pred))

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
    summary = {
        "oof_roc_auc": float(roc_auc_score(y, oof_prob)),
        "oof_f1": float(f1_score(y, oof_pred, zero_division=0)),
        "oof_precision": float(precision_score(y, oof_pred, zero_division=0)),
        "oof_recall": float(recall_score(y, oof_pred, zero_division=0)),
        "oof_accuracy": float(accuracy_score(y, oof_pred)),
        "fold_auc_mean": float(np.mean(fold_aucs)) if fold_aucs else np.nan,
        "fold_auc_std": float(np.std(fold_aucs)) if fold_aucs else np.nan,
        "fold_f1_mean": float(np.mean(fold_f1s)),
        "oof_prob": oof_prob,
        "oof_pred": oof_pred,
        "perm_matrix": np.vstack(perm_rows) if perm_rows else None,
    }
    return summary


def main():
    if not INPUT_PATH.exists():
        sys.exit(f"ERROR: Input file not found: {INPUT_PATH}")

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    label_col = find_col(df.columns, LABEL_CANDIDATES)
    if label_col is None:
        sys.exit(f"ERROR: Label column not found. Columns: {list(df.columns)}")

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        sys.exit(f"ERROR: Missing feature columns: {missing}")

    clean_df = df.copy()
    for col in FEATURES + [label_col]:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    clean_df = clean_df.dropna(subset=FEATURES + [label_col]).reset_index(drop=True)
    dropped = len(df) - len(clean_df)

    X = clean_df[FEATURES].astype(float)
    y = clean_df[label_col].astype(int).to_numpy()
    print(f"Loaded {len(clean_df)} clean rows (dropped {dropped}) | Features: {len(FEATURES)}")
    print(f"Class counts -> Safe (0): {int((y == 0).sum())} | Landslide (1): {int((y == 1).sum())}")

    random_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    groups, n_spatial, spatial_name = build_spatial_groups(clean_df)
    spatial_cv = GroupKFold(n_splits=n_spatial)
    print(f"Spatial split: {spatial_name} ({len(np.unique(groups))} groups)")

    factories = make_model_factories()
    results = {}
    metric_rows = []

    for split_label, splitter, grp in [
        ("Random 5-Fold CV", random_cv, None),
        (spatial_name, spatial_cv, groups),
    ]:
        print(f"\n--- {split_label} ---")
        results[split_label] = {}
        for model_name, factory in factories.items():
            res = evaluate_cv(factory, X, y, splitter, groups=grp, compute_perm=False)
            results[split_label][model_name] = res
            print(
                f"{model_name:20s} | OOF AUC: {res['oof_roc_auc']:.4f} "
                f"| Fold AUC: {res['fold_auc_mean']:.4f} +/- {res['fold_auc_std']:.4f} "
                f"| F1: {res['oof_f1']:.4f} | Prec: {res['oof_precision']:.4f} "
                f"| Rec: {res['oof_recall']:.4f} | Acc: {res['oof_accuracy']:.4f}"
            )
            metric_rows.append(
                {
                    "model": model_name,
                    "split_scheme": split_label,
                    "oof_roc_auc": round(res["oof_roc_auc"], 4),
                    "oof_f1": round(res["oof_f1"], 4),
                    "oof_precision": round(res["oof_precision"], 4),
                    "oof_recall": round(res["oof_recall"], 4),
                    "oof_accuracy": round(res["oof_accuracy"], 4),
                    "fold_auc_mean": round(res["fold_auc_mean"], 4),
                    "fold_auc_std": round(res["fold_auc_std"], 4),
                }
            )

    metrics_path = DOC_DIR / "day6_baseline_metrics.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)

    # Pick winner strictly on Spatial CV OOF ROC-AUC (honest real-world generalization).
    spatial_res = results[spatial_name]
    best_name = max(spatial_res.keys(), key=lambda m: spatial_res[m]["oof_roc_auc"])
    best_res = spatial_res[best_name]
    print(f"\nBest Spatial CV baseline: {best_name} (OOF ROC-AUC = {best_res['oof_roc_auc']:.4f})")

    # Compute unbiased Permutation Importance on Spatial CV for the winning model.
    print(f"Computing permutation importance on {spatial_name} for {best_name}...")
    best_perm_res = evaluate_cv(
        factories[best_name], X, y, spatial_cv, groups=groups, compute_perm=True
    )

    # Fit final baseline model on all clean rows for Day 7/8/9 risk mapping & dashboard.
    final_model = factories[best_name]()
    final_model.fit(X, y)
    model_path = MODELS_DIR / "day6_best_terrain_model.joblib"
    joblib.dump(
        {
            "model": final_model,
            "model_name": best_name,
            "features": FEATURES,
            "split_scheme": spatial_name,
            "spatial_oof_auc": best_res["oof_roc_auc"],
            "spatial_oof_f1": best_res["oof_f1"],
        },
        model_path,
    )

    # ---------- Chart 1: ROC Curves (Random vs Spatial CV) ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(
        "Day 6: Baseline ROC Curves - Terrain Features Only",
        fontsize=13,
        fontweight="bold",
    )
    for ax, split_label in zip(axes, ["Random 5-Fold CV", spatial_name]):
        for model_name, color in [("Logistic Regression", LR_COLOR), ("Random Forest", RF_COLOR)]:
            prob = results[split_label][model_name]["oof_prob"]
            auc_val = results[split_label][model_name]["oof_roc_auc"]
            fpr, tpr, _ = roc_curve(y, prob)
            ax.plot(fpr, tpr, color=color, linewidth=2.0, label=f"{model_name} (AUC = {auc_val:.3f})")
        ax.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1.2, label="Random guess (0.500)")
        ax.set_title(split_label, fontsize=11)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=9, frameon=True)
        ax.grid(alpha=0.3, linestyle="--")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    roc_path = DOC_DIR / "day6_roc_comparison.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 2: Confusion Matrix (Best Model, Spatial CV) ----------
    cm = confusion_matrix(y, best_res["oof_pred"])
    fig, ax = plt.subplots(figsize=(5.8, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Safe (0)", "Landslide (1)"])
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(
        f"Day 6: Confusion Matrix ({best_name})\n{spatial_name} | threshold = 0.50",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    cm_path = DOC_DIR / "day6_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 3: Permutation Feature Importance ----------
    imp_path = DOC_DIR / "day6_feature_importance.png"
    if best_perm_res["perm_matrix"] is not None:
        means = best_perm_res["perm_matrix"].mean(axis=0)
        stds = best_perm_res["perm_matrix"].std(axis=0)
        order = np.argsort(means)
        labels = [PRETTY_NAMES[FEATURES[i]] for i in order]

        print("\nSpatial Permutation Importance (mean drop in ROC-AUC):")
        for i in order[::-1]:
            print(f"  - {PRETTY_NAMES[FEATURES[i]]:18s}: {means[i]:+.4f} +/- {stds[i]:.4f}")

        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.barh(labels, means[order], xerr=stds[order], color=RF_COLOR, alpha=0.85, ecolor="#333333", capsize=4)
        ax.axvline(0, color="#444444", linewidth=1.0)
        ax.set_xlabel("Mean drop in ROC-AUC when shuffled")
        ax.set_title(
            f"Day 6: Terrain Feature Importance ({best_name}, {spatial_name})",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(imp_path, dpi=150)
        plt.close(fig)

    print(f"\nSaved outputs:")
    print(f"  - {metrics_path}")
    print(f"  - {roc_path}")
    print(f"  - {cm_path}")
    if imp_path.exists():
        print(f"  - {imp_path}")
    print(f"  - {model_path} (keep local / check .gitignore before committing)")


if __name__ == "__main__":
    main()