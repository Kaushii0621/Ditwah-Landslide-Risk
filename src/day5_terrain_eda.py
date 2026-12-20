from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_PATH = Path("data/processed/day4_terrain_features.csv")
DOC_DIR = Path("doc")

FEATURES = [
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "aspect_sin",
    "aspect_cos",
    "curvature",
    "local_relief_m",
]
LABEL_CANDIDATES = ("label", "target", "landslide", "is_landslide", "class", "y")
DISTRICT_CANDIDATES = ("district", "adm2", "shapename", "district_name", "region")

SAFE_COLOR = "#2E86AB"
LS_COLOR = "#D1495B"


def find_col(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def main():
    if not INPUT_PATH.exists():
        sys.exit(f"ERROR: Input file not found: {INPUT_PATH}")

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded: {INPUT_PATH}")
    print(f"Shape: {df.shape} | Columns: {list(df.columns)}")

    label_col = find_col(df.columns, LABEL_CANDIDATES)
    if label_col is None:
        sys.exit(f"ERROR: Could not find label column. Columns: {list(df.columns)}")

    missing_feats = [f for f in FEATURES if f not in df.columns]
    if missing_feats:
        sys.exit(f"ERROR: Missing expected columns: {missing_feats}")

    null_counts = df[FEATURES + [label_col]].isna().sum()
    print("\nMissing (NaN) counts:")
    print(null_counts.to_string())

    if {"lon", "lat"}.issubset(df.columns):
        dup_count = int(df.duplicated(subset=["lon", "lat"]).sum())
        print(f"\nDuplicate (lon, lat) pairs: {dup_count}")

    clean_df = df.copy()
    clean_df[label_col] = pd.to_numeric(clean_df[label_col], errors="coerce")
    clean_df = clean_df.dropna(subset=FEATURES + [label_col]).copy()
    clean_df[label_col] = clean_df[label_col].astype(int)

    dropped = len(df) - len(clean_df)
    if dropped > 0:
        print(f"Note: Dropped {dropped} row(s) with missing values for plotting/stats.")

    print(f"\nClean rows: {len(clean_df)} | Class counts:")
    print(clean_df[label_col].value_counts().sort_index().to_string())

    print("\nOverall feature stats:")
    print(
        clean_df[FEATURES]
        .describe()
        .loc[["min", "25%", "50%", "mean", "75%", "max"]]
        .round(4)
        .to_string()
    )

    safe_df = clean_df[clean_df[label_col] == 0]
    ls_df = clean_df[clean_df[label_col] == 1]
    if len(safe_df) == 0 or len(ls_df) == 0:
        sys.exit("ERROR: Expected both class 0 (safe) and class 1 (landslide) rows.")

    non_flat = clean_df[clean_df["slope_deg"] >= 0.01]
    flat_count = len(clean_df) - len(non_flat)
    if len(non_flat) > 0:
        r = np.hypot(non_flat["aspect_sin"], non_flat["aspect_cos"])
        print(
            f"\nAspect check -> flat rows: {flat_count} | "
            f"non-flat sin/cos radius: {r.min():.4f} to {r.max():.4f}"
        )

    print(f"\nMean comparison by '{label_col}':")
    print(
        clean_df.groupby(label_col)[["elevation_m", "slope_deg", "curvature", "local_relief_m"]]
        .mean()
        .round(4)
        .to_string()
    )

    print(f"\nMedian comparison by '{label_col}':")
    print(
        clean_df.groupby(label_col)[["elevation_m", "slope_deg", "curvature", "local_relief_m"]]
        .median()
        .round(4)
        .to_string()
    )

    dist_col = find_col(clean_df.columns, DISTRICT_CANDIDATES)
    if dist_col is not None:
        print(f"\nSummary by '{dist_col}':")
        dist_summary = (
            clean_df.groupby([dist_col, label_col])["slope_deg"]
            .agg(["count", "mean"])
            .round(2)
        )
        print(dist_summary.to_string())

    # ---------- Chart 1: Overlapping Histograms ----------
    panels = [
        ("elevation_m", "Elevation (m)", False),
        ("slope_deg", "Slope (degrees)", False),
        ("curvature", "Curvature (1/m, 1st–99th pct)", True),
        ("local_relief_m", "Local Relief (m, 3x3 window)", False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(
        "Day 5: Terrain Feature Distributions — Safe vs Landslide Points",
        fontsize=13,
        fontweight="bold",
    )

    for ax, (col, xlabel, clip_tails) in zip(axes.flat, panels):
        s_all = safe_df[col]
        l_all = ls_df[col]
        if clip_tails:
            lo, hi = np.nanpercentile(clean_df[col], [1, 99])
            s_plot = s_all[(s_all >= lo) & (s_all <= hi)]
            l_plot = l_all[(l_all >= lo) & (l_all <= hi)]
            bins = np.linspace(lo, hi, 35)
        else:
            s_plot, l_plot = s_all, l_all
            lo, hi = clean_df[col].min(), clean_df[col].max()
            bins = np.linspace(lo, hi, 35)

        ax.hist(
            s_plot,
            bins=bins,
            density=True,
            alpha=0.55,
            color=SAFE_COLOR,
            edgecolor="white",
            linewidth=0.4,
            label=f"Safe (0) mean={s_all.mean():.2f}",
        )
        ax.hist(
            l_plot,
            bins=bins,
            density=True,
            alpha=0.55,
            color=LS_COLOR,
            edgecolor="white",
            linewidth=0.4,
            label=f"Landslide (1) mean={l_all.mean():.2f}",
        )
        ax.axvline(s_all.mean(), color=SAFE_COLOR, linestyle="--", linewidth=1.5)
        ax.axvline(l_all.mean(), color=LS_COLOR, linestyle="--", linewidth=1.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8.5, frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    dist_path = DOC_DIR / "day5_terrain_distributions.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 2: Side-by-Side Boxplots ----------
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    fig.suptitle(
        "Day 5: Terrain Spread Comparison (outliers hidden)",
        fontsize=13,
        fontweight="bold",
    )

    for ax, (col, xlabel, _) in zip(axes.flat, panels):
        clean_label = xlabel.replace(", 1st–99th pct", "")
        bp = ax.boxplot(
            [safe_df[col].values, ls_df[col].values],
            patch_artist=True,
            showfliers=False,
            widths=0.5,
        )
        for patch, color in zip(bp["boxes"], [SAFE_COLOR, LS_COLOR]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for median in bp["medians"]:
            median.set_color("#1A1A1A")
            median.set_linewidth(1.8)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Safe (0)", "Landslide (1)"])
        ax.set_ylabel(clean_label)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    box_path = DOC_DIR / "day5_terrain_boxplots.png"
    fig.savefig(box_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 3: Correlation Matrix ----------
    corr_cols = [
        "elevation_m",
        "slope_deg",
        "aspect_sin",
        "aspect_cos",
        "curvature",
        "local_relief_m",
        label_col,
    ]
    pretty_names = [
        "Elevation",
        "Slope",
        "Aspect sin",
        "Aspect cos",
        "Curvature",
        "Local relief",
        "Landslide",
    ]
    corr = clean_df[corr_cols].corr(method="pearson")

    print("\nCorrelation with landslide label (Pearson r):")
    print(corr[label_col].drop(label_col).sort_values(ascending=False).round(4).to_string())

    high_pairs = []
    for i in range(len(corr_cols) - 1):
        for j in range(i + 1, len(corr_cols) - 1):
            val = corr.iloc[i, j]
            if abs(val) >= 0.85:
                high_pairs.append((pretty_names[i], pretty_names[j], val))
    if high_pairs:
        print("\nHigh feature-to-feature correlations (|r| >= 0.85):")
        for a, b, v in high_pairs:
            print(f"  - {a} vs {b}: r = {v:.4f}")

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(pretty_names)))
    ax.set_yticks(range(len(pretty_names)))
    ax.set_xticklabels(pretty_names, rotation=35, ha="right")
    ax.set_yticklabels(pretty_names)
    ax.set_title(
        "Day 5: Pearson Correlation Heatmap (Terrain vs Landslide)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    for i in range(len(pretty_names)):
        for j in range(len(pretty_names)):
            val = corr.values[i, j]
            txt_color = "white" if abs(val) > 0.55 else "#1A1A1A"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson r")
    fig.tight_layout()
    corr_path = DOC_DIR / "day5_correlation_matrix.png"
    fig.savefig(corr_path, dpi=150)
    plt.close(fig)

    # ---------- Chart 4: Slope Aspect Rose Plot ----------
    s_asp = safe_df.loc[safe_df["aspect_deg"] >= 0, "aspect_deg"]
    l_asp = ls_df.loc[ls_df["aspect_deg"] >= 0, "aspect_deg"]
    rose_path = DOC_DIR / "day5_aspect_rose.png"

    if len(s_asp) > 0 and len(l_asp) > 0:
        dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        theta = np.deg2rad(np.arange(0, 360, 45))

        def sector_pct(series):
            idx = (((series.values + 22.5) % 360.0) // 45.0).astype(int)
            counts = np.bincount(idx, minlength=8)
            return counts / counts.sum() * 100.0

        s_pct = sector_pct(s_asp)
        l_pct = sector_pct(l_asp)
        rmax = float(max(s_pct.max(), l_pct.max()) * 1.15)

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(10, 4.8), subplot_kw={"projection": "polar"}
        )
        fig.suptitle(
            "Day 5: Slope Facing Direction (Aspect %, flat ground excluded)",
            fontsize=12.5,
            fontweight="bold",
        )

        for ax, pct, color, title in [
            (ax1, s_pct, SAFE_COLOR, f"Safe (0)  [n={len(s_asp)}]"),
            (ax2, l_pct, LS_COLOR, f"Landslide (1)  [n={len(l_asp)}]"),
        ]:
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.bar(theta, pct, width=np.deg2rad(40), color=color, alpha=0.8, edgecolor="white")
            ax.set_xticks(theta)
            ax.set_xticklabels(dirs)
            ax.set_ylim(0, rmax)
            ax.set_title(title, pad=14, fontsize=11)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(rose_path, dpi=150)
        plt.close(fig)
        print(f"\nSaved charts:\n  - {dist_path}\n  - {box_path}\n  - {corr_path}\n  - {rose_path}")
    else:
        print(f"\nSaved charts:\n  - {dist_path}\n  - {box_path}\n  - {corr_path}")


if __name__ == "__main__":
    main()