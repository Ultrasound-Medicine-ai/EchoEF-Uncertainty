set -euo pipefail

ROOT="/mnt/tim"
RUN="stage2_tim_v2_one_shot_tracing_fixed"
OUT="/mnt/tim/outputs/${RUN}/paper_figs_tim_final_v3"

echo "[1/5] Locate figure-generation script..."

if [ -f "scripts/make_tim_final_figures_v3_separate.py" ]; then
  GEN_SRC="scripts/make_tim_final_figures_v3_separate.py"
elif [ -f "scripts/make_tim_final_figures_v2_separate.py" ]; then
  GEN_SRC="scripts/make_tim_final_figures_v2_separate.py"
else
  echo "[ERROR] Cannot find make_tim_final_figures_v3_separate.py or make_tim_final_figures_v2_separate.py"
  exit 1
fi

GEN_PATCH="scripts/make_tim_final_figures_force_legend_ur.py"

echo "[OK] Using source script: ${GEN_SRC}"

echo "[2/5] Create patched generation script with all legends forced to upper right..."

GEN_SRC="$GEN_SRC" GEN_PATCH="$GEN_PATCH" python - <<'PY'
import os
from pathlib import Path

src = Path(os.environ["GEN_SRC"])
dst = Path(os.environ["GEN_PATCH"])

text = src.read_text(encoding="utf-8")

patch = r'''
# ==== FORCE_LEGEND_UPPER_RIGHT_BEGIN ====
# Force every Axes.legend() call to place the legend inside the upper-right corner.
# This keeps legends/icons consistently within the plotting area for IEEE/TIM figures.
from matplotlib.axes import Axes as _MPL_Axes
_ORIG_AXES_LEGEND = _MPL_Axes.legend

def _legend_upper_right_inside(self, *args, **kwargs):
    kwargs["loc"] = "upper right"
    # Remove external anchors so the legend stays inside the axes canvas.
    kwargs.pop("bbox_to_anchor", None)
    kwargs.setdefault("frameon", True)
    kwargs.setdefault("fancybox", False)
    kwargs.setdefault("borderpad", 0.25)
    kwargs.setdefault("handlelength", 1.25)
    kwargs.setdefault("labelspacing", 0.22)
    kwargs.setdefault("handletextpad", 0.45)
    return _ORIG_AXES_LEGEND(self, *args, **kwargs)

_MPL_Axes.legend = _legend_upper_right_inside
# ==== FORCE_LEGEND_UPPER_RIGHT_END ====
'''

if "FORCE_LEGEND_UPPER_RIGHT_BEGIN" not in text:
    if "import matplotlib.pyplot as plt\n" in text:
        text = text.replace("import matplotlib.pyplot as plt\n", "import matplotlib.pyplot as plt\n" + patch + "\n", 1)
    else:
        raise RuntimeError("Cannot find 'import matplotlib.pyplot as plt' in source script.")

dst.write_text(text, encoding="utf-8")
print("[OK] Patched script written to:", dst)
PY

echo "[3/5] Regenerate all figures..."

mkdir -p "$OUT"

python "$GEN_PATCH" \
  --root "$ROOT" \
  --run "$RUN" \
  --out_dir "$OUT"

echo "[4/5] Rewrite selected display-sensitive figures with upper-right legends..."

cat > scripts/fix_tim_final_v3_display_force_ur.py <<'PY'
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


PALETTE = {
    "blue": "#4E79A7",
    "orange": "#D9A441",
    "green": "#72A276",
    "red": "#C76E6E",
    "purple": "#9A7FB7",
    "gray": "#6E6E6E",
    "light_gray": "#D9D9D9",
    "black": "#222222",
}


def set_ieee_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.linewidth": 0.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def clean_axis(ax):
    ax.grid(True, linestyle="--", alpha=0.45)
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    ax.tick_params(axis="both", length=3, width=0.8)


def save(fig, out_dir, name):
    out_dir = Path(out_dir)
    base = out_dir / name
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def find_first(out_dir, patterns):
    for pat in patterns:
        files = sorted(out_dir.glob(pat))
        if files:
            return files[0]
    return None


def fix_fig3a(out_dir):
    table_path = find_first(out_dir, [
        "table2_interval_calibration_v3.csv",
        "table2_interval_calibration_v2.csv",
        "*interval_calibration*.csv",
    ])

    if table_path is None:
        print("[SKIP] Cannot find interval calibration table.")
        return

    df = pd.read_csv(table_path)
    print("[OK] Using interval table:", table_path)

    method_col = "Method"
    cov_col = "Coverage (%)" if "Coverage (%)" in df.columns else "Cov."
    width_col = "Mean width (EF points)" if "Mean width (EF points)" in df.columns else "Width"

    color_map = {
        "U0": PALETTE["gray"],
        "U1": PALETTE["orange"],
        "U2": PALETTE["blue"],
    }

    marker_map = {
        "0.10": "s",
        "0.05": "o",
    }

    fig, ax = plt.subplots(figsize=(3.35, 2.55))

    for _, row in df.iterrows():
        method = str(row[method_col])
        alpha = "0.10" if "0.10" in method else "0.05"
        model = method.split()[-1]

        ax.scatter(
            row[width_col],
            row[cov_col],
            s=68,
            marker=marker_map[alpha],
            color=color_map.get(model, PALETTE["blue"]),
            edgecolor=PALETTE["black"],
            linewidth=0.35,
            alpha=0.92,
            zorder=3,
        )

    ax.axhline(95, color=PALETTE["red"], ls="--", lw=1.0, zorder=1)
    ax.axhline(90, color=PALETTE["gray"], ls=":", lw=1.0, zorder=1)

    handles = [
        Line2D([0], [0], color=PALETTE["red"], linestyle="--", lw=1.0, label="95% nominal"),
        Line2D([0], [0], color=PALETTE["gray"], linestyle=":", lw=1.0, label="90% nominal"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["gray"],
               markeredgecolor=PALETTE["black"], markeredgewidth=0.35, markersize=5.2, label="U0"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["orange"],
               markeredgecolor=PALETTE["black"], markeredgewidth=0.35, markersize=5.2, label="U1"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["blue"],
               markeredgecolor=PALETTE["black"], markeredgewidth=0.35, markersize=5.2, label="U2"),
        Line2D([0], [0], marker="o", color=PALETTE["black"], linestyle="none",
               markersize=4.8, label="α=0.05"),
        Line2D([0], [0], marker="s", color=PALETTE["black"], linestyle="none",
               markersize=4.8, label="α=0.10"),
    ]

    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=True,
        fancybox=False,
        borderpad=0.25,
        handlelength=1.20,
        labelspacing=0.20,
        handletextpad=0.40,
    )

    x_min = float(df[width_col].min())
    x_max = float(df[width_col].max())
    y_min = float(df[cov_col].min())
    y_max = float(df[cov_col].max())

    ax.set_xlim(x_min - 0.9, x_max + 1.4)
    ax.set_ylim(min(86, y_min - 1.0), max(97.2, y_max + 1.4))

    ax.set_xlabel("Mean interval width (EF points)")
    ax.set_ylabel("Empirical coverage (%)")
    clean_axis(ax)

    save(fig, out_dir, "fig3a_coverage_width")
    print("[OK] Rewrote fig3a_coverage_width with legend inside upper-right axes.")


def fix_fig4g(out_dir):
    table_path = out_dir / "table_uncertainty_bins.csv"
    if not table_path.exists():
        print("[SKIP] Cannot find:", table_path)
        return

    df = pd.read_csv(table_path)
    if "ef_mae" not in df.columns:
        print("[SKIP] table_uncertainty_bins.csv has no ef_mae column.")
        return

    df = df.copy()
    df = df.sort_values("bin").reset_index(drop=True)
    x = np.arange(len(df))
    labels = [f"Q{i+1}" for i in range(len(df))]

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.plot(
        x,
        df["ef_mae"],
        marker="o",
        lw=1.8,
        color=PALETTE["orange"],
        label="EF-MAE",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Uncertainty quintile")
    ax.set_ylabel("EF-MAE (%)")

    for xi, yi in zip(x, df["ef_mae"]):
        ax.text(xi, yi + 0.04, f"{yi:.2f}", ha="center", va="bottom", fontsize=7)

    y_max = float(df["ef_mae"].max())
    y_min = float(df["ef_mae"].min())
    ax.set_ylim(max(0, y_min - 0.25), y_max + 0.55)

    ax.legend(
        frameon=True,
        fancybox=False,
        loc="upper right",
        borderpad=0.25,
        handlelength=1.20,
        labelspacing=0.20,
        handletextpad=0.40,
    )

    # 说明也放在右上角区域，但略低于 legend。
    ax.text(
        0.98,
        0.78,
        "Q1: lowest uncertainty\nQ5: highest uncertainty",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        bbox=dict(
            boxstyle="square,pad=0.20",
            facecolor="white",
            edgecolor=PALETTE["light_gray"],
            linewidth=0.6,
            alpha=0.92,
        ),
    )

    clean_axis(ax)
    save(fig, out_dir, "fig4g_uncertainty_bins")
    print("[OK] Rewrote fig4g_uncertainty_bins with legend/note in upper-right axes.")


def build_main_text_folder(out_dir):
    main_dir = out_dir / "main_text_figures"
    if main_dir.exists():
        shutil.rmtree(main_dir)
    main_dir.mkdir(parents=True, exist_ok=True)

    main_figs = [
        "fig2a_ef_scatter",
        "fig2b_ef_bland_altman",
        "fig2c_volume_scatter",
        "fig2d_ef_range_mae",

        "fig3a_coverage_width",
        "fig3b_u2_width_distribution",
        "fig3c_actionable_deferred",

        "fig4a_rejection_curve",
        "fig4f_uncertainty_vs_abs_error",
        "fig4g_uncertainty_bins",
        "fig4b_source_distribution",
        "fig4c_source_ef_mae",
        "fig4d_source_interval_width",

        "fig5a_volume_curve",
        "fig5b_soft_extrema_probability",
        "fig5c_endpoint_weights",
        "fig5d_endpoint_enrichment",
        "fig5e_endpoint_profile_combined",

        "fig6a_mimic_ef_mae",
        "fig6b_mimic_coverage",
        "fig6c_mimic_interval_width",
        "fig6e_mimic_volume_calibration",
    ]

    copied = []
    missing = []

    for stem in main_figs:
        found_any = False
        for ext in [".png", ".pdf", ".svg"]:
            src = out_dir / f"{stem}{ext}"
            if src.exists():
                shutil.copy2(src, main_dir / src.name)
                copied.append(src.name)
                found_any = True
        if not found_any:
            missing.append(stem)

    manifest = []
    manifest.append("# Main-text figure selection\n")
    manifest.append("Excluded from main text:\n")
    manifest.append("- fig3d_actionable_accuracy: limited additional information beyond Table IV.\n")
    manifest.append("- fig6d_mimic_defer_rate: external-domain defer rates are retained only for supplementary discussion.\n\n")
    manifest.append("Included stems:\n")
    for stem in main_figs:
        manifest.append(f"- {stem}\n")

    if missing:
        manifest.append("\nMissing stems:\n")
        for stem in missing:
            manifest.append(f"- {stem}\n")

    (main_dir / "MAIN_TEXT_FIGURE_MANIFEST.md").write_text("".join(manifest), encoding="utf-8")

    print(f"[OK] Main-text figure folder created: {main_dir}")
    print(f"[OK] Copied files: {len(copied)}")
    if missing:
        print("[WARN] Missing stems:", ", ".join(missing))


def main():
    set_ieee_style()

    out_dir = Path("/mnt/tim/outputs/stage2_tim_v2_one_shot_tracing_fixed/paper_figs_tim_final_v3")
    if not out_dir.exists():
        raise SystemExit(f"Output directory does not exist: {out_dir}")

    fix_fig3a(out_dir)
    fix_fig4g(out_dir)
    build_main_text_folder(out_dir)

    print("\nDone.")
    print("Corrected figures are in:")
    print(out_dir)
    print("\nMain-text-selected figures are in:")
    print(out_dir / "main_text_figures")


if __name__ == "__main__":
    main()
PY

python scripts/fix_tim_final_v3_display_force_ur.py

echo ""
echo "[5/5] Check generated files:"
echo "Output directory: $OUT"
find "$OUT" -maxdepth 1 -type f \( -name "*.png" -o -name "*.pdf" -o -name "*.svg" -o -name "*.csv" \) | sort | head -80

echo ""
echo "Main-text figure folder:"
find "$OUT/main_text_figures" -maxdepth 1 -type f | sort | head -80

echo ""
echo "Done."
