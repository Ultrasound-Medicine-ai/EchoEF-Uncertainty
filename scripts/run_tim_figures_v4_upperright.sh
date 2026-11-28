set -euo pipefail

ROOT="/mnt/tim"
RUN="stage2_tim_v2_one_shot_tracing_fixed"
OUT="/mnt/tim/outputs/${RUN}/paper_figs_tim_final_v4_upperright"

echo "[1/4] Locate source figure-generation script..."

if [ -f "scripts/make_tim_final_figures_v3_separate.py" ]; then
  SRC="scripts/make_tim_final_figures_v3_separate.py"
elif [ -f "scripts/make_tim_final_figures_v2_separate.py" ]; then
  SRC="scripts/make_tim_final_figures_v2_separate.py"
else
  echo "[ERROR] Cannot find make_tim_final_figures_v3_separate.py or make_tim_final_figures_v2_separate.py"
  exit 1
fi

PATCHED="scripts/make_tim_final_figures_v4_force_upperright.py"

echo "[OK] Source: $SRC"
echo "[2/4] Patch legend and axes-relative text to upper-right/right side..."

SRC="$SRC" PATCHED="$PATCHED" python - <<'PY'
import os
from pathlib import Path

src = Path(os.environ["SRC"])
dst = Path(os.environ["PATCHED"])

text = src.read_text(encoding="utf-8")

patch = r'''
# ==== FORCE_UPPER_RIGHT_DISPLAY_BEGIN ====
# Put all legends inside the upper-right corner.
# Also move axes-relative annotation texts from left side to the right side.
from matplotlib.axes import Axes as _MPL_Axes

_ORIG_AXES_LEGEND = _MPL_Axes.legend
_ORIG_AXES_TEXT = _MPL_Axes.text

def _force_legend_upper_right(self, *args, **kwargs):
    kwargs["loc"] = "upper right"
    kwargs.pop("bbox_to_anchor", None)
    kwargs.setdefault("frameon", True)
    kwargs.setdefault("fancybox", False)
    kwargs.setdefault("borderpad", 0.25)
    kwargs.setdefault("handlelength", 1.20)
    kwargs.setdefault("labelspacing", 0.20)
    kwargs.setdefault("handletextpad", 0.40)
    return _ORIG_AXES_LEGEND(self, *args, **kwargs)

def _force_axes_text_right(self, x, y, s, *args, **kwargs):
    trans = kwargs.get("transform", None)

    # Only move annotation text written in axes coordinates.
    # Data labels, bar labels, and normal axis tick labels are not affected.
    if trans is self.transAxes:
        try:
            xf = float(x)
            yf = float(y)
            ss = str(s)
            is_left = xf <= 0.20

            if is_left:
                # Top-left statistics such as MAE/r/Bias/LoA move to right side.
                if yf >= 0.80:
                    x = 0.98
                    y = min(yf, 0.96)
                    kwargs["ha"] = "right"
                    kwargs["va"] = kwargs.get("va", "top")
                    # Add a light white background so text remains readable.
                    if "bbox" not in kwargs and any(k in ss for k in ["MAE", "Bias", "LoA", "rho", "ρ", "n =", "Q1", "Q5"]):
                        kwargs["bbox"] = dict(
                            boxstyle="square,pad=0.18",
                            facecolor="white",
                            edgecolor="#D9D9D9",
                            linewidth=0.5,
                            alpha=0.88,
                        )

                # Bottom-left annotations move to bottom-right.
                elif yf <= 0.25:
                    x = 0.98
                    kwargs["ha"] = "right"
                    kwargs["va"] = kwargs.get("va", "bottom")
        except Exception:
            pass

    return _ORIG_AXES_TEXT(self, x, y, s, *args, **kwargs)

_MPL_Axes.legend = _force_legend_upper_right
_MPL_Axes.text = _force_axes_text_right
# ==== FORCE_UPPER_RIGHT_DISPLAY_END ====
'''

if "FORCE_UPPER_RIGHT_DISPLAY_BEGIN" not in text:
    marker = "import matplotlib.pyplot as plt\n"
    if marker not in text:
        raise RuntimeError("Cannot find matplotlib pyplot import.")
    text = text.replace(marker, marker + patch + "\n", 1)

dst.write_text(text, encoding="utf-8")
print("[OK] Patched script:", dst)
PY

echo "[3/4] Generate all figures into a new output directory..."
rm -rf "$OUT"
mkdir -p "$OUT"

python "$PATCHED" \
  --root "$ROOT" \
  --run "$RUN" \
  --out_dir "$OUT"

echo "[4/4] Rewrite fig3a and fig4g with clean upper-right legends/notes..."

cat > scripts/fix_tim_v4_upperright_display.py <<'PY'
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
    method_col = "Method"
    cov_col = "Coverage (%)" if "Coverage (%)" in df.columns else "Cov."
    width_col = "Mean width (EF points)" if "Mean width (EF points)" in df.columns else "Width"

    color_map = {"U0": PALETTE["gray"], "U1": PALETTE["orange"], "U2": PALETTE["blue"]}
    marker_map = {"0.10": "s", "0.05": "o"}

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
               markeredgecolor=PALETTE["black"], markeredgewidth=0.35, markersize=5.0, label="U0"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["orange"],
               markeredgecolor=PALETTE["black"], markeredgewidth=0.35, markersize=5.0, label="U1"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["blue"],
               markeredgecolor=PALETTE["black"], markeredgewidth=0.35, markersize=5.0, label="U2"),
        Line2D([0], [0], marker="o", color=PALETTE["black"], linestyle="none",
               markersize=4.6, label="α=0.05"),
        Line2D([0], [0], marker="s", color=PALETTE["black"], linestyle="none",
               markersize=4.6, label="α=0.10"),
    ]

    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=True,
        fancybox=False,
        borderpad=0.22,
        handlelength=1.05,
        labelspacing=0.16,
        handletextpad=0.35,
        fontsize=6.5,
    )

    x_min = float(df[width_col].min())
    x_max = float(df[width_col].max())
    y_min = float(df[cov_col].min())
    y_max = float(df[cov_col].max())
    ax.set_xlim(x_min - 0.9, x_max + 1.8)
    ax.set_ylim(min(86, y_min - 1.0), max(97.2, y_max + 1.4))

    ax.set_xlabel("Mean interval width (EF points)")
    ax.set_ylabel("Empirical coverage (%)")
    clean_axis(ax)
    save(fig, out_dir, "fig3a_coverage_width")
    print("[OK] fig3a upper-right legend fixed.")

def fix_fig4g(out_dir):
    table_path = out_dir / "table_uncertainty_bins.csv"
    if not table_path.exists():
        print("[SKIP] Cannot find:", table_path)
        return

    df = pd.read_csv(table_path)
    if "ef_mae" not in df.columns:
        print("[SKIP] table_uncertainty_bins.csv has no ef_mae column.")
        return

    df = df.sort_values("bin").reset_index(drop=True)
    x = np.arange(len(df))
    labels = [f"Q{i+1}" for i in range(len(df))]

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.plot(x, df["ef_mae"], marker="o", lw=1.8, color=PALETTE["orange"], label="EF-MAE")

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
        loc="upper right",
        frameon=True,
        fancybox=False,
        borderpad=0.22,
        handlelength=1.05,
        labelspacing=0.16,
        handletextpad=0.35,
        fontsize=6.5,
    )

    ax.text(
        0.98,
        0.76,
        "Q1: lowest uncertainty\nQ5: highest uncertainty",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        bbox=dict(
            boxstyle="square,pad=0.18",
            facecolor="white",
            edgecolor=PALETTE["light_gray"],
            linewidth=0.5,
            alpha=0.90,
        ),
    )

    clean_axis(ax)
    save(fig, out_dir, "fig4g_uncertainty_bins")
    print("[OK] fig4g upper-right legend/note fixed.")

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
        ok = False
        for ext in [".png", ".pdf", ".svg"]:
            src = out_dir / f"{stem}{ext}"
            if src.exists():
                shutil.copy2(src, main_dir / src.name)
                copied.append(src.name)
                ok = True
        if not ok:
            missing.append(stem)

    manifest = []
    manifest.append("# Main-text figure selection\n\n")
    manifest.append("Excluded from main text:\n")
    manifest.append("- fig3d_actionable_accuracy\n")
    manifest.append("- fig6d_mimic_defer_rate\n\n")
    manifest.append("Included stems:\n")
    for stem in main_figs:
        manifest.append(f"- {stem}\n")
    if missing:
        manifest.append("\nMissing stems:\n")
        for stem in missing:
            manifest.append(f"- {stem}\n")

    (main_dir / "MAIN_TEXT_FIGURE_MANIFEST.md").write_text("".join(manifest), encoding="utf-8")

    print("[OK] Main text folder:", main_dir)
    print("[OK] Copied files:", len(copied))
    if missing:
        print("[WARN] Missing:", ", ".join(missing))

def main():
    set_ieee_style()
    out_dir = Path("/mnt/tim/outputs/stage2_tim_v2_one_shot_tracing_fixed/paper_figs_tim_final_v4_upperright")
    if not out_dir.exists():
        raise SystemExit(f"Output directory does not exist: {out_dir}")

    fix_fig3a(out_dir)
    fix_fig4g(out_dir)
    build_main_text_folder(out_dir)

    print("\nDone.")
    print("Use this directory:")
    print(out_dir)
    print("\nMain-text figures:")
    print(out_dir / "main_text_figures")

if __name__ == "__main__":
    main()
PY

python scripts/fix_tim_v4_upperright_display.py

echo ""
echo "[Check] Key figures:"
ls -lh "$OUT"/fig3a_coverage_width.png "$OUT"/fig4g_uncertainty_bins.png

echo ""
echo "[Check] Main-text folder:"
find "$OUT/main_text_figures" -maxdepth 1 -type f | sort | head -80

echo ""
echo "Done. New figures are in:"
echo "$OUT"
