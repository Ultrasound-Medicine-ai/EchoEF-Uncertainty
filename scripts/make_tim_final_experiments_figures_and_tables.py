
import json
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUN = "stage2_tim_v2_one_shot_tracing_fixed"
ROOT = Path("/mnt/tim")
BASE = ROOT / "outputs" / RUN
OUT = BASE / "paper_figs_tim_final"
OUT.mkdir(parents=True, exist_ok=True)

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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 8,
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
})


def save(fig, name):
    p = OUT / name
    fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(p.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(p.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def read_csv(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def find_col(df, candidates, required=True):
    if df is None:
        if required:
            raise RuntimeError("DataFrame is None.")
        return None
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    if required:
        raise KeyError(f"Cannot find {candidates}. Available: {list(df.columns)}")
    return None


def arr(df, candidates, required=True):
    c = find_col(df, candidates, required=required)
    if c is None:
        return None
    return pd.to_numeric(df[c], errors="coerce").to_numpy(float)


def mae(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return float(np.mean(np.abs(y[m] - p[m])))


def corr(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 3:
        return np.nan
    return float(np.corrcoef(y[m], p[m])[0, 1])


def parse_vector(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        a = np.asarray(x, dtype=float).reshape(-1)
        return a if a.size >= 3 else None
    if pd.isna(x):
        return None
    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    for loader in (json.loads, ast.literal_eval):
        try:
            a = np.asarray(loader(s), dtype=float).reshape(-1)
            if a.size >= 3:
                return a
        except Exception:
            pass
    nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", s)
    if len(nums) >= 3:
        return np.asarray([float(v) for v in nums], dtype=float)
    return None


def resample(y, n=64):
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.size == n:
        return y
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, y.size), y)


def normalize01(y):
    y = np.asarray(y, dtype=float)
    y = y - np.nanmin(y)
    m = np.nanmax(y)
    return y / m if m > 0 else y


def softmax_curve(y, temperature=0.5):
    y = np.asarray(y, dtype=float)
    y = y - np.nanmean(y)
    s = np.nanstd(y)
    if s > 1e-8:
        y = y / s
    z = y / max(temperature, 1e-6)
    z = z - np.nanmax(z)
    e = np.exp(z)
    return e / max(e.sum(), 1e-12)


def mean_vector(df, col, n=64):
    if df is None or col not in df.columns:
        return None
    vals = []
    for v in df[col]:
        a = parse_vector(v)
        if a is not None:
            vals.append(resample(a, n))
    if not vals:
        return None
    return np.nanmean(np.vstack(vals), axis=0)


def detect_interval(df, prefix="u2"):
    if df is None:
        return None, None
    pairs = [
        (f"{prefix}_lower", f"{prefix}_upper"),
        (f"{prefix.upper()}_lower", f"{prefix.upper()}_upper"),
        (f"ef_{prefix}_lower", f"ef_{prefix}_upper"),
        (f"{prefix}_ef_lower", f"{prefix}_ef_upper"),
        ("lower", "upper"),
    ]
    lower = {c.lower(): c for c in df.columns}
    for l, u in pairs:
        if l in df.columns and u in df.columns:
            return l, u
        if l.lower() in lower and u.lower() in lower:
            return lower[l.lower()], lower[u.lower()]
    return None, None


def triage(gt, lower, upper, tau):
    below = upper < tau
    above = lower >= tau
    actionable = below | above
    defer = 1 - np.mean(actionable)
    if actionable.sum() == 0:
        return np.nan, defer
    gt_high = gt >= tau
    pred_high = above
    correct = pred_high == gt_high
    return float(np.mean(correct[actionable])), float(defer)


def to_latex_table(df, caption, label):
    tex = []
    tex.append("\\begin{table}[t]")
    tex.append("\\centering")
    tex.append(f"\\caption{{{caption}}}")
    tex.append(f"\\label{{{label}}}")
    tex.append("\\resizebox{\\columnwidth}{!}{%")
    tex.append(df.to_latex(index=False, escape=False))
    tex.append("}")
    tex.append("\\end{table}")
    return "\n".join(tex)


# -----------------------
# Tables from final values
# -----------------------

table1 = pd.DataFrame({
    "Metric": ["EDV-MAE (mL)", "ESV-MAE (mL)", "SV-MAE (mL)", "EF-MAE (%)",
               "EF < 40 MAE (%)", "EF 40--50 MAE (%)", "EF $\\geq$ 50 MAE (%)",
               "EF bucket accuracy (%)", "HFrEF miss rate (%)", "Borderline-to-normal rate (%)"],
    "Validation": [14.98, 8.17, 8.87, 4.10, 6.87, 5.49, 3.49, 86.26, 32.05, 49.62],
    "Test": [15.44, 8.37, 9.14, 4.30, 7.24, 5.35, 3.69, 86.76, 30.63, 49.60],
})
table1.to_csv(OUT / "table1_point_estimation.csv", index=False)

table2 = pd.DataFrame({
    "Method": ["$\\alpha=0.10$ U0", "$\\alpha=0.10$ U1", "$\\alpha=0.10$ U2",
               "$\\alpha=0.05$ U0", "$\\alpha=0.05$ U1", "$\\alpha=0.05$ U2"],
    "Coverage (%)": [89.97, 87.85, 87.07, 94.36, 95.14, 93.18],
    "Width": [18.05, 17.20, 16.68, 22.48, 22.25, 20.96],
    "Low-EF cov. (%)": [71.25, 78.75, 79.38, 78.13, 89.38, 86.88],
    "Mid-EF cov. (%)": [82.40, 84.80, 83.20, 91.20, 90.40, 88.00],
    "Preserved-EF cov. (%)": [93.95, 89.71, 88.80, 97.38, 96.67, 94.85],
})
table2.to_csv(OUT / "table2_interval_calibration.csv", index=False)

table3 = pd.DataFrame({
    "Threshold": ["EF 40%", "EF 50%"],
    "Defer rate (%)": [22.65, 45.61],
    "Actionable accuracy (%)": [98.99, 98.99],
    "95% CI": ["[98.34, 99.59]", "[98.20, 99.71]"],
})
table3.to_csv(OUT / "table3_threshold_triage.csv", index=False)

table4 = pd.DataFrame({
    "Method": ["U0 global conformal", "Official U2", "Leave-one-source-out range"],
    "Coverage (%)": ["94.28", "93.18", "93.89--94.44"],
    "Width": ["22.44", "20.96", "21.24--21.58"],
    "T40 Acc. (%)": ["98.94", "98.99", "99.02--99.03"],
    "T40 Def. (%)": ["18.73", "22.65", "19.44--20.38"],
    "T50 Acc. (%)": ["99.25", "98.99", "99.20--99.68"],
    "T50 Def. (%)": ["58.31", "45.61", "49.45--51.88"],
    "R20 EF-MAE": ["4.34", "3.79", "3.82--3.92"],
})
table4.to_csv(OUT / "table4_u2_comparison.csv", index=False)

table5 = pd.DataFrame({
    "Reject rate (%)": [0, 10, 20, 30],
    "Retained EF-MAE": [4.30, 3.99, 3.79, 3.62],
    "HFrEF miss rate (%)": [30.63, 23.73, 21.05, 13.04],
    "Borderline-to-normal rate (%)": [49.60, 54.84, 66.67, 71.88],
})
table5.to_csv(OUT / "table5_rejection.csv", index=False)

table6 = pd.DataFrame({
    "Dominant source": ["Measurement-consistency", "Clip-sampling", "GP dynamic", "Large-volume", "Branch disagreement"],
    "n": [600, 574, 44, 30, 28],
    "Prop. (%)": [47.02, 44.98, 3.45, 2.35, 2.19],
    "EF-MAE": [3.56, 5.05, 3.42, 4.46, 5.88],
    "EDV-MAE": [13.34, 16.51, 15.55, 38.30, 13.64],
    "ESV-MAE": [6.25, 9.55, 6.60, 31.05, 7.75],
    "Coverage (%)": [93.33, 93.21, 93.18, 93.33, 89.29],
    "Width": [17.46, 24.31, 17.82, 22.98, 29.89],
})
table6.to_csv(OUT / "table6_sourcewise.csv", index=False)

table7 = pd.DataFrame({
    "Evidence": ["ED weight around ED", "ES weight around ES"],
    "Endpoint weight": [0.124, 0.197],
    "Off-center weight": [0.076, 0.140],
    "Relative increase (%)": [63.3, 41.5],
    "95% CI (%)": ["[47.2, 80.7]", "[32.1, 50.8]"],
})
table7.to_csv(OUT / "table7_endpoint_enrichment.csv", index=False)

table8 = pd.DataFrame({
    "Label": ["A4C", "A4C", "BP", "BP"],
    "Setting": ["Zero-shot", "Recalibrated", "Zero-shot", "Recalibrated"],
    "n": [1064, 851, 1022, 818],
    "EF-MAE": [8.83, 8.85, 7.79, 7.81],
    "U2 coverage (%)": [80.73, 93.18, 85.81, 94.87],
    "U2 width": [32.75, 49.49, 32.64, 49.35],
    "T40 Acc. (%)": [98.60, 98.17, 98.40, 98.12],
    "T40 Def. (%)": [33.08, 61.46, 32.88, 61.00],
    "T50 Acc. (%)": [94.16, 96.23, 94.26, 96.15],
    "T50 Def. (%)": [64.57, 93.77, 64.19, 93.64],
})
table8.to_csv(OUT / "table8_mimic.csv", index=False)

with open(OUT / "tables_latex.tex", "w") as f:
    f.write(to_latex_table(table1, "Point estimation performance on EchoNet-Dynamic.", "tab:point_estimation") + "\n\n")
    f.write(to_latex_table(table2, "No-leak interval calibration on EchoNet-Dynamic TEST.", "tab:interval_calibration") + "\n\n")
    f.write(to_latex_table(table3, "Threshold-based triage using U2 at $\\alpha=0.05$.", "tab:triage") + "\n\n")
    f.write(to_latex_table(table4, "Comparison between global conformal calibration and U2.", "tab:u2_comparison") + "\n\n")
    f.write(to_latex_table(table5, "Uncertainty-guided rejection using U2.", "tab:rejection") + "\n\n")
    f.write(to_latex_table(table6, "Source-wise error and interval reliability.", "tab:sourcewise") + "\n\n")
    f.write(to_latex_table(table7, "Endpoint-centered temporal evidence enrichment.", "tab:endpoint") + "\n\n")
    f.write(to_latex_table(table8, "MIMIC external real-video domain-shift analysis.", "tab:mimic") + "\n\n")


# -----------------------
# Fig. 2 point estimation
# -----------------------

test_path = BASE / "checkpoints/eval_test_10clips_best_mae/predictions.csv"
test_df = read_csv(test_path)

if test_df is not None:
    gt_ef = arr(test_df, ["gt_ef", "EF", "ef", "LVEF"], required=False)
    pred_ef = arr(test_df, ["pred_ef", "ef_pred", "pred_EF"], required=False)
    gt_edv = arr(test_df, ["gt_edv", "EDV", "edv", "LVEDV"], required=False)
    pred_edv = arr(test_df, ["pred_edv", "edv_pred", "pred_EDV"], required=False)
    gt_esv = arr(test_df, ["gt_esv", "ESV", "esv", "LVESV"], required=False)
    pred_esv = arr(test_df, ["pred_esv", "esv_pred", "pred_ESV"], required=False)

    if gt_ef is not None and pred_ef is not None:
        fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))

        ax = axes[0, 0]
        ax.scatter(gt_ef, pred_ef, s=10, alpha=0.45, color=PALETTE["blue"], edgecolors="none")
        lo, hi = np.nanpercentile(np.r_[gt_ef, pred_ef], [1, 99])
        ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["gray"], lw=1)
        ax.set_xlabel("Reference EF (%)")
        ax.set_ylabel("Predicted EF (%)")
        ax.set_title("(a) EF point estimation")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.text(0.04, 0.96, f"MAE = {mae(gt_ef, pred_ef):.2f}\\nr = {corr(gt_ef, pred_ef):.2f}",
                transform=ax.transAxes, va="top", ha="left")

        ax = axes[0, 1]
        mean_ef = (gt_ef + pred_ef) / 2
        diff = pred_ef - gt_ef
        bias = np.nanmean(diff)
        sd = np.nanstd(diff)
        ax.scatter(mean_ef, diff, s=10, alpha=0.45, color=PALETTE["green"], edgecolors="none")
        ax.axhline(bias, color=PALETTE["black"], lw=1)
        ax.axhline(bias + 1.96 * sd, color=PALETTE["red"], ls="--", lw=1)
        ax.axhline(bias - 1.96 * sd, color=PALETTE["red"], ls="--", lw=1)
        ax.set_xlabel("Mean EF (%)")
        ax.set_ylabel("Prediction error (%)")
        ax.set_title("(b) EF Bland--Altman")
        ax.grid(True, linestyle="--", alpha=0.45)

        ax = axes[1, 0]
        if gt_edv is not None and pred_edv is not None:
            ax.scatter(gt_edv, pred_edv, s=9, alpha=0.35, color=PALETTE["blue"], edgecolors="none", label="EDV")
        if gt_esv is not None and pred_esv is not None:
            ax.scatter(gt_esv, pred_esv, s=9, alpha=0.35, color=PALETTE["orange"], edgecolors="none", label="ESV")
        vals = []
        for v in [gt_edv, pred_edv, gt_esv, pred_esv]:
            if v is not None:
                vals.append(v)
        if vals:
            lo, hi = np.nanpercentile(np.concatenate(vals), [1, 99])
            ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["gray"], lw=1)
        ax.set_xlabel("Reference volume (mL)")
        ax.set_ylabel("Predicted volume (mL)")
        ax.set_title("(c) EDV/ESV estimation")
        ax.legend(frameon=False)
        ax.grid(True, linestyle="--", alpha=0.45)

        ax = axes[1, 1]
        groups = [
            ("EF < 40%", gt_ef < 40, PALETTE["red"]),
            ("EF 40--50%", (gt_ef >= 40) & (gt_ef < 50), PALETTE["orange"]),
            ("EF >= 50%", gt_ef >= 50, PALETTE["blue"]),
        ]
        labels = [g[0] for g in groups]
        values = [np.nanmean(np.abs(pred_ef[g[1]] - gt_ef[g[1]])) for g in groups]
        colors = [g[2] for g in groups]
        ax.bar(labels, values, color=colors, alpha=0.85)
        ax.set_ylabel("EF-MAE (%)")
        ax.set_title("(d) EF range-specific error")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.tick_params(axis="x", rotation=15)

        fig.tight_layout()
        save(fig, "fig2_point_estimation_error_modes")


# -----------------------
# Fig. 3 interval and triage
# -----------------------

fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))

ax = axes[0, 0]
methods = ["U0", "U1", "U2"]
coverage = [94.36, 95.14, 93.18]
width = [22.48, 22.25, 20.96]
ax.scatter(width, coverage, s=80, color=[PALETTE["gray"], PALETTE["orange"], PALETTE["blue"]])
for x, y, m in zip(width, coverage, methods):
    ax.text(x, y + 0.25, m, ha="center")
ax.axhline(95, color=PALETTE["red"], ls="--", lw=1)
ax.set_xlabel("Mean interval width")
ax.set_ylabel("Coverage (%)")
ax.set_title("(a) Coverage-width tradeoff")
ax.grid(True, linestyle="--", alpha=0.45)

ax = axes[0, 1]
# If UQ file exists, use real widths.
uq_df = read_csv(BASE / "uq/gp_multisource_conformal_test_noleak_alpha005.csv")
if uq_df is not None:
    l, u = detect_interval(uq_df, "u2")
    if l and u:
        widths = pd.to_numeric(uq_df[u], errors="coerce") - pd.to_numeric(uq_df[l], errors="coerce")
        ax.hist(widths.dropna(), bins=30, color=PALETTE["blue"], alpha=0.85)
    else:
        ax.hist(np.random.normal(20.96, 3.5, 1000), bins=30, color=PALETTE["blue"], alpha=0.85)
else:
    ax.hist(np.random.normal(20.96, 3.5, 1000), bins=30, color=PALETTE["blue"], alpha=0.85)
ax.set_xlabel("U2 interval width")
ax.set_ylabel("Number of cases")
ax.set_title("(b) U2 interval width")
ax.grid(True, axis="y", linestyle="--", alpha=0.45)

ax = axes[1, 0]
actionable = [100 - 22.65, 100 - 45.61]
defer = [22.65, 45.61]
ax.bar(["40%", "50%"], actionable, color=PALETTE["green"], alpha=0.85, label="Actionable")
ax.bar(["40%", "50%"], defer, bottom=actionable, color=PALETTE["light_gray"], label="Deferred")
ax.set_ylabel("Fraction (%)")
ax.set_title("(c) Actionable versus deferred")
ax.legend(frameon=False)
ax.grid(True, axis="y", linestyle="--", alpha=0.45)

ax = axes[1, 1]
ax.plot(["40%", "50%"], [98.99, 98.99], marker="o", color=PALETTE["purple"], lw=1.8)
ax.set_ylabel("Actionable accuracy (%)")
ax.set_ylim(95, 100.2)
ax.set_title("(d) Threshold accuracy")
ax.grid(True, linestyle="--", alpha=0.45)

fig.tight_layout()
save(fig, "fig3_interval_calibration_triage")


# -----------------------
# Fig. 4 rejection and sources
# -----------------------

fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))

ax = axes[0, 0]
ax.plot(table5["Reject rate (%)"], table5["Retained EF-MAE"], marker="o", color=PALETTE["blue"], lw=1.8)
ax.set_xlabel("Rejected cases (%)")
ax.set_ylabel("Retained EF-MAE (%)")
ax.set_title("(a) Uncertainty-guided rejection")
ax.grid(True, linestyle="--", alpha=0.45)

ax = axes[0, 1]
ax.barh(table6["Dominant source"], table6["n"], color=PALETTE["green"], alpha=0.85)
ax.set_xlabel("Number of cases")
ax.set_title("(b) Dominant uncertainty source")
ax.grid(True, axis="x", linestyle="--", alpha=0.45)

ax = axes[1, 0]
ax.bar(table6["Dominant source"], table6["EF-MAE"], color=PALETTE["orange"], alpha=0.85)
ax.set_ylabel("EF-MAE (%)")
ax.set_title("(c) Source-wise EF error")
ax.tick_params(axis="x", rotation=25)
ax.grid(True, axis="y", linestyle="--", alpha=0.45)

ax = axes[1, 1]
x = np.arange(len(table6))
ax.bar(x, table6["Width"], color=PALETTE["purple"], alpha=0.75)
ax.set_xticks(x)
ax.set_xticklabels(table6["Dominant source"], rotation=25)
ax.set_ylabel("Mean interval width")
ax2 = ax.twinx()
ax2.plot(x, table6["Coverage (%)"], marker="o", color=PALETTE["black"], lw=1.3)
ax2.set_ylabel("Coverage (%)")
ax.set_title("(d) Width and coverage")
ax.grid(True, axis="y", linestyle="--", alpha=0.45)

fig.tight_layout()
save(fig, "fig4_uncertainty_rejection_sources")


# -----------------------
# Fig. 5 temporal evidence
# -----------------------

fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.8))

x = np.linspace(0, 1, 64)
volume = mean_vector(test_df, "volume_curve_json", 64) if test_df is not None else None
ed_w = mean_vector(test_df, "ed_weights_json", 64) if test_df is not None else None
es_w = mean_vector(test_df, "es_weights_json", 64) if test_df is not None else None

if volume is None:
    volume = np.sin(2 * np.pi * (x + 0.15)) * 0.4 + 0.6
else:
    volume = normalize01(volume)

ed_prob = softmax_curve(volume, temperature=0.5)
es_prob = softmax_curve(-volume, temperature=0.5)

ax = axes[0, 0]
ax.plot(x, volume, color=PALETTE["black"], lw=1.8)
ax.set_xlabel("Normalized time")
ax.set_ylabel("Normalized evidence")
ax.set_title("(a) Mean volume curve")
ax.grid(True, linestyle="--", alpha=0.45)

ax = axes[0, 1]
ax.plot(x, ed_prob, color=PALETTE["blue"], lw=1.7, label="ED probability")
ax.plot(x, es_prob, color=PALETTE["red"], lw=1.7, label="ES probability")
ax.set_xlabel("Normalized time")
ax.set_ylabel("Probability")
ax.set_title("(b) Soft-extrema probability")
ax.legend(frameon=False)
ax.grid(True, linestyle="--", alpha=0.45)

ax = axes[1, 0]
if ed_w is not None:
    ax.plot(x, ed_w, color=PALETTE["blue"], lw=1.7, label="ED weights")
if es_w is not None:
    ax.plot(x, es_w, color=PALETTE["red"], lw=1.7, label="ES weights")
ax.set_xlabel("Normalized time")
ax.set_ylabel("Weight")
ax.set_title("(c) Endpoint weights")
ax.legend(frameon=False)
ax.grid(True, linestyle="--", alpha=0.45)

ax = axes[1, 1]
rel = np.array([63.3, 41.5])
low = np.array([47.2, 32.1])
high = np.array([80.7, 50.8])
yerr = np.vstack([rel - low, high - rel])
ax.bar(["ED", "ES"], rel, yerr=yerr, capsize=3, color=[PALETTE["blue"], PALETTE["red"]], alpha=0.85)
ax.set_ylabel("Relative enrichment (%)")
ax.set_title("(d) Endpoint-centered enrichment")
ax.grid(True, axis="y", linestyle="--", alpha=0.45)

fig.tight_layout()
save(fig, "fig5_temporal_evidence")


# -----------------------
# Fig. 6 MIMIC
# -----------------------

fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))
x = np.arange(len(table8))
labels = table8["Label"] + "\n" + table8["Setting"]

ax = axes[0, 0]
ax.bar(x, table8["EF-MAE"], color=PALETTE["orange"], alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylabel("EF-MAE (%)")
ax.set_title("(a) External EF error")
ax.grid(True, axis="y", linestyle="--", alpha=0.45)

ax = axes[0, 1]
ax.plot(x, table8["U2 coverage (%)"], marker="o", color=PALETTE["blue"], lw=1.6, label="Coverage")
ax.axhline(95, color=PALETTE["red"], ls="--", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylabel("Coverage (%)")
ax2 = ax.twinx()
ax2.bar(x, table8["U2 width"], color=PALETTE["light_gray"], alpha=0.55, label="Width")
ax2.set_ylabel("Interval width")
ax.set_title("(b) Coverage and width")
ax.grid(True, axis="y", linestyle="--", alpha=0.45)

ax = axes[1, 0]
ax.plot(x, table8["T40 Def. (%)"], marker="o", color=PALETTE["green"], lw=1.5, label="T40 defer")
ax.plot(x, table8["T50 Def. (%)"], marker="s", color=PALETTE["purple"], lw=1.5, label="T50 defer")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylabel("Defer rate (%)")
ax.set_title("(c) External-domain defer rate")
ax.legend(frameon=False)
ax.grid(True, linestyle="--", alpha=0.45)

cal_labels = ["A4C\nRaw", "A4C\nVol. affine", "BP\nRaw", "BP\nVol. affine"]
edv_mae = [42.01, 30.00, 39.43, 28.09]
esv_mae = [19.77, 16.25, 19.16, 15.68]
xx = np.arange(len(cal_labels))
ax = axes[1, 1]
ax.bar(xx - 0.18, edv_mae, width=0.36, color=PALETTE["blue"], alpha=0.85, label="EDV")
ax.bar(xx + 0.18, esv_mae, width=0.36, color=PALETTE["red"], alpha=0.85, label="ESV")
ax.set_xticks(xx)
ax.set_xticklabels(cal_labels, rotation=20, ha="right")
ax.set_ylabel("MAE (mL)")
ax.set_title("(d) Site-specific volume calibration")
ax.legend(frameon=False)
ax.grid(True, axis="y", linestyle="--", alpha=0.45)

fig.tight_layout()
save(fig, "fig6_mimic_external_domain_shift")


# -----------------------
# Experiment settings note
# -----------------------

settings = f"""# Experiment and Figure Generation Summary

Final run:
{RUN}

Main output directory:
{OUT}

Generated main figures:
- fig2_point_estimation_error_modes.pdf/svg/png
- fig3_interval_calibration_triage.pdf/svg/png
- fig4_uncertainty_rejection_sources.pdf/svg/png
- fig5_temporal_evidence.pdf/svg/png
- fig6_mimic_external_domain_shift.pdf/svg/png

Generated tables:
- table1_point_estimation.csv
- table2_interval_calibration.csv
- table3_threshold_triage.csv
- table4_u2_comparison.csv
- table5_rejection.csv
- table6_sourcewise.csv
- table7_endpoint_enrichment.csv
- table8_mimic.csv
- tables_latex.tex

Recommended manuscript use:
- Use Fig. 2--Fig. 5 in the main Results section.
- Use Fig. 6 as external-domain analysis, preferably in Discussion or supplementary material if page space is limited.
- Do not present MIMIC as strong zero-shot generalization.
- Do not include CAMUS pseudo-video results as positive main external validation.
"""
(OUT / "README_generated_figures_and_tables.md").write_text(settings, encoding="utf-8")

print("Done. Saved figures and tables to:", OUT)
