from __future__ import annotations

import argparse
import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def setup_ieee_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.titlesize": 9,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "patch.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
    })


def save_fig(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(f"[saved] {out_dir / (name + '.pdf')}")


def panel_label(ax, label: str):
    ax.text(
        -0.12, 1.06, label,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontweight="bold",
        fontsize=9,
    )


def to_num(s):
    return pd.to_numeric(s, errors="coerce")


def mae(gt, pred):
    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ok = np.isfinite(gt) & np.isfinite(pred)
    return float(np.mean(np.abs(gt[ok] - pred[ok]))) if ok.any() else np.nan


def sem(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) <= 1:
        return np.nan
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def ef_bucket(gt_ef):
    gt_ef = np.asarray(gt_ef, dtype=float)
    out = np.full(gt_ef.shape, "Preserved\n≥50%", dtype=object)
    out[gt_ef < 40] = "Reduced\n<40%"
    out[(gt_ef >= 40) & (gt_ef < 50)] = "Borderline\n40–50%"
    return out


def parse_list_cell(x):
    if pd.isna(x):
        return None
    if isinstance(x, list):
        return x
    try:
        y = ast.literal_eval(str(x))
        if isinstance(y, list):
            return y
    except Exception:
        return None
    return None


def find_interval_cols(df):
    candidates = [
        ("nested_ef_interval_low", "nested_ef_interval_high"),
        ("ef_interval_low", "ef_interval_high"),
        ("interval_low", "interval_high"),
        ("lower", "upper"),
        ("low", "high"),
    ]
    for lo, hi in candidates:
        if lo in df.columns and hi in df.columns:
            return lo, hi

    lows = [c for c in df.columns if "low" in c.lower() and "ef" in c.lower()]
    highs = [c for c in df.columns if "high" in c.lower() and "ef" in c.lower()]
    if lows and highs:
        return lows[0], highs[0]
    return None, None


def make_fig2_point_estimation(test_df: pd.DataFrame, out_dir: Path):
    fig, axs = plt.subplots(2, 2, figsize=(7.16, 5.15), constrained_layout=True)

    gt_ef = to_num(test_df["gt_ef"]).to_numpy(float)
    pred_ef = to_num(test_df["pred_ef"]).to_numpy(float)
    ok = np.isfinite(gt_ef) & np.isfinite(pred_ef)
    gt_ef = gt_ef[ok]
    pred_ef = pred_ef[ok]

    # A. EF density scatter
    ax = axs[0, 0]
    lim = [
        min(np.nanmin(gt_ef), np.nanmin(pred_ef)) - 2,
        max(np.nanmax(gt_ef), np.nanmax(pred_ef)) + 2,
    ]
    hb = ax.hexbin(gt_ef, pred_ef, gridsize=38, cmap="Greys", mincnt=1, linewidths=0)
    fig.colorbar(hb, ax=ax, label="Count")
    ax.plot(lim, lim, color="black", linewidth=0.8)
    ax.axvline(40, color="0.25", linestyle=":", linewidth=0.8)
    ax.axhline(40, color="0.25", linestyle=":", linewidth=0.8)
    ax.axvline(50, color="0.45", linestyle=":", linewidth=0.8)
    ax.axhline(50, color="0.45", linestyle=":", linewidth=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Reference EF (%)")
    ax.set_ylabel("Predicted EF (%)")
    ax.set_title("EF density scatter")
    ax.text(0.04, 0.92, f"MAE={mae(gt_ef, pred_ef):.2f}", transform=ax.transAxes)
    panel_label(ax, "a")

    # B. Bland-Altman
    ax = axs[0, 1]
    mean_ef = (gt_ef + pred_ef) / 2
    diff = pred_ef - gt_ef
    bias = np.nanmean(diff)
    sd = np.nanstd(diff)
    ax.scatter(mean_ef, diff, s=5, color="0.2", alpha=0.28, linewidths=0)
    ax.axhline(bias, color="black", linewidth=0.8, label=f"Bias={bias:.2f}")
    ax.axhline(bias + 1.96 * sd, color="0.35", linestyle="--", linewidth=0.8)
    ax.axhline(bias - 1.96 * sd, color="0.35", linestyle="--", linewidth=0.8)

    bins = np.linspace(np.nanmin(mean_ef), np.nanmax(mean_ef), 12)
    centers, meds = [], []
    for i in range(len(bins) - 1):
        m = (mean_ef >= bins[i]) & (mean_ef < bins[i + 1])
        if m.sum() >= 15:
            centers.append((bins[i] + bins[i + 1]) / 2)
            meds.append(np.nanmedian(diff[m]))
    if centers:
        ax.plot(centers, meds, color="black", linewidth=1.0, label="Binned median")
    ax.set_xlabel("Mean EF (%)")
    ax.set_ylabel("Prediction − reference EF (%)")
    ax.set_title("Bland–Altman residuals")
    ax.legend(frameon=False, loc="upper right")
    panel_label(ax, "b")

    # C. EDV/ESV scatter
    ax = axs[1, 0]
    gt_edv = to_num(test_df["gt_edv"]).to_numpy(float)
    pred_edv = to_num(test_df["pred_edv"]).to_numpy(float)
    gt_esv = to_num(test_df["gt_esv"]).to_numpy(float)
    pred_esv = to_num(test_df["pred_esv"]).to_numpy(float)

    ax.scatter(gt_edv, pred_edv, s=5, color="0.15", alpha=0.25, linewidths=0, label=f"EDV MAE={mae(gt_edv, pred_edv):.2f}")
    ax.scatter(gt_esv, pred_esv, s=5, color="0.55", alpha=0.25, linewidths=0, marker="s", label=f"ESV MAE={mae(gt_esv, pred_esv):.2f}")
    vmin = np.nanmin([gt_edv, pred_edv, gt_esv, pred_esv])
    vmax = np.nanmax([gt_edv, pred_edv, gt_esv, pred_esv])
    ax.plot([vmin, vmax], [vmin, vmax], color="black", linewidth=0.8)
    ax.set_xlabel("Reference volume (mL)")
    ax.set_ylabel("Predicted volume (mL)")
    ax.set_title("Structured volume estimates")
    ax.legend(frameon=False, loc="upper left")
    panel_label(ax, "c")

    # D. EF bucket error distribution
    ax = axs[1, 1]
    bucket = ef_bucket(gt_ef)
    abs_err = np.abs(pred_ef - gt_ef)
    order = ["Reduced\n<40%", "Borderline\n40–50%", "Preserved\n≥50%"]
    vals = [abs_err[bucket == b] for b in order]

    bp = ax.boxplot(vals, widths=0.55, showfliers=False, patch_artist=True)
    for patch, hatch in zip(bp["boxes"], ["///", "\\\\\\", "xx"]):
        patch.set_facecolor("white")
        patch.set_edgecolor("black")
        patch.set_hatch(hatch)
    for item in bp["medians"]:
        item.set_color("black")

    rng = np.random.RandomState(3407)
    for i, v in enumerate(vals, start=1):
        vv = v[np.isfinite(v)]
        if len(vv) > 250:
            vv = rng.choice(vv, size=250, replace=False)
        x = i + rng.uniform(-0.18, 0.18, size=len(vv))
        ax.scatter(x, vv, s=4, color="0.25", alpha=0.22, linewidths=0)

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(order)
    ax.set_ylabel("|EF error| (%)")
    ax.set_title("Error distribution by EF range")
    panel_label(ax, "d")

    save_fig(fig, out_dir, "fig2_echonet_point_estimation")


def make_fig3_structural_ablation(out_dir: Path):
    df = pd.DataFrame([
        {"Model": "Pooled", "EDV": 15.83, "ESV": 8.69, "SV": 9.30, "EF": 4.41, "BucketAcc": 86.05, "HFrEFMiss": 36.25, "B2N": 51.20},
        {"Model": "Curve", "EDV": 15.74, "ESV": 8.46, "SV": 9.54, "EF": 4.45, "BucketAcc": 85.89, "HFrEFMiss": 38.75, "B2N": 56.80},
        {"Model": "Endpoint", "EDV": 16.19, "ESV": 8.95, "SV": 9.57, "EF": 4.49, "BucketAcc": 85.34, "HFrEFMiss": 38.13, "B2N": 53.60},
        {"Model": "Full fusion", "EDV": 15.44, "ESV": 8.37, "SV": 9.14, "EF": 4.30, "BucketAcc": 86.76, "HFrEFMiss": 30.63, "B2N": 49.60},
    ])

    fig, axs = plt.subplots(2, 2, figsize=(7.16, 5.1), constrained_layout=True)
    hatches = ["///", "\\\\\\", "xx", ""]
    colors = ["white", "0.85", "0.65", "0.15"]

    # A. multi-metric MAE
    ax = axs[0, 0]
    metrics = ["EDV", "ESV", "SV", "EF"]
    x = np.arange(len(metrics))
    width = 0.18
    for i, (_, row) in enumerate(df.iterrows()):
        ax.bar(
            x + (i - 1.5) * width,
            [row[m] for m in metrics],
            width=width,
            color=colors[i],
            edgecolor="black",
            hatch=hatches[i],
            label=row["Model"],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["EDV", "ESV", "SV", "EF"])
    ax.set_ylabel("MAE")
    ax.set_title("Volumetric and EF errors")
    ax.legend(frameon=False, ncol=2)
    panel_label(ax, "a")

    # B. EF-MAE
    ax = axs[0, 1]
    for i, row in df.iterrows():
        ax.bar(i, row["EF"], color=colors[i], edgecolor="black", hatch=hatches[i])
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Model"], rotation=20, ha="right")
    ax.set_ylabel("EF-MAE")
    ax.set_title("Average EF error")
    panel_label(ax, "b")

    # C. HFrEF miss
    ax = axs[1, 0]
    for i, row in df.iterrows():
        ax.bar(i, row["HFrEFMiss"], color=colors[i], edgecolor="black", hatch=hatches[i])
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Model"], rotation=20, ha="right")
    ax.set_ylabel("Miss rate (%)")
    ax.set_title("HFrEF miss rate")
    panel_label(ax, "c")

    # D. borderline to normal
    ax = axs[1, 1]
    for i, row in df.iterrows():
        ax.bar(i, row["B2N"], color=colors[i], edgecolor="black", hatch=hatches[i])
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Model"], rotation=20, ha="right")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Borderline-to-normal error")
    panel_label(ax, "d")

    save_fig(fig, out_dir, "fig3_structural_ablation")


def make_fig4_calibration(run_dir: Path, out_dir: Path):
    nested_path = run_dir / "uq_nested" / "table_nested_vs_original.csv"
    if not nested_path.exists():
        print(f"[skip] missing {nested_path}")
        return

    nested = pd.read_csv(nested_path)
    nested = nested[nested["method"].astype(str).str.contains("nested", na=False)].copy()
    nested["alpha"] = pd.to_numeric(nested["alpha"], errors="coerce")

    # Original U2 values from the paper table / main calibration result.
    original_u2 = pd.DataFrame([
        {"method": "Original U2", "alpha": 0.05, "coverage": 0.9318, "mean_width": 20.96},
        {"method": "Original U2", "alpha": 0.10, "coverage": 0.8707, "mean_width": 16.68},
    ])

    fig, axs = plt.subplots(2, 2, figsize=(7.16, 5.15), constrained_layout=True)

    # A. coverage-width scatter
    ax = axs[0, 0]
    for _, r in original_u2.iterrows():
        ax.scatter(r["mean_width"], r["coverage"] * 100, s=42, marker="s", facecolor="white", edgecolor="black")
        ax.text(r["mean_width"] + 0.15, r["coverage"] * 100, f"U2 α={r['alpha']:.2f}", va="center")

    for _, r in nested.iterrows():
        ax.scatter(r["mean_width"], r["coverage"] * 100, s=42, marker="o", facecolor="0.35", edgecolor="black")
        ax.text(r["mean_width"] + 0.15, r["coverage"] * 100, f"Nested α={float(r['alpha']):.2f}", va="center")

    ax.axhline(95, color="0.2", linestyle="--", linewidth=0.8)
    ax.axhline(90, color="0.5", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Mean interval width (EF points)")
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Coverage–width trade-off")
    panel_label(ax, "a")

    # B. interval width distributions
    ax = axs[0, 1]
    for alpha, label, ls in [(0.05, "Nested α=0.05", "-"), (0.10, "Nested α=0.10", "--")]:
        suffix = f"alpha{int(alpha * 1000):03d}"
        p = run_dir / "uq_nested" / f"nested_conformal_{suffix}.csv"
        if p.exists():
            d = pd.read_csv(p)
            if "nested_interval_width" in d.columns:
                w = to_num(d["nested_interval_width"]).dropna().to_numpy(float)
            else:
                lo, hi = find_interval_cols(d)
                w = (to_num(d[hi]) - to_num(d[lo])).dropna().to_numpy(float) if lo and hi else np.array([])
            if len(w):
                ax.hist(w, bins=35, density=True, histtype="step", linewidth=1.1, linestyle=ls, color="black", label=label)
    ax.set_xlabel("Interval width (EF points)")
    ax.set_ylabel("Density")
    ax.set_title("Nested interval width")
    ax.legend(frameon=False)
    panel_label(ax, "b")

    # C. actionable vs deferred
    ax = axs[1, 0]
    row = nested[nested["alpha"].round(2) == 0.10]
    if len(row) == 0:
        row = nested.iloc[[0]]
    row = row.iloc[0]
    thresholds = ["T40", "T50"]
    defer = np.array([row.get("T40_defer_rate", np.nan), row.get("T50_defer_rate", np.nan)], dtype=float)
    actionable = 1 - defer
    x = np.arange(2)
    ax.bar(x, actionable * 100, color="white", edgecolor="black", hatch="///", label="Actionable")
    ax.bar(x, defer * 100, bottom=actionable * 100, color="0.65", edgecolor="black", hatch="\\\\\\", label="Deferred")
    ax.set_xticks(x)
    ax.set_xticklabels(["EF<40", "EF<50"])
    ax.set_ylabel("Fraction (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Threshold-aware reporting")
    ax.legend(frameon=False, loc="upper right")
    panel_label(ax, "c")

    # D. subgroup coverage
    ax = axs[1, 1]
    subgroups = ["coverage_low", "coverage_mid", "coverage_preserved"]
    labels = ["Reduced", "Borderline", "Preserved"]
    x = np.arange(len(labels))
    width = 0.35
    for j, alpha in enumerate([0.05, 0.10]):
        rr = nested[nested["alpha"].round(2) == alpha]
        if len(rr):
            vals = [float(rr.iloc[0].get(c, np.nan)) * 100 for c in subgroups]
            ax.bar(x + (j - 0.5) * width, vals, width=width, color=["white", "0.6"][j], edgecolor="black", hatch=["///", "\\\\\\"][j], label=f"α={alpha:.2f}")
    ax.axhline(90, color="0.4", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Coverage by EF range")
    ax.legend(frameon=False)
    panel_label(ax, "d")

    save_fig(fig, out_dir, "fig4_calibration_nested_threshold")


def make_fig5_reliability(test_df: pd.DataFrame, out_dir: Path):
    df = test_df.copy()
    gt = to_num(df["gt_ef"])
    pred = to_num(df["pred_ef"])
    df["_abs_err_ef"] = (pred - gt).abs()
    df["_hfrEF_gt"] = gt < 40
    df["_hfrEF_missed"] = (gt < 40) & (pred >= 40)

    min_dist = np.minimum((pred - 40).abs(), (pred - 50).abs())

    source_raw = pd.DataFrame(index=df.index)
    if "clip_ef_std" in df.columns:
        source_raw["Clip variability"] = to_num(df["clip_ef_std"])
    if "branch_disagreement" in df.columns or "self_curve_disagreement" in df.columns:
        source_raw["Branch disagreement"] = (
            to_num(df.get("branch_disagreement", 0)) + to_num(df.get("self_curve_disagreement", 0))
        )
    if "phase_attention_entropy" in df.columns:
        phase = to_num(df["phase_attention_entropy"])
        if "ed_weight_entropy" in df.columns:
            phase = phase + to_num(df["ed_weight_entropy"])
        if "es_weight_entropy" in df.columns:
            phase = phase + to_num(df["es_weight_entropy"])
        if "phase_confidence" in df.columns:
            phase = phase - to_num(df["phase_confidence"])
        source_raw["Phase uncertainty"] = phase
    if "volume_curve_smoothness" in df.columns:
        source_raw["Curve dynamics"] = to_num(df["volume_curve_smoothness"])
    source_raw["Threshold proximity"] = 1.0 / (min_dist + 1.0)

    source_rank = source_raw.rank(pct=True)
    df["_uncertainty_score"] = source_rank.mean(axis=1)
    df["_dominant_source"] = source_rank.idxmax(axis=1)

    fig, axs = plt.subplots(2, 2, figsize=(7.16, 5.1), constrained_layout=True)

    # A. rejection curve
    ax = axs[0, 0]
    ax2 = ax.twinx()
    fracs = np.arange(0, 0.31, 0.05)
    maes = []
    miss_rates = []
    for f in fracs:
        cutoff = df["_uncertainty_score"].quantile(1 - f)
        kept = df["_uncertainty_score"] <= cutoff
        maes.append(df.loc[kept, "_abs_err_ef"].mean())
        low = df.loc[kept & df["_hfrEF_gt"]]
        miss_rates.append(low["_hfrEF_missed"].mean() * 100 if len(low) else np.nan)

    ax.plot(fracs * 100, maes, marker="o", color="black", label="EF-MAE")
    ax2.plot(fracs * 100, miss_rates, marker="s", linestyle="--", color="0.45", label="HFrEF miss")
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("EF-MAE")
    ax2.set_ylabel("HFrEF miss rate (%)")
    ax.set_title("Uncertainty-guided rejection")
    panel_label(ax, "a")

    # B. dominant source distribution
    ax = axs[0, 1]
    dist = df["_dominant_source"].value_counts(normalize=True).sort_values(ascending=True) * 100
    ax.barh(np.arange(len(dist)), dist.values, color="white", edgecolor="black", hatch="///")
    ax.set_yticks(np.arange(len(dist)))
    ax.set_yticklabels(dist.index)
    ax.set_xlabel("Cases (%)")
    ax.set_title("Dominant uncertainty source")
    panel_label(ax, "b")

    # C. source-wise EF-MAE and sigma
    ax = axs[1, 0]
    sources = list(dist.index)
    ef_mae = [df.loc[df["_dominant_source"] == s, "_abs_err_ef"].mean() for s in sources]
    if "sigma_ef" in df.columns:
        sigma = [to_num(df.loc[df["_dominant_source"] == s, "sigma_ef"]).mean() for s in sources]
    else:
        sigma = [df.loc[df["_dominant_source"] == s, "_uncertainty_score"].mean() for s in sources]

    x = np.arange(len(sources))
    width = 0.36
    ax.bar(x - width / 2, ef_mae, width=width, color="white", edgecolor="black", hatch="///", label="EF-MAE")
    ax.bar(x + width / 2, sigma, width=width, color="0.65", edgecolor="black", hatch="\\\\\\", label="Mean sigma")
    ax.set_xticks(x)
    ax.set_xticklabels(sources, rotation=25, ha="right")
    ax.set_ylabel("Value")
    ax.set_title("Source-wise error and scale")
    ax.legend(frameon=False)
    panel_label(ax, "c")

    # D. normalized heatmap
    ax = axs[1, 1]
    metric_rows = []
    for s in sources:
        sub = df[df["_dominant_source"] == s]
        metric_rows.append({
            "Source": s,
            "EDV-MAE": mae(to_num(sub["gt_edv"]), to_num(sub["pred_edv"])) if "gt_edv" in sub and "pred_edv" in sub else np.nan,
            "ESV-MAE": mae(to_num(sub["gt_esv"]), to_num(sub["pred_esv"])) if "gt_esv" in sub and "pred_esv" in sub else np.nan,
            "EF-MAE": sub["_abs_err_ef"].mean(),
            "Sigma": to_num(sub["sigma_ef"]).mean() if "sigma_ef" in sub else sub["_uncertainty_score"].mean(),
            "n%": len(sub) / len(df) * 100,
        })
    hm = pd.DataFrame(metric_rows).set_index("Source")
    vals = hm.to_numpy(float)
    vals_norm = vals.copy()
    for j in range(vals.shape[1]):
        col = vals[:, j]
        mn, mx = np.nanmin(col), np.nanmax(col)
        vals_norm[:, j] = (col - mn) / (mx - mn + 1e-9)
    im = ax.imshow(vals_norm, aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(np.arange(hm.shape[1]))
    ax.set_xticklabels(hm.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(hm.shape[0]))
    ax.set_yticklabels(hm.index)
    ax.set_title("Source-wise reliability profile")
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            ax.text(j, i, f"{hm.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6)
    panel_label(ax, "d")

    save_fig(fig, out_dir, "fig5_prediction_derived_reliability")


def make_fig6_endpoint_evidence(test_df: pd.DataFrame, out_dir: Path):
    required = ["volume_curve_json", "ed_weights_json", "es_weights_json"]
    if not all(c in test_df.columns for c in required):
        print("[skip] endpoint figure: missing json columns")
        return

    volume_curves = []
    ed_weights = []
    es_weights = []
    sampled = []
    gt_ed = []
    gt_es = []

    for _, r in test_df.iterrows():
        vc = parse_list_cell(r.get("volume_curve_json"))
        ew = parse_list_cell(r.get("ed_weights_json"))
        sw = parse_list_cell(r.get("es_weights_json"))
        si = parse_list_cell(r.get("sampled_indices_json")) if "sampled_indices_json" in test_df.columns else None
        if vc is None or ew is None or sw is None:
            continue
        vc = np.asarray(vc, dtype=float)
        ew = np.asarray(ew, dtype=float)
        sw = np.asarray(sw, dtype=float)
        if len(vc) < 8 or len(ew) != len(sw):
            continue
        vc = (vc - np.nanmin(vc)) / (np.nanmax(vc) - np.nanmin(vc) + 1e-9)
        volume_curves.append(vc)
        ed_weights.append(ew)
        es_weights.append(sw)
        sampled.append(np.asarray(si, dtype=float) if si is not None else None)
        gt_ed.append(r.get("gt_ed_index", np.nan))
        gt_es.append(r.get("gt_es_index", np.nan))

    if not volume_curves:
        print("[skip] no valid endpoint evidence rows")
        return

    min_len = min(map(len, volume_curves))
    volume_mat = np.vstack([v[:min_len] for v in volume_curves])
    ed_mat = np.vstack([w[:min_len] for w in ed_weights if len(w) >= min_len])
    es_mat = np.vstack([w[:min_len] for w in es_weights if len(w) >= min_len])
    x = np.linspace(0, 1, min_len)

    fig, axs = plt.subplots(2, 2, figsize=(7.16, 5.1), constrained_layout=True)

    # A. volume curve
    ax = axs[0, 0]
    m = np.nanmean(volume_mat, axis=0)
    se = np.nanstd(volume_mat, axis=0) / np.sqrt(volume_mat.shape[0])
    ax.plot(x, m, color="black")
    ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color="0.8", linewidth=0)
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Normalized volume evidence")
    ax.set_title("Mean volume-evidence curve")
    panel_label(ax, "a")

    # B. ED/ES weights
    ax = axs[0, 1]
    ed_m = np.nanmean(ed_mat, axis=0)
    es_m = np.nanmean(es_mat, axis=0)
    ax.plot(x, ed_m, color="black", label="ED weights")
    ax.plot(x, es_m, color="0.45", linestyle="--", label="ES weights")
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Mean weight")
    ax.set_title("Soft endpoint weights")
    ax.legend(frameon=False)
    panel_label(ax, "b")

    # C. heatmap of ED weights
    ax = axs[1, 0]
    n_show = min(140, ed_mat.shape[0])
    rng = np.random.RandomState(3407)
    idx = rng.choice(np.arange(ed_mat.shape[0]), size=n_show, replace=False)
    heat = ed_mat[idx]
    im = ax.imshow(heat, aspect="auto", cmap="Greys")
    ax.set_xlabel("Temporal index")
    ax.set_ylabel("Sampled test cases")
    ax.set_title("ED endpoint-weight heatmap")
    panel_label(ax, "c")

    # D. endpoint enrichment
    ax = axs[1, 1]
    windows = np.array([0, 2, 4, 6, 8, 10], dtype=float)
    ed_enrich = []
    es_enrich = []
    for w in windows:
        er, sr = [], []
        for ew, sw, si, ge, gs in zip(ed_weights, es_weights, sampled, gt_ed, gt_es):
            if si is None or len(si) != len(ew):
                continue
            si = np.asarray(si, dtype=float)
            ew = np.asarray(ew, dtype=float)
            sw = np.asarray(sw, dtype=float)
            ge = float(ge) if pd.notna(ge) else np.nan
            gs = float(gs) if pd.notna(gs) else np.nan
            if np.isfinite(ge):
                mask = np.abs(si - ge) <= w
                if mask.any() and np.nanmean(ew) > 0:
                    er.append(np.nanmean(ew[mask]) / (np.nanmean(ew) + 1e-9))
            if np.isfinite(gs):
                mask = np.abs(si - gs) <= w
                if mask.any() and np.nanmean(sw) > 0:
                    sr.append(np.nanmean(sw[mask]) / (np.nanmean(sw) + 1e-9))
        ed_enrich.append(np.nanmean(er) if er else np.nan)
        es_enrich.append(np.nanmean(sr) if sr else np.nan)

    ax.plot(windows, ed_enrich, marker="o", color="black", label="ED")
    ax.plot(windows, es_enrich, marker="s", color="0.45", linestyle="--", label="ES")
    ax.axhline(1.0, color="0.4", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Window around annotated endpoint (frames)")
    ax.set_ylabel("Weight enrichment")
    ax.set_title("Endpoint-centered enrichment")
    ax.legend(frameon=False)
    panel_label(ax, "d")

    save_fig(fig, out_dir, "fig6_endpoint_temporal_evidence")


def mimic_interval_metrics(csv_path: Path):
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    lo, hi = find_interval_cols(df)
    if lo is None or hi is None or "gt_ef" not in df.columns:
        return None
    low = to_num(df[lo]).to_numpy(float)
    high = to_num(df[hi]).to_numpy(float)
    gt = to_num(df["gt_ef"]).to_numpy(float)
    ok = np.isfinite(low) & np.isfinite(high) & np.isfinite(gt)
    if not ok.any():
        return None
    return {
        "coverage": float(np.mean((gt[ok] >= low[ok]) & (gt[ok] <= high[ok]))),
        "width": float(np.mean(high[ok] - low[ok])),
    }


def make_fig7_mimic_domain_shift(run_dir: Path, out_dir: Path):
    dirs = {
        "A4C": run_dir / "mimic_external_a4c_5clips",
        "BP": run_dir / "mimic_external_bp_5clips",
    }

    point_rows = []
    interval_rows = []
    pred_dfs = {}

    for label, d in dirs.items():
        pred_path = d / "predictions_external_test80.csv"
        if pred_path.exists():
            pred = pd.read_csv(pred_path)
            pred_dfs[label] = pred
            point_rows.append({
                "Label": label,
                "EF-MAE": mae(to_num(pred["gt_ef"]), to_num(pred["pred_ef"])) if "gt_ef" in pred and "pred_ef" in pred else np.nan,
                "EDV-MAE": mae(to_num(pred["gt_edv"]), to_num(pred["pred_edv"])) if "gt_edv" in pred and "pred_edv" in pred else np.nan,
                "ESV-MAE": mae(to_num(pred["gt_esv"]), to_num(pred["pred_esv"])) if "gt_esv" in pred and "pred_esv" in pred else np.nan,
            })

        for mode in ["zeroshot", "recal"]:
            m = mimic_interval_metrics(d / f"uq_mimic_{mode}_alpha005.csv")
            if m is not None:
                interval_rows.append({
                    "Label": label,
                    "Mode": mode,
                    "Coverage": m["coverage"] * 100,
                    "Width": m["width"],
                })

    if not point_rows and not interval_rows:
        print("[skip] no MIMIC rows found")
        return

    point_df = pd.DataFrame(point_rows)
    interval_df = pd.DataFrame(interval_rows)

    fig, axs = plt.subplots(2, 2, figsize=(7.16, 5.1), constrained_layout=True)

    # A. EF-MAE
    ax = axs[0, 0]
    x = np.arange(len(point_df))
    for i, r in point_df.iterrows():
        ax.bar(i, r["EF-MAE"], color=["white", "0.65"][i % 2], edgecolor="black", hatch=["///", "\\\\\\"][i % 2])
    ax.set_xticks(x)
    ax.set_xticklabels(point_df["Label"] if len(point_df) else [])
    ax.set_ylabel("EF-MAE")
    ax.set_title("External point estimation")
    panel_label(ax, "a")

    # B. coverage-width scatter
    ax = axs[0, 1]
    markers = {"zeroshot": "s", "recal": "o"}
    fills = {"A4C": "white", "BP": "0.45"}
    for _, r in interval_df.iterrows():
        ax.scatter(
            r["Width"], r["Coverage"],
            s=45,
            marker=markers.get(r["Mode"], "o"),
            facecolor=fills.get(r["Label"], "white"),
            edgecolor="black",
            label=f"{r['Label']} {r['Mode']}",
        )
        ax.text(r["Width"] + 0.2, r["Coverage"], f"{r['Label']} {r['Mode']}", va="center", fontsize=6)
    ax.axhline(95, color="0.25", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Mean interval width")
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Coverage–width under domain shift")
    panel_label(ax, "b")

    # C. interval width bars
    ax = axs[1, 0]
    if len(interval_df):
        labels = [f"{r.Label}\n{r.Mode}" for r in interval_df.itertuples()]
        for i, r in interval_df.iterrows():
            ax.bar(i, r["Width"], color="white" if r["Mode"] == "zeroshot" else "0.65", edgecolor="black", hatch="///" if r["Mode"] == "zeroshot" else "\\\\\\")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Mean width")
    ax.set_title("Recalibration cost")
    panel_label(ax, "c")

    # D. volume calibration scatter
    ax = axs[1, 1]
    plotted = False
    for label, pred in pred_dfs.items():
        if all(c in pred.columns for c in ["gt_edv", "pred_edv"]):
            ax.scatter(to_num(pred["gt_edv"]), to_num(pred["pred_edv"]), s=4, alpha=0.22, linewidths=0, color="0.15" if label == "A4C" else "0.55", label=f"{label} EDV")
            plotted = True
        if all(c in pred.columns for c in ["gt_esv", "pred_esv"]):
            ax.scatter(to_num(pred["gt_esv"]), to_num(pred["pred_esv"]), s=4, alpha=0.22, linewidths=0, marker="s", color="0.35" if label == "A4C" else "0.75", label=f"{label} ESV")
            plotted = True
    if plotted:
        vals = []
        for pred in pred_dfs.values():
            for c in ["gt_edv", "pred_edv", "gt_esv", "pred_esv"]:
                if c in pred.columns:
                    vals.extend(to_num(pred[c]).dropna().tolist())
        if vals:
            vmin, vmax = np.nanmin(vals), np.nanmax(vals)
            ax.plot([vmin, vmax], [vmin, vmax], color="black", linewidth=0.8)
    ax.set_xlabel("Reference volume")
    ax.set_ylabel("Predicted volume")
    ax.set_title("External volume calibration")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    panel_label(ax, "d")

    save_fig(fig, out_dir, "fig7_mimic_domain_shift")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run_dir",
        default="outputs/stage2_tim_v2_one_shot_tracing_fixed",
        help="Run directory containing predictions and result tables.",
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="Output directory for candidate figures.",
    )
    args = parser.parse_args()

    setup_ieee_style()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "ieee_candidate_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    test_pred = run_dir / "checkpoints" / "eval_test_10clips_best_mae" / "predictions.csv"
    if not test_pred.exists():
        raise FileNotFoundError(f"Missing TEST predictions: {test_pred}")

    test_df = pd.read_csv(test_pred)

    make_fig2_point_estimation(test_df, out_dir)
    make_fig3_structural_ablation(out_dir)
    make_fig4_calibration(run_dir, out_dir)
    make_fig5_reliability(test_df, out_dir)
    make_fig6_endpoint_evidence(test_df, out_dir)
    make_fig7_mimic_domain_shift(run_dir, out_dir)

    print("\nAll candidate figures saved to:")
    print(out_dir)


if __name__ == "__main__":
    main()
