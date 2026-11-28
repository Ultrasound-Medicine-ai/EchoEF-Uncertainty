import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


IEEE_COLORS = {
    "ed_prob": "#0072B2",      # blue
    "es_prob": "#D55E00",      # vermillion
    "ed_weights": "#009E73",   # green
    "es_weights": "#CC79A7",   # reddish purple
    "volume_curve": "#000000"  # black
}


def parse_vector(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        arr = np.asarray(x, dtype=float)
        return arr if arr.size >= 3 else None

    if pd.isna(x):
        return None

    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None

    for loader in (json.loads, ast.literal_eval):
        try:
            obj = loader(s)
            arr = np.asarray(obj, dtype=float)
            if arr.size >= 3:
                return arr
        except Exception:
            pass

    nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", s)
    if len(nums) >= 3:
        return np.asarray([float(v) for v in nums], dtype=float)

    return None


def resample_1d(y, n=64):
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.size == n:
        return y
    x_old = np.linspace(0, 1, y.size)
    x_new = np.linspace(0, 1, n)
    return np.interp(x_new, x_old, y)


def softmax_1d(x, temperature=0.5):
    x = np.asarray(x, dtype=float).reshape(-1)
    x = x - np.nanmean(x)
    s = np.nanstd(x)
    if s > 1e-8:
        x = x / s
    z = x / max(float(temperature), 1e-6)
    z = z - np.nanmax(z)
    e = np.exp(z)
    return e / np.maximum(np.sum(e), 1e-12)


def extract_phase_probs(phase_arr, ed_col=0, es_col=1):
    arr = np.asarray(phase_arr, dtype=float)

    # Case 1: [T, C], e.g. [T,2] or [T,3]
    if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] >= 2:
        ed = arr[:, ed_col]
        es = arr[:, es_col]
        return ed, es

    # Case 2: [C, T], e.g. [2,T] or [3,T]
    if arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] >= 2:
        ed = arr[ed_col, :]
        es = arr[es_col, :]
        return ed, es

    return None, None


def make_ed_es_prob_for_row(row, args):
    # 1) Existing ed_prob_json/es_prob_json
    if "ed_prob_json" in row.index and "es_prob_json" in row.index:
        ed = parse_vector(row["ed_prob_json"])
        es = parse_vector(row["es_prob_json"])
        if ed is not None and es is not None:
            return ed.reshape(-1), es.reshape(-1), "existing_ed_prob_json"

    # 2) phase_seq_json, if it is actually a 2D probability sequence
    if "phase_seq_json" in row.index:
        phase = parse_vector(row["phase_seq_json"])
        if phase is not None:
            ed, es = extract_phase_probs(
                phase,
                ed_col=args.phase_ed_col,
                es_col=args.phase_es_col,
            )
            if ed is not None and es is not None:
                return ed.reshape(-1), es.reshape(-1), "phase_seq_json"

    # 3) derive soft-extrema probabilities from real predicted volume curve
    if "volume_curve_json" in row.index:
        curve = parse_vector(row["volume_curve_json"])
        if curve is not None:
            curve = np.asarray(curve, dtype=float).reshape(-1)
            ed = softmax_1d(curve, temperature=args.temperature)
            es = softmax_1d(-curve, temperature=args.temperature)
            return ed, es, "volume_curve_soft_extrema"

    # 4) final fallback: endpoint weights are not curve-path probs, but can be used only as fallback
    if args.allow_weight_fallback:
        if "ed_weights_json" in row.index and "es_weights_json" in row.index:
            ed = parse_vector(row["ed_weights_json"])
            es = parse_vector(row["es_weights_json"])
            if ed is not None and es is not None:
                return ed.reshape(-1), es.reshape(-1), "endpoint_weights_fallback"

    return None, None, "missing"


def json_dump_1d(y):
    y = np.asarray(y, dtype=float).reshape(-1)
    return json.dumps([float(v) for v in y], ensure_ascii=False)


def normalize01(y):
    y = np.asarray(y, dtype=float)
    y = y - np.nanmin(y)
    m = np.nanmax(y)
    if m > 0:
        y = y / m
    return y


def collect_curve(df, col, n_points=64):
    curves = []
    for v in df[col]:
        arr = parse_vector(v)
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=float).reshape(-1)
        curves.append(resample_1d(arr, n=n_points))
    if not curves:
        return None
    return np.vstack(curves)


def plot_single(x, y, label, ylabel, color, out_base, normalize=False):
    yy = normalize01(y) if normalize else y

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(2.6, 1.75))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(x, yy, color=color, linewidth=1.8)
    ax.set_xlabel("Normalized time", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(label, fontsize=8)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    ax.tick_params(axis="both", labelsize=7, length=3, width=0.8)
    ax.set_xlim(0, 1)

    ymin = float(np.nanmin(yy))
    ymax = float(np.nanmax(yy))
    pad = max((ymax - ymin) * 0.12, 1e-4)
    ax.set_ylim(ymin - pad, ymax + pad)

    fig.tight_layout(pad=0.5)

    fig.savefig(out_base.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(out_base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def plot_combined(x, curves, out_base, normalize_volume=True):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    items = [
        ("volume_curve", "Volume curve", "Norm. evidence"),
        ("ed_prob", "ED Head / Soft-extrema → ED prob.", "Probability"),
        ("es_prob", "ES Head / Soft-extrema → ES prob.", "Probability"),
        ("ed_weights", "ED weights → ED Token", "Weight"),
        ("es_weights", "ES weights → ES Token", "Weight"),
    ]

    fig, axes = plt.subplots(len(items), 1, figsize=(3.45, 5.6), sharex=True)
    fig.patch.set_facecolor("white")

    for ax, (key, title, ylabel) in zip(axes, items):
        ax.set_facecolor("white")

        if key not in curves or curves[key] is None:
            ax.text(0.5, 0.5, "not saved", ha="center", va="center", fontsize=8)
            ax.set_axis_off()
            continue

        y = curves[key]
        if key == "volume_curve" and normalize_volume:
            y = normalize01(y)

        ax.plot(
            x,
            y,
            color=IEEE_COLORS[key],
            linewidth=1.7,
        )
        ax.set_ylabel(ylabel, fontsize=7)
        ax.set_title(title, fontsize=8, loc="left")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)

        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

        ax.tick_params(axis="both", labelsize=7, length=3, width=0.8)
        ax.set_xlim(0, 1)

        ymin = float(np.nanmin(y))
        ymax = float(np.nanmax(y))
        pad = max((ymax - ymin) * 0.12, 1e-4)
        ax.set_ylim(ymin - pad, ymax + pad)

    axes[-1].set_xlabel("Normalized time", fontsize=8)

    fig.tight_layout(h_pad=0.55)
    fig.savefig(out_base.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(out_base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_points", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--phase_ed_col", type=int, default=0)
    parser.add_argument("--phase_es_col", type=int, default=1)
    parser.add_argument("--allow_weight_fallback", action="store_true")
    parser.add_argument("--mode", choices=["mean", "case"], default="mean")
    parser.add_argument("--case_row", type=int, default=0)
    parser.add_argument("--normalize_volume", action="store_true")
    args = parser.parse_args()

    pred_path = Path(args.predictions_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(pred_path)

    ed_prob_json = []
    es_prob_json = []
    source_list = []

    n_ok = 0
    for _, row in df.iterrows():
        ed, es, source = make_ed_es_prob_for_row(row, args)

        if ed is None or es is None:
            ed_prob_json.append("")
            es_prob_json.append("")
            source_list.append(source)
            continue

        ed = resample_1d(ed, n=args.n_points)
        es = resample_1d(es, n=args.n_points)

        # For probability curves, keep non-negative and renormalize to sum 1
        ed = np.maximum(ed, 0)
        es = np.maximum(es, 0)
        ed = ed / np.maximum(ed.sum(), 1e-12)
        es = es / np.maximum(es.sum(), 1e-12)

        ed_prob_json.append(json_dump_1d(ed))
        es_prob_json.append(json_dump_1d(es))
        source_list.append(source)
        n_ok += 1

    df["ed_prob_json"] = ed_prob_json
    df["es_prob_json"] = es_prob_json
    df["ed_prob_source"] = source_list
    df["es_prob_source"] = source_list

    out_csv = out_dir / "predictions_with_ed_es_prob_json.csv"
    df.to_csv(out_csv, index=False)

    print("Saved:", out_csv)
    print("Valid ED/ES probability rows:", n_ok, "/", len(df))
    print("Source counts:")
    print(pd.Series(source_list).value_counts().to_string())

    # Plot curves
    x = np.linspace(0, 1, args.n_points)

    if args.mode == "mean":
        curves = {}

        for key, col in [
            ("ed_prob", "ed_prob_json"),
            ("es_prob", "es_prob_json"),
            ("ed_weights", "ed_weights_json"),
            ("es_weights", "es_weights_json"),
            ("volume_curve", "volume_curve_json"),
        ]:
            if col not in df.columns:
                curves[key] = None
                continue
            mat = collect_curve(df, col, n_points=args.n_points)
            curves[key] = None if mat is None else np.nanmean(mat, axis=0)

        suffix = "mean"

    else:
        row = df.loc[args.case_row]
        curves = {}
        for key, col in [
            ("ed_prob", "ed_prob_json"),
            ("es_prob", "es_prob_json"),
            ("ed_weights", "ed_weights_json"),
            ("es_weights", "es_weights_json"),
            ("volume_curve", "volume_curve_json"),
        ]:
            if col not in df.columns:
                curves[key] = None
                continue
            arr = parse_vector(row[col])
            curves[key] = None if arr is None else resample_1d(arr, n=args.n_points)
        suffix = f"case{args.case_row}"

    # Individual figures
    individual_info = {
        "ed_prob": ("ED prob.", "Probability"),
        "es_prob": ("ES prob.", "Probability"),
        "ed_weights": ("ED weights", "Weight"),
        "es_weights": ("ES weights", "Weight"),
        "volume_curve": ("Volume curve", "Norm. evidence"),
    }

    for key, y in curves.items():
        if y is None:
            continue

        yy = normalize01(y) if key == "volume_curve" and args.normalize_volume else y
        plot_single(
            x=x,
            y=yy,
            label=individual_info[key][0],
            ylabel=individual_info[key][1],
            color=IEEE_COLORS[key],
            out_base=out_dir / f"fig_ieee_{key}_{suffix}",
            normalize=False,
        )

    # Combined figure
    plot_combined(
        x=x,
        curves=curves,
        out_base=out_dir / f"fig_ieee_all_evidence_curves_{suffix}",
        normalize_volume=args.normalize_volume,
    )

    # Numeric curves
    curve_df = pd.DataFrame({"time": x})
    for key, y in curves.items():
        if y is not None:
            curve_df[key] = y
    curve_csv = out_dir / f"ieee_evidence_curves_{suffix}.csv"
    curve_df.to_csv(curve_csv, index=False)

    print("Saved figures to:", out_dir)
    print("Combined:")
    print(out_dir / f"fig_ieee_all_evidence_curves_{suffix}.png")
    print(out_dir / f"fig_ieee_all_evidence_curves_{suffix}.pdf")
    print(out_dir / f"fig_ieee_all_evidence_curves_{suffix}.svg")


if __name__ == "__main__":
    main()