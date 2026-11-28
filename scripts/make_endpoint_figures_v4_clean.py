import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {
    "volume": "#4E79A7",
    "ed": "#D9A441",
    "es": "#72A276",
    "gt": "#6E6E6E",
}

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
})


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


def normalize01(y):
    y = np.asarray(y, dtype=float)
    if y.size == 0 or np.all(~np.isfinite(y)):
        return y

    y = y - np.nanmin(y)
    m = np.nanmax(y)
    return y / m if m > 0 else y


def resample(y, n=64):
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.size == 0:
        return y
    if y.size == n:
        return y
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, y.size), y)


def save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / name
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean_axis(ax, legend=True):
    ax.grid(True, linestyle="--", alpha=0.35)
    for s in ax.spines.values():
        s.set_linewidth(0.8)

    if legend:
        handles, labels = ax.get_legend_handles_labels()
        unique = {}
        for h, l in zip(handles, labels):
            if l and l not in unique:
                unique[l] = h
        if unique:
            ax.legend(
                unique.values(),
                unique.keys(),
                loc="upper right",
                bbox_to_anchor=(0.985, 0.985),
                frameon=True,
                fancybox=False,
                borderpad=0.3,
                handlelength=1.8,
            )


def find_col(df, candidates):
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if not c:
            continue
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def detect_endpoint_cols(df):
    ed = find_col(df, [
        "gt_ed_frame", "ed_frame", "ED_frame",
        "ed_index", "gt_ed_index", "ed_idx", "ED_index"
    ])
    es = find_col(df, [
        "gt_es_frame", "es_frame", "ES_frame",
        "es_index", "gt_es_index", "es_idx", "ES_index"
    ])
    nframes = find_col(df, [
        "num_frames", "number_of_frames", "frames",
        "n_frames", "video_num_frames"
    ])
    return ed, es, nframes


def map_frame_to_token(frame_idx, n_tokens, nframes=None):
    if nframes is not None and np.isfinite(nframes) and nframes > 1:
        return int(np.clip(round(frame_idx / max(nframes - 1, 1) * (n_tokens - 1)), 0, n_tokens - 1))
    return int(np.clip(round(frame_idx), 0, n_tokens - 1))


def select_cases(df):
    gt_col = find_col(df, ["gt_ef", "EF", "ef", "LVEF", "label_ef"])
    pred_col = find_col(df, ["pred_ef", "pred_EF", "ef_pred", "EF_pred"])

    if gt_col is None or pred_col is None:
        raise RuntimeError("Cannot find GT EF / predicted EF columns.")

    gt = pd.to_numeric(df[gt_col], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(float)
    err = np.abs(gt - pred)

    required_cols = ["volume_curve_json", "ed_weights_json", "es_weights_json"]
    for c in required_cols:
        if c not in df.columns:
            raise RuntimeError(f"Required column not found: {c}")

    valid_artifacts = []
    for i, row in df.iterrows():
        if parse_vector(row.get("volume_curve_json", "")) is not None and \
           parse_vector(row.get("ed_weights_json", "")) is not None and \
           parse_vector(row.get("es_weights_json", "")) is not None:
            valid_artifacts.append(i)

    valid_artifacts = np.array(valid_artifacts, dtype=int)

    groups = [
        ("A", "Preserved EF", (gt >= 55)),
        ("B", "Near-threshold preserved EF", ((gt >= 50) & (gt < 55))),
        ("C", "Reduced EF", (gt < 40)),
        ("D", "Borderline EF", ((gt >= 40) & (gt < 50))),
    ]

    selected = []
    used = set()

    for tag, name, mask in groups:
        cand = np.intersect1d(np.where(mask & np.isfinite(err))[0], valid_artifacts)
        cand = np.array([c for c in cand if c not in used], dtype=int)

        if len(cand) == 0:
            continue

        curve_var = []
        for c in cand:
            curve = normalize01(resample(parse_vector(df.loc[c, "volume_curve_json"]), 64))
            curve_var.append(np.nanstd(curve))
        curve_var = np.asarray(curve_var)

        # Prefer low-error examples with non-flat temporal evidence.
        score = err[cand] - 0.10 * curve_var
        idx = cand[np.argmin(score)]

        selected.append((tag, name, idx))
        used.add(idx)

    return selected[:4], gt_col, pred_col


def plot_case(ax, row, tag, gt_ef, pred_ef, ed_col=None, es_col=None, nframe_col=None):
    volume = normalize01(resample(parse_vector(row["volume_curve_json"]), 64))
    ed = normalize01(resample(parse_vector(row["ed_weights_json"]), 64))
    es = normalize01(resample(parse_vector(row["es_weights_json"]), 64))
    x = np.arange(len(volume))

    ax.plot(x, volume, lw=2.0, color=COLORS["volume"], label="Volume-evidence")
    ax.plot(x, ed, lw=1.8, ls="--", color=COLORS["ed"], label="ED weight")
    ax.plot(x, es, lw=1.8, ls=":", color=COLORS["es"], label="ES weight")

    nframes = np.nan
    if nframe_col is not None and nframe_col in row:
        nframes = pd.to_numeric(row.get(nframe_col, np.nan), errors="coerce")

    if ed_col is not None and ed_col in row:
        gt_ed = pd.to_numeric(row.get(ed_col, np.nan), errors="coerce")
        if np.isfinite(gt_ed):
            ed_tok = map_frame_to_token(gt_ed, len(volume), nframes)
            ax.axvline(ed_tok, color=COLORS["ed"], lw=1.0, ls="-.", alpha=0.80, label="Annotated ED")

    if es_col is not None and es_col in row:
        gt_es = pd.to_numeric(row.get(es_col, np.nan), errors="coerce")
        if np.isfinite(gt_es):
            es_tok = map_frame_to_token(gt_es, len(volume), nframes)
            ax.axvline(es_tok, color=COLORS["es"], lw=1.0, ls="-.", alpha=0.80, label="Annotated ES")

    ax.set_xlabel("Frame index")
    ax.set_ylabel("Normalized value")

    ax.text(
        0.02, 0.96, f"({tag.lower()})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )
    ax.text(
        0.02, 0.06,
        f"GT EF {gt_ef:.1f}%, Pred EF {pred_ef:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7,
    )

    clean_axis(ax, legend=True)


def make_case_figures(df, out_dir):
    selected, gt_col, pred_col = select_cases(df)
    ed_col, es_col, nframe_col = detect_endpoint_cols(df)

    for tag, name, idx in selected:
        row = df.loc[idx]
        gt_ef = float(row[gt_col])
        pred_ef = float(row[pred_col])

        fig, ax = plt.subplots(figsize=(3.45, 2.55))
        plot_case(ax, row, tag, gt_ef, pred_ef, ed_col, es_col, nframe_col)
        save(fig, out_dir, f"figS1_case_{tag}")

    if len(selected) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))
        axes = axes.reshape(-1)

        for ax in axes:
            ax.axis("off")

        for ax, (tag, name, idx) in zip(axes, selected):
            ax.axis("on")
            row = df.loc[idx]
            gt_ef = float(row[gt_col])
            pred_ef = float(row[pred_col])
            plot_case(ax, row, tag, gt_ef, pred_ef, ed_col, es_col, nframe_col)

        fig.tight_layout()
        save(fig, out_dir, "figS1_case_temporal_evidence_grid")

    meta = []
    for tag, name, idx in selected:
        meta.append({
            "panel": tag,
            "category": name,
            "row_index": idx,
            "gt_ef": float(df.loc[idx, gt_col]),
            "pred_ef": float(df.loc[idx, pred_col]),
        })

    pd.DataFrame(meta).to_csv(Path(out_dir) / "figS1_selected_cases.csv", index=False)


def centered_profile(df, center_col, weight_col, curve_col="volume_curve_json",
                     n_points=64, radius=16, nframe_col=None):
    offsets = np.arange(-radius, radius + 1)
    weight_profiles = []
    curve_profiles = []

    for _, row in df.iterrows():
        curve = parse_vector(row.get(curve_col, ""))
        weight = parse_vector(row.get(weight_col, ""))

        if curve is None or weight is None:
            continue

        curve = normalize01(resample(curve, n_points))
        weight = normalize01(resample(weight, n_points))

        cval = pd.to_numeric(row.get(center_col, np.nan), errors="coerce")
        nframes = pd.to_numeric(row.get(nframe_col, np.nan), errors="coerce") if nframe_col else np.nan

        if not np.isfinite(cval):
            continue

        center = map_frame_to_token(cval, n_points, nframes)

        cp = []
        wp = []
        for off in offsets:
            j = center + off
            if 0 <= j < n_points:
                cp.append(curve[j])
                wp.append(weight[j])
            else:
                cp.append(np.nan)
                wp.append(np.nan)

        curve_profiles.append(cp)
        weight_profiles.append(wp)

    if len(weight_profiles) == 0:
        return None, None, None, 0

    return offsets, np.nanmean(curve_profiles, axis=0), np.nanmean(weight_profiles, axis=0), len(weight_profiles)


def make_endpoint_profile_from_prediction(df, out_dir):
    ed_col, es_col, nframe_col = detect_endpoint_cols(df)

    if ed_col is None or es_col is None:
        print("[WARN] GT ED/ES frame columns not found. Endpoint-centered profile was not regenerated.")
        print("       Rerun evaluation with ED/ES frame columns saved if endpoint-centered profiles are required.")
        return

    ed = centered_profile(df, ed_col, "ed_weights_json", nframe_col=nframe_col)
    es = centered_profile(df, es_col, "es_weights_json", nframe_col=nframe_col)

    if ed[0] is None or es[0] is None:
        print("[WARN] Could not compute endpoint profiles.")
        return

    offsets_ed, curve_ed, weight_ed, n_ed = ed
    offsets_es, curve_es, weight_es, n_es = es

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.plot(offsets_ed, curve_ed, color=COLORS["volume"], lw=2.0, label="Volume-evidence")
    ax.plot(offsets_ed, weight_ed, color=COLORS["ed"], lw=1.8, ls="--", label="ED weight")
    ax.axvline(0, color=COLORS["gt"], lw=1.2, ls="-.", label="Annotated ED")
    ax.set_xlabel("Frame offset from annotated ED")
    ax.set_ylabel("Normalized value")
    ax.text(0.02, 0.96, "(a)", transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.text(0.02, 0.07, f"n = {n_ed}", transform=ax.transAxes, ha="left", va="bottom", fontsize=7)
    clean_axis(ax)
    save(fig, out_dir, "fig5a_endpoint_profile_ed")

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.plot(offsets_es, curve_es, color=COLORS["volume"], lw=2.0, label="Volume-evidence")
    ax.plot(offsets_es, weight_es, color=COLORS["es"], lw=1.8, ls=":", label="ES weight")
    ax.axvline(0, color=COLORS["gt"], lw=1.2, ls="-.", label="Annotated ES")
    ax.set_xlabel("Frame offset from annotated ES")
    ax.set_ylabel("Normalized value")
    ax.text(0.02, 0.96, "(b)", transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.text(0.02, 0.07, f"n = {n_es}", transform=ax.transAxes, ha="left", va="bottom", fontsize=7)
    clean_axis(ax)
    save(fig, out_dir, "fig5b_endpoint_profile_es")

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))

    ax = axes[0]
    ax.plot(offsets_ed, curve_ed, color=COLORS["volume"], lw=2.0, label="Volume-evidence")
    ax.plot(offsets_ed, weight_ed, color=COLORS["ed"], lw=1.8, ls="--", label="ED weight")
    ax.axvline(0, color=COLORS["gt"], lw=1.2, ls="-.", label="Annotated ED")
    ax.set_xlabel("Frame offset from annotated ED")
    ax.set_ylabel("Normalized value")
    ax.text(0.02, 0.96, "(a)", transform=ax.transAxes, ha="left", va="top", fontsize=9)
    clean_axis(ax)

    ax = axes[1]
    ax.plot(offsets_es, curve_es, color=COLORS["volume"], lw=2.0, label="Volume-evidence")
    ax.plot(offsets_es, weight_es, color=COLORS["es"], lw=1.8, ls=":", label="ES weight")
    ax.axvline(0, color=COLORS["gt"], lw=1.2, ls="-.", label="Annotated ES")
    ax.set_xlabel("Frame offset from annotated ES")
    ax.set_ylabel("Normalized value")
    ax.text(0.02, 0.96, "(b)", transform=ax.transAxes, ha="left", va="top", fontsize=9)
    clean_axis(ax)

    fig.tight_layout()
    save(fig, out_dir, "fig5_endpoint_profile_combined")


def make_endpoint_distance_table(df, out_dir, n_points=64):
    ed_col, es_col, nframe_col = detect_endpoint_cols(df)

    if ed_col is None or es_col is None:
        print("[WARN] GT ED/ES columns not found. Distance table skipped.")
        return

    rows = []

    for _, row in df.iterrows():
        ed_w = parse_vector(row.get("ed_weights_json", ""))
        es_w = parse_vector(row.get("es_weights_json", ""))

        if ed_w is None or es_w is None:
            continue

        ed_w = resample(ed_w, n_points)
        es_w = resample(es_w, n_points)

        if ed_w.size == 0 or es_w.size == 0:
            continue

        ed_peak = int(np.nanargmax(ed_w))
        es_peak = int(np.nanargmax(es_w))

        nframes = pd.to_numeric(row.get(nframe_col, np.nan), errors="coerce") if nframe_col else np.nan
        gt_ed = pd.to_numeric(row.get(ed_col, np.nan), errors="coerce")
        gt_es = pd.to_numeric(row.get(es_col, np.nan), errors="coerce")

        if not np.isfinite(gt_ed) or not np.isfinite(gt_es):
            continue

        gt_ed_tok = map_frame_to_token(gt_ed, n_points, nframes)
        gt_es_tok = map_frame_to_token(gt_es, n_points, nframes)

        ed_dist = abs(ed_peak - gt_ed_tok)
        es_dist = abs(es_peak - gt_es_tok)

        rows.append({
            "ed_peak_token": ed_peak,
            "gt_ed_token": gt_ed_tok,
            "ed_abs_distance_tokens": ed_dist,
            "ed_within_3_tokens": ed_dist <= 3,
            "ed_within_5_tokens": ed_dist <= 5,
            "es_peak_token": es_peak,
            "gt_es_token": gt_es_tok,
            "es_abs_distance_tokens": es_dist,
            "es_within_3_tokens": es_dist <= 3,
            "es_within_5_tokens": es_dist <= 5,
        })

    if len(rows) == 0:
        print("[WARN] No endpoint distance rows computed.")
        return

    tab = pd.DataFrame(rows)

    summary = pd.DataFrame([{
        "n": len(tab),
        "ED mean distance (tokens)": tab["ed_abs_distance_tokens"].mean(),
        "ED median distance (tokens)": tab["ed_abs_distance_tokens"].median(),
        "ED within ±3 tokens (%)": tab["ed_within_3_tokens"].mean() * 100.0,
        "ED within ±5 tokens (%)": tab["ed_within_5_tokens"].mean() * 100.0,
        "ES mean distance (tokens)": tab["es_abs_distance_tokens"].mean(),
        "ES median distance (tokens)": tab["es_abs_distance_tokens"].median(),
        "ES within ±3 tokens (%)": tab["es_within_3_tokens"].mean() * 100.0,
        "ES within ±5 tokens (%)": tab["es_within_5_tokens"].mean() * 100.0,
    }])

    out_dir = Path(out_dir)
    tab.to_csv(out_dir / "endpoint_peak_distance_all_cases.csv", index=False)
    summary.to_csv(out_dir / "table_endpoint_peak_distance_summary.csv", index=False)

    print("[Endpoint distance summary]")
    print(summary.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions_csv", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.predictions_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    make_case_figures(df, out_dir)
    make_endpoint_profile_from_prediction(df, out_dir)
    make_endpoint_distance_table(df, out_dir)

    print("Saved figures and tables to:", out_dir)


if __name__ == "__main__":
    main()
