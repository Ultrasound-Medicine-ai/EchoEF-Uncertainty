import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_vector(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        arr = np.asarray(x, dtype=float).reshape(-1)
        return arr if arr.size >= 3 else None

    if pd.isna(x):
        return None

    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None

    # json / python list
    for loader in (
        lambda z: json.loads(z),
        lambda z: ast.literal_eval(z),
    ):
        try:
            obj = loader(s)
            arr = np.asarray(obj, dtype=float).reshape(-1)
            if arr.size >= 3:
                return arr
        except Exception:
            pass

    # fallback: extract floats from strings like "[0.1 0.2 0.3]"
    nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", s)
    if len(nums) >= 3:
        arr = np.asarray([float(v) for v in nums], dtype=float)
        return arr

    return None


def is_vector_column(df, col, max_rows=200):
    n = min(len(df), max_rows)
    for i in range(n):
        arr = parse_vector(df.iloc[i][col])
        if arr is not None:
            return True
    return False


def detect_column(df, kind):
    cols = list(df.columns)

    def ok_vec(c):
        return is_vector_column(df, c)

    candidates = []

    for c in cols:
        lc = c.lower()

        if kind == "ed_prob":
            if ("ed" in lc) and ("prob" in lc) and ("edv" not in lc):
                candidates.append(c)

        elif kind == "es_prob":
            if ("es" in lc) and ("prob" in lc) and ("esv" not in lc):
                candidates.append(c)

        elif kind == "ed_weights":
            if ("ed" in lc) and (("wts" in lc) or ("weight" in lc) or ("weights" in lc)) and ("edv" not in lc):
                candidates.append(c)

        elif kind == "es_weights":
            if ("es" in lc) and (("wts" in lc) or ("weight" in lc) or ("weights" in lc)) and ("esv" not in lc):
                candidates.append(c)

    # Prefer exact / common names
    priority = {
        "ed_prob": ["ed_prob", "ed_probs", "pred_ed_prob", "ed_probability", "ed_phase_prob"],
        "es_prob": ["es_prob", "es_probs", "pred_es_prob", "es_probability", "es_phase_prob"],
        "ed_weights": ["ed_wts", "ed_weights", "ed_weight", "pred_ed_wts", "endpoint_ed_weights"],
        "es_weights": ["es_wts", "es_weights", "es_weight", "pred_es_wts", "endpoint_es_weights"],
    }

    ordered = []
    for name in priority[kind]:
        for c in candidates:
            if c.lower() == name:
                ordered.append(c)
    for c in candidates:
        if c not in ordered:
            ordered.append(c)

    for c in ordered:
        if ok_vec(c):
            return c

    return None


def resample_vector(y, n=64):
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.size == n:
        return y
    x_old = np.linspace(0.0, 1.0, y.size)
    x_new = np.linspace(0.0, 1.0, n)
    return np.interp(x_new, x_old, y)


def collect_vectors(df, col, n=64):
    vectors = []
    row_ids = []
    for idx, val in df[col].items():
        arr = parse_vector(val)
        if arr is None:
            continue
        arr = resample_vector(arr, n=n)
        vectors.append(arr)
        row_ids.append(idx)
    if not vectors:
        return None, []
    return np.vstack(vectors), row_ids


def normalize_for_display(y):
    y = np.asarray(y, dtype=float)
    y = y - np.nanmin(y)
    mx = np.nanmax(y)
    if mx > 0:
        y = y / mx
    return y


def save_single_curve(x, y, title, out_path, normalize=False):
    yy = normalize_for_display(y) if normalize else y

    fig = plt.figure(figsize=(3.0, 1.6))
    ax = fig.add_subplot(111)
    ax.plot(x, yy, linewidth=2.0)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Normalized time", fontsize=8)
    ax.set_ylabel("Evidence", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path.with_suffix(".png"), dpi=300, transparent=True)
    fig.savefig(out_path.with_suffix(".pdf"), transparent=True)
    plt.close(fig)


def save_combined_figure(x, curves, out_path, normalize=False):
    labels = [
        ("ED Head → ED prob.", "ed_prob"),
        ("ES Head → ES prob.", "es_prob"),
        ("ED weights → ED Token", "ed_weights"),
        ("ES weights → ES Token", "es_weights"),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(4.2, 4.2), sharex=True)

    for ax, (title, key) in zip(axes, labels):
        if key not in curves:
            ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=9)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
            continue

        y = curves[key]
        yy = normalize_for_display(y) if normalize else y
        ax.plot(x, yy, linewidth=2.0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylabel("evidence", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Normalized time", fontsize=8)
    fig.tight_layout(h_pad=0.7)
    fig.savefig(out_path.with_suffix(".png"), dpi=300, transparent=True)
    fig.savefig(out_path.with_suffix(".pdf"), transparent=True)
    plt.close(fig)


def select_representative_case(df, detected, n=64):
    valid = {}

    for key, col in detected.items():
        if col is None:
            continue
        for idx, val in df[col].items():
            arr = parse_vector(val)
            if arr is None:
                continue
            arr = resample_vector(arr, n=n)
            valid.setdefault(idx, {})[key] = arr

    required = [k for k, v in detected.items() if v is not None]
    rows = []
    for idx, d in valid.items():
        if all(k in d for k in required):
            score = sum(float(np.max(d[k])) for k in required)
            rows.append((score, idx, d))

    if not rows:
        return None, None

    rows = sorted(rows, key=lambda z: z[0], reverse=True)
    return rows[0][1], rows[0][2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_points", type=int, default=64)
    parser.add_argument("--mode", choices=["mean", "case"], default="mean")
    parser.add_argument("--case_row", type=int, default=None)
    parser.add_argument("--normalize_for_display", action="store_true")
    args = parser.parse_args()

    pred_path = Path(args.predictions_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(pred_path)

    detected = {
        "ed_prob": detect_column(df, "ed_prob"),
        "es_prob": detect_column(df, "es_prob"),
        "ed_weights": detect_column(df, "ed_weights"),
        "es_weights": detect_column(df, "es_weights"),
    }

    print("Detected columns:")
    for k, v in detected.items():
        print(f"  {k}: {v}")

    # Save available columns for debugging
    with open(out_dir / "available_columns.txt", "w") as f:
        for c in df.columns:
            f.write(c + "\n")

    if all(v is None for v in detected.values()):
        raise RuntimeError(
            "No vector columns for ED/ES probabilities or weights were found. "
            "Check available_columns.txt. You may need to rerun evaluation with artifact saving enabled."
        )

    x = np.linspace(0.0, 1.0, args.n_points)
    curves = {}

    if args.mode == "mean":
        for key, col in detected.items():
            if col is None:
                continue
            mat, row_ids = collect_vectors(df, col, n=args.n_points)
            if mat is None:
                continue
            curves[key] = np.nanmean(mat, axis=0)

        source_name = "mean_over_test_cases"

    else:
        if args.case_row is not None:
            row = df.loc[args.case_row]
            for key, col in detected.items():
                if col is None:
                    continue
                arr = parse_vector(row[col])
                if arr is not None:
                    curves[key] = resample_vector(arr, n=args.n_points)
            source_name = f"case_row_{args.case_row}"
        else:
            idx, d = select_representative_case(df, detected, n=args.n_points)
            if idx is None:
                raise RuntimeError("Could not find a complete representative case.")
            curves = d
            source_name = f"representative_case_row_{idx}"
            print("Representative case row:", idx)

    # Save combined figure
    combined_base = out_dir / f"fig_actual_ed_es_evidence_4strip_{source_name}"
    save_combined_figure(
        x,
        curves,
        combined_base,
        normalize=args.normalize_for_display,
    )

    # Save individual curves
    title_map = {
        "ed_prob": "ED Head → ED prob.",
        "es_prob": "ES Head → ES prob.",
        "ed_weights": "ED weights → ED Token",
        "es_weights": "ES weights → ES Token",
    }

    for key, y in curves.items():
        save_single_curve(
            x,
            y,
            title_map[key],
            out_dir / f"fig_actual_{key}_{source_name}",
            normalize=args.normalize_for_display,
        )

    # Save numeric values
    data = {"time": x}
    for k, y in curves.items():
        data[k] = y
    pd.DataFrame(data).to_csv(out_dir / f"actual_ed_es_evidence_curves_{source_name}.csv", index=False)

    print("\nSaved to:")
    print(out_dir)
    print("\nMain figure:")
    print(combined_base.with_suffix(".png"))
    print(combined_base.with_suffix(".pdf"))


if __name__ == "__main__":
    main()