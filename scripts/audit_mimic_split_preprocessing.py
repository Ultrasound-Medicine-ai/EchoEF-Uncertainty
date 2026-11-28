import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


PATIENT_COL_CANDIDATES = [
    "patient_id",
    "subject_id",
    "stay_id",
    "hadm_id",
    "person_id",
    "patient",
    "subject",
]

CASE_COL_CANDIDATES = [
    "case_id",
    "video_id",
    "dicom_id",
    "study_id",
    "file_id",
    "video_path",
    "path",
]

SPLIT_COL_CANDIDATES = [
    "split",
    "external_split",
    "mimic_split",
    "calib_test_split",
    "set",
    "subset",
]


def read_csv_if_exists(path):
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    return None


def find_col(df, candidates):
    if df is None:
        return None
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def maybe_extract_patient_from_path(x):
    """
    Last-resort fallback.
    This does NOT guarantee true patient ID; it only tries common MIMIC-like patterns.
    """
    if pd.isna(x):
        return None
    s = str(x)

    patterns = [
        r"p(\d{6,})",
        r"subject[_-]?(\d+)",
        r"patient[_-]?(\d+)",
        r"/(\d{6,})/",
    ]

    for pat in patterns:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            return m.group(1)

    return None


def add_detected_patient_col(df, name):
    if df is None:
        return df, None, False

    patient_col = find_col(df, PATIENT_COL_CANDIDATES)
    if patient_col is not None:
        df["_audit_patient_id"] = df[patient_col].astype(str)
        return df, patient_col, True

    # fallback from path/case columns
    for c in CASE_COL_CANDIDATES:
        if c in df.columns:
            extracted = df[c].map(maybe_extract_patient_from_path)
            if extracted.notna().sum() > 0:
                df["_audit_patient_id"] = extracted.astype(str)
                return df, f"extracted_from_{c}", False

    df["_audit_patient_id"] = np.nan
    return df, None, False


def add_case_col(df):
    if df is None:
        return df, None
    case_col = find_col(df, CASE_COL_CANDIDATES)
    if case_col is None:
        df["_audit_case_id"] = np.arange(len(df)).astype(str)
        return df, "row_index"
    df["_audit_case_id"] = df[case_col].astype(str)
    return df, case_col


def numeric_summary(df, col):
    if df is None or col not in df.columns:
        return {}
    x = pd.to_numeric(df[col], errors="coerce")
    if x.notna().sum() == 0:
        return {}
    return {
        f"{col}_mean": float(x.mean()),
        f"{col}_median": float(x.median()),
        f"{col}_min": float(x.min()),
        f"{col}_max": float(x.max()),
        f"{col}_missing": int(x.isna().sum()),
    }


def count_missing(df, col):
    if df is None or col not in df.columns:
        return None
    return int(df[col].isna().sum())


def summarize_dataset(label_name, root):
    root = Path(root)

    all_df = read_csv_if_exists(root / "predictions_all.csv")
    calib_df = read_csv_if_exists(root / "predictions_external_calib20.csv")
    test_df = read_csv_if_exists(root / "predictions_external_test80.csv")
    split_df = read_csv_if_exists(root / "mimic_external_patient_split.csv")

    all_df, all_patient_col, all_patient_is_direct = add_detected_patient_col(all_df, "all")
    calib_df, calib_patient_col, calib_patient_is_direct = add_detected_patient_col(calib_df, "calib")
    test_df, test_patient_col, test_patient_is_direct = add_detected_patient_col(test_df, "test")
    split_df, split_patient_col, split_patient_is_direct = add_detected_patient_col(split_df, "split")

    all_df, all_case_col = add_case_col(all_df)
    calib_df, calib_case_col = add_case_col(calib_df)
    test_df, test_case_col = add_case_col(test_df)
    split_df, split_case_col = add_case_col(split_df)

    # Patient sets
    calib_patients = set()
    test_patients = set()

    if calib_df is not None and "_audit_patient_id" in calib_df:
        calib_patients = set(calib_df["_audit_patient_id"].dropna().astype(str))
    if test_df is not None and "_audit_patient_id" in test_df:
        test_patients = set(test_df["_audit_patient_id"].dropna().astype(str))

    # If split file has patient id and split column, also use it for verification
    split_col = find_col(split_df, SPLIT_COL_CANDIDATES) if split_df is not None else None
    split_calib_patients = set()
    split_test_patients = set()

    if split_df is not None and split_col is not None:
        s = split_df[split_col].astype(str).str.lower()
        p = split_df["_audit_patient_id"].astype(str)

        split_calib_patients = set(p[s.str.contains("calib|cal|20|fit", regex=True, na=False)])
        split_test_patients = set(p[s.str.contains("test|80|held", regex=True, na=False)])

    # Prefer predictions_calib/test for actual used split; keep split-file stats separately.
    patient_overlap = calib_patients & test_patients

    row = {
        "label_source": label_name,
        "root": str(root),
        "n_all_rows": 0 if all_df is None else int(len(all_df)),
        "n_calib_rows": 0 if calib_df is None else int(len(calib_df)),
        "n_test_rows": 0 if test_df is None else int(len(test_df)),
        "n_split_rows": 0 if split_df is None else int(len(split_df)),

        "all_patient_col": all_patient_col,
        "calib_patient_col": calib_patient_col,
        "test_patient_col": test_patient_col,
        "split_patient_col": split_patient_col,

        "all_patient_col_direct": bool(all_patient_is_direct),
        "calib_patient_col_direct": bool(calib_patient_is_direct),
        "test_patient_col_direct": bool(test_patient_is_direct),
        "split_patient_col_direct": bool(split_patient_is_direct),

        "all_case_col": all_case_col,
        "calib_case_col": calib_case_col,
        "test_case_col": test_case_col,
        "split_case_col": split_case_col,

        "n_all_patients": int(all_df["_audit_patient_id"].nunique()) if all_df is not None else 0,
        "n_calib_patients": int(len(calib_patients)),
        "n_test_patients": int(len(test_patients)),
        "patient_overlap_n": int(len(patient_overlap)),
        "patient_overlap_examples": ";".join(sorted(list(patient_overlap))[:10]),

        "split_file_split_col": split_col,
        "split_file_calib_patients": int(len(split_calib_patients)),
        "split_file_test_patients": int(len(split_test_patients)),
        "split_file_patient_overlap_n": int(len(split_calib_patients & split_test_patients)),
    }

    # Basic preprocessing stats from predictions_all
    for col in ["frame_count", "fps", "height", "width", "image_height", "image_width", "video_height", "video_width"]:
        row.update(numeric_summary(all_df, col))

    # Label missing stats
    label_cols = [
        "gt_edv", "gt_esv", "gt_sv", "gt_ef",
        "raw_gt_edv", "raw_gt_esv",
        "gt_ef_raw_label", "gt_ef_from_volume",
        "a4c_edv", "a4c_esv", "bp_edv", "bp_esv",
    ]

    for col in label_cols:
        if all_df is not None and col in all_df.columns:
            row[f"{col}_missing"] = count_missing(all_df, col)

    # Metrics files
    for fname in [
        "metrics_all.json",
        "metrics_external_calib20.csv",
        "metrics_external_test80.csv",
        "uq_mimic_zeroshot_alpha005_metrics.json",
        "uq_mimic_recal_alpha005_metrics.json",
    ]:
        p = root / fname
        row[f"has_{fname}"] = p.exists()

    # Save detailed overlap table
    overlap_df = pd.DataFrame({"overlap_patient_id": sorted(list(patient_overlap))})
    return row, overlap_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a4c_dir", required=True)
    ap.add_argument("--bp_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    overlap_tables = []

    for label, root in [
        ("A4C", args.a4c_dir),
        ("BP", args.bp_dir),
    ]:
        row, overlap_df = summarize_dataset(label, root)
        rows.append(row)

        overlap_df.insert(0, "label_source", label)
        overlap_tables.append(overlap_df)

    audit = pd.DataFrame(rows)
    overlap = pd.concat(overlap_tables, ignore_index=True)

    audit_path = out_dir / "table_mimic_split_preprocessing_audit.csv"
    overlap_path = out_dir / "table_mimic_patient_overlap_check.csv"
    json_path = out_dir / "mimic_audit_summary.json"

    audit.to_csv(audit_path, index=False)
    overlap.to_csv(overlap_path, index=False)

    summary = {
        "audit_csv": str(audit_path),
        "overlap_csv": str(overlap_path),
        "rows": rows,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSaved:", audit_path)
    print("Saved:", overlap_path)
    print("Saved:", json_path)

    print("\n=== Audit summary ===")
    cols = [
        "label_source",
        "n_all_rows",
        "n_calib_rows",
        "n_test_rows",
        "n_all_patients",
        "n_calib_patients",
        "n_test_patients",
        "patient_overlap_n",
        "frame_count_mean",
        "frame_count_median",
        "frame_count_min",
        "frame_count_max",
        "fps_mean",
        "fps_median",
        "fps_min",
        "fps_max",
        "gt_edv_missing",
        "gt_esv_missing",
        "gt_ef_missing",
    ]
    existing = [c for c in cols if c in audit.columns]
    print(audit[existing].to_string(index=False))

    print("\n=== Patient columns used ===")
    print(audit[[
        "label_source",
        "all_patient_col",
        "calib_patient_col",
        "test_patient_col",
        "split_patient_col",
        "all_patient_col_direct",
        "calib_patient_col_direct",
        "test_patient_col_direct",
        "split_patient_col_direct",
    ]].to_string(index=False))

    if (audit["patient_overlap_n"] > 0).any():
        print("\n[WARNING] Patient overlap detected. Check overlap CSV.")
    else:
        print("\n[OK] No patient overlap detected between calib20 and test80 predictions.")


if __name__ == "__main__":
    main()
