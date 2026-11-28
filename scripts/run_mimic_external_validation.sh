#!/usr/bin/env bash
set -euo pipefail

cd /mnt/tim

RUN=${RUN:-stage2_tim_v2_one_shot_tracing_fixed}
CFG=${CFG:-outputs/$RUN/config.yaml}
CKPT=${CKPT:-outputs/$RUN/checkpoints/best_mae.pt}
MIMIC_ROOT=${MIMIC_ROOT:-/mnt/MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI}
MIMIC_FILELIST=${MIMIC_FILELIST:-$MIMIC_ROOT/FileList.csv}
OUT_DIR=${OUT_DIR:-outputs/$RUN/mimic_external_a4c_5clips}
ALPHA=${ALPHA:-0.05}
EVAL_CLIPS=${EVAL_CLIPS:-5}
BATCH_SIZE=${BATCH_SIZE:-4}
NUM_WORKERS=${NUM_WORKERS:-4}
SEQ_LEN=${SEQ_LEN:-64}

mkdir -p "$OUT_DIR"

echo "[1/5] Evaluate EchoNet-trained Stage2 model on external MIMIC real A4C videos"
python -m src.eval.evaluate_stage2_mimic_external \
  --config "$CFG" \
  --checkpoint "$CKPT" \
  --mimic_root "$MIMIC_ROOT" \
  --filelist_csv "$MIMIC_FILELIST" \
  --label_source a4c \
  --eval_num_clips "$EVAL_CLIPS" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --output_dir "$OUT_DIR" \
  --external_calib_frac 0.20 \
  --seed 2026

VAL_PRED="outputs/$RUN/checkpoints/eval_val_10clips_best_mae/predictions.csv"
if [[ ! -f "$VAL_PRED" ]]; then
  VAL_PRED="outputs/$RUN/checkpoints/eval_val_10clips/predictions.csv"
fi
if [[ ! -f "$VAL_PRED" ]]; then
  echo "Cannot find EchoNet VAL predictions for conformal calibration. Expected eval_val_10clips_best_mae or eval_val_10clips." >&2
  exit 1
fi

echo "[2/5] Zero-shot external conformal: calibration=EchoNet VAL, target=MIMIC ALL"
python -m src.uq.gp_multisource_conformal \
  --calibration_csv "$VAL_PRED" \
  --target_csv "$OUT_DIR/predictions_all.csv" \
  --output_csv "$OUT_DIR/uq_mimic_zeroshot_alpha005.csv" \
  --output_json "$OUT_DIR/uq_mimic_zeroshot_alpha005_metrics.json" \
  --rejection_csv "$OUT_DIR/uq_mimic_zeroshot_alpha005_rejection.csv" \
  --alpha "$ALPHA" \
  --seq_len "$SEQ_LEN"

echo "[3/5] Site-specific external conformal recalibration: calibration=MIMIC 20%, target=MIMIC 80%"
python -m src.uq.gp_multisource_conformal \
  --calibration_csv "$OUT_DIR/predictions_external_calib20.csv" \
  --target_csv "$OUT_DIR/predictions_external_test80.csv" \
  --output_csv "$OUT_DIR/uq_mimic_recal_alpha005.csv" \
  --output_json "$OUT_DIR/uq_mimic_recal_alpha005_metrics.json" \
  --rejection_csv "$OUT_DIR/uq_mimic_recal_alpha005_rejection.csv" \
  --alpha "$ALPHA" \
  --seq_len "$SEQ_LEN"

ECHONET_TEST="outputs/$RUN/checkpoints/eval_test_10clips_best_mae/predictions.csv"
ECHONET_UQ="outputs/$RUN/uq/gp_multisource_conformal_metrics_noleak_alpha005.json"
EXTRA_ARGS=()
if [[ -f "$ECHONET_TEST" ]]; then EXTRA_ARGS+=(--echonet_predictions_csv "$ECHONET_TEST"); fi
if [[ -f "$ECHONET_UQ" ]]; then EXTRA_ARGS+=(--echonet_uq_json "$ECHONET_UQ"); fi

echo "[4/5] Build paper-ready external validation tables"
python -m src.eval.make_mimic_external_tables \
  --run "$RUN" \
  --mimic_dir "$OUT_DIR" \
  "${EXTRA_ARGS[@]}"

echo "[5/5] Done. Outputs:"
ls -lh "$OUT_DIR" | sed -n '1,80p'
echo "Main table: $OUT_DIR/table_mimic_external_validation_alpha005_paper.csv"
