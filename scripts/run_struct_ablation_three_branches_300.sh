#!/usr/bin/env bash
set -euo pipefail

cd /mnt/tim

# =========================
# Basic settings
# =========================
BASE_CONFIG="${BASE_CONFIG:-configs/lora_phase_ablation/stage2_ablation_no_lora_no_phase_bias.yaml}"

# A30 24GB 推荐 batch 8；如果 OOM，运行前设置 ABLATION_BATCH_SIZE=4
ABLATION_BATCH_SIZE="${ABLATION_BATCH_SIZE:-8}"

# 训练阶段 validation 用 1 clip 加速；最终 TEST 仍用 10 clips
TRAIN_EVAL_CLIPS="${TRAIN_EVAL_CLIPS:-1}"
TEST_EVAL_CLIPS="${TEST_EVAL_CLIPS:-10}"

NUM_WORKERS="${NUM_WORKERS:-8}"

# TEST eval 稳定设置，之前 bs4/w4 已经稳定
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-4}"

CONFIG_DIR="configs/structure_ablation"
LOG_DIR="logs/structure_ablation_three_branches_300"
SUMMARY_DIR="outputs/structure_ablation_three_branches_300_summary"

POOLED_RUN="stage2_struct_ablation_pooled_only_300ep"
CURVE_RUN="stage2_struct_ablation_curve_only_300ep"
NO_ENDPOINT_RUN="stage2_struct_ablation_full_no_endpoint_300ep"

# 如果你已有最终 full model，可用 FULL_RUN 指定
FULL_RUN="${FULL_RUN:-stage2_ablation_no_lora_no_phase_bias}"
FULL_EVAL_SUFFIX="${FULL_EVAL_SUFFIX:-eval_test_10clips_best_mae}"

mkdir -p "$CONFIG_DIR" "$LOG_DIR" "$SUMMARY_DIR"

echo "[INFO] BASE_CONFIG=${BASE_CONFIG}"
echo "[INFO] ABLATION_BATCH_SIZE=${ABLATION_BATCH_SIZE}"
echo "[INFO] TRAIN_EVAL_CLIPS=${TRAIN_EVAL_CLIPS}"
echo "[INFO] TEST_EVAL_CLIPS=${TEST_EVAL_CLIPS}"
echo "[INFO] EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE}"
echo "[INFO] FULL_RUN=${FULL_RUN}"

if [ ! -f "$BASE_CONFIG" ]; then
  echo "[ERROR] BASE_CONFIG not found: $BASE_CONFIG"
  exit 1
fi

# =========================
# Generate configs
# =========================
python - <<PY
import copy
import yaml
from pathlib import Path

base_path = Path("${BASE_CONFIG}")
base = yaml.safe_load(open(base_path, "r"))

config_dir = Path("${CONFIG_DIR}")
config_dir.mkdir(parents=True, exist_ok=True)

batch_size = int("${ABLATION_BATCH_SIZE}")
train_eval_clips = int("${TRAIN_EVAL_CLIPS}")
num_workers = int("${NUM_WORKERS}")

def set_common(cfg, run_name):
    cfg["experiment"]["run_name"] = run_name
    cfg["output_dir"] = f"outputs/{run_name}"

    # 正式 300 epoch 消融
    cfg["train"]["epochs"] = 300
    cfg["train"]["warmup_epochs"] = 10

    # A30 training speed settings
    cfg["data"]["batch_size"] = batch_size
    cfg["train"]["batch_size"] = batch_size
    cfg["data"]["num_workers"] = num_workers

    # 训练阶段 validation clips
    cfg["data"]["eval_num_clips"] = train_eval_clips

    # 最终主线：不使用 LoRA / phase bias
    cfg["model"]["use_lora"] = False
    cfg["model"]["phase_attention_mode"] = "none"
    cfg["model"]["phase_bias_learnable"] = False

    # 300 epoch 原始调度
    cfg["loss"]["lowef_risk_start_epoch"] = 200
    cfg["loss"]["lowef_risk_ramp_epochs"] = 50

    if "phase_curriculum" in cfg["train"]:
        cfg["train"]["phase_curriculum"]["gt_warmup_epochs"] = 50
        cfg["train"]["phase_curriculum"]["dropout_ramp_epochs"] = 100
        cfg["train"]["phase_curriculum"]["final_dropout_prob"] = 1.0

    if "phase_selection_temperature" in cfg["train"]:
        cfg["train"]["phase_selection_temperature"]["start"] = 2.0
        cfg["train"]["phase_selection_temperature"]["end"] = 0.8
        cfg["train"]["phase_selection_temperature"]["warmup_epochs"] = 50
        cfg["train"]["phase_selection_temperature"]["ramp_epochs"] = 150

    return cfg

def save(cfg, run_name):
    path = config_dir / f"{run_name}.yaml"
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False, allow_unicode=True)
    print("[saved]", path)

# 1. pooled only
cfg = copy.deepcopy(base)
cfg = set_common(cfg, "${POOLED_RUN}")
cfg["model"]["decoder_type"] = "pooled"
cfg["model"]["use_hybrid_gate"] = False
cfg["model"]["enable_self_localization"] = False
cfg["loss"]["phase_ce_weight"] = 0.0
cfg["loss"]["curve_edv_weight"] = 0.0
cfg["loss"]["curve_esv_weight"] = 0.0
cfg["loss"]["curve_smooth_weight"] = 0.0
cfg["loss"]["branch_consistency_weight"] = 0.0
cfg["loss"]["self_endpoint_weight"] = 0.0
save(cfg, "${POOLED_RUN}")

# 2. curve only
cfg = copy.deepcopy(base)
cfg = set_common(cfg, "${CURVE_RUN}")
cfg["model"]["decoder_type"] = "curve"
cfg["model"]["use_hybrid_gate"] = False
cfg["model"]["enable_self_localization"] = False
cfg["loss"]["phase_ce_weight"] = 0.0
cfg["loss"]["curve_edv_weight"] = 0.15
cfg["loss"]["curve_esv_weight"] = 0.15
cfg["loss"]["curve_smooth_weight"] = 0.02
cfg["loss"]["branch_consistency_weight"] = 0.0
cfg["loss"]["self_endpoint_weight"] = 0.0
save(cfg, "${CURVE_RUN}")

# 3. full w/o endpoint
# 这个实验不是 endpoint-only，而是验证 endpoint branch 的贡献：
# 保留 pooled + curve + hybrid gate，只关闭 endpoint self-localization。
cfg = copy.deepcopy(base)
cfg = set_common(cfg, "${NO_ENDPOINT_RUN}")
cfg["model"]["decoder_type"] = "hybrid"
cfg["model"]["use_hybrid_gate"] = True
cfg["model"]["enable_self_localization"] = False
cfg["loss"]["phase_ce_weight"] = 0.2
cfg["loss"]["curve_edv_weight"] = 0.15
cfg["loss"]["curve_esv_weight"] = 0.15
cfg["loss"]["curve_smooth_weight"] = 0.02
cfg["loss"]["branch_consistency_weight"] = 0.02
cfg["loss"]["self_endpoint_weight"] = 0.0
save(cfg, "${NO_ENDPOINT_RUN}")
PY

# =========================
# Generate stable eval configs
# =========================
python - <<PY
import yaml
from pathlib import Path

config_dir = Path("${CONFIG_DIR}")
runs = ["${POOLED_RUN}", "${CURVE_RUN}", "${NO_ENDPOINT_RUN}"]

for run in runs:
    src = config_dir / f"{run}.yaml"
    dst = config_dir / f"{run}_eval_bs${EVAL_BATCH_SIZE}_w${EVAL_NUM_WORKERS}.yaml"

    cfg = yaml.safe_load(open(src, "r"))
    cfg["data"]["batch_size"] = int("${EVAL_BATCH_SIZE}")
    cfg["train"]["batch_size"] = int("${EVAL_BATCH_SIZE}")
    cfg["data"]["num_workers"] = int("${EVAL_NUM_WORKERS}")
    cfg["data"]["eval_num_clips"] = int("${TEST_EVAL_CLIPS}")

    yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False, allow_unicode=True)
    print("[saved]", dst)
PY

# =========================
# Functions
# =========================
run_train() {
  local run_name="$1"
  local config_path="${CONFIG_DIR}/${run_name}.yaml"
  local log_path="${LOG_DIR}/${run_name}_train.log"

  echo ""
  echo "============================================================"
  echo "[TRAIN] ${run_name}"
  echo "[CONFIG] ${config_path}"
  echo "[LOG] ${log_path}"
  echo "============================================================"

  python -m src.train.train_stage2_measurement \
    --config "${config_path}" \
    2>&1 | tee "${log_path}"
}

run_eval() {
  local run_name="$1"
  local config_path="${CONFIG_DIR}/${run_name}_eval_bs${EVAL_BATCH_SIZE}_w${EVAL_NUM_WORKERS}.yaml"
  local ckpt_path="outputs/${run_name}/checkpoints/best_mae.pt"
  local out_dir="outputs/${run_name}/checkpoints/eval_test_${TEST_EVAL_CLIPS}clips_best_mae_bs${EVAL_BATCH_SIZE}_w${EVAL_NUM_WORKERS}"
  local log_path="${LOG_DIR}/${run_name}_eval_test_${TEST_EVAL_CLIPS}clips.log"

  echo ""
  echo "============================================================"
  echo "[EVAL] ${run_name}"
  echo "[CONFIG] ${config_path}"
  echo "[CKPT] ${ckpt_path}"
  echo "[OUT] ${out_dir}"
  echo "[LOG] ${log_path}"
  echo "============================================================"

  if [ ! -f "${ckpt_path}" ]; then
    echo "[ERROR] checkpoint not found: ${ckpt_path}"
    exit 1
  fi

  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m src.eval.evaluate_stage2 \
    --config "${config_path}" \
    --checkpoint "${ckpt_path}" \
    --split TEST \
    --eval_num_clips "${TEST_EVAL_CLIPS}" \
    --output_dir "${out_dir}" \
    2>&1 | tee "${log_path}"
}

# =========================
# Sequential execution
# =========================
run_train "${POOLED_RUN}"
run_eval "${POOLED_RUN}"

run_train "${CURVE_RUN}"
run_eval "${CURVE_RUN}"

run_train "${NO_ENDPOINT_RUN}"
run_eval "${NO_ENDPOINT_RUN}"

# =========================
# Summarize
# =========================
python scripts/summarize_three_branch_struct_ablation.py \
  --pooled_run "${POOLED_RUN}" \
  --curve_run "${CURVE_RUN}" \
  --no_endpoint_run "${NO_ENDPOINT_RUN}" \
  --eval_suffix "eval_test_${TEST_EVAL_CLIPS}clips_best_mae_bs${EVAL_BATCH_SIZE}_w${EVAL_NUM_WORKERS}" \
  --full_run "${FULL_RUN}" \
  --full_eval_suffix "${FULL_EVAL_SUFFIX}" \
  --output_dir "${SUMMARY_DIR}"

echo ""
echo "============================================================"
echo "[DONE] Three-branch structural ablation completed."
echo "[SUMMARY] ${SUMMARY_DIR}"
echo "============================================================"
