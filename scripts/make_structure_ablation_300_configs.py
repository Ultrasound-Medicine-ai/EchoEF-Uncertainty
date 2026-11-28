import copy
import yaml
from pathlib import Path

# 以最终 no-LoRA / no-phase-bias 主模型为基础
base_candidates = [
    Path("configs/lora_phase_ablation/stage2_ablation_no_lora_no_phase_bias.yaml"),
    Path("outputs/stage2_ablation_no_lora_no_phase_bias/config.yaml"),
]

base_path = None
for p in base_candidates:
    if p.exists():
        base_path = p
        break

if base_path is None:
    raise FileNotFoundError(
        "Cannot find base config. Expected one of:\n"
        + "\n".join(str(p) for p in base_candidates)
    )

with open(base_path, "r") as f:
    base = yaml.safe_load(f)

out_dir = Path("configs/structure_ablation")
out_dir.mkdir(parents=True, exist_ok=True)


def normalize_common(cfg, run_name):
    cfg["experiment"]["run_name"] = run_name
    cfg["output_dir"] = f"outputs/{run_name}"

    # 正式 300 epoch
    cfg["train"]["epochs"] = 300
    cfg["train"]["warmup_epochs"] = 10

    # A30 24GB：训练可用 batch 8；如果 OOM，再手动改回 4
    cfg["data"]["batch_size"] = 8
    cfg["train"]["batch_size"] = 8

    # workers 不要超过环境建议，之前 12 会卡
    cfg["data"]["num_workers"] = 8

    # 训练期间验证用 1 clip，避免每个 epoch 过慢；
    # 最终 TEST 仍然单独用 eval_num_clips=10
    cfg["data"]["eval_num_clips"] = 1

    # 最终论文主线：不使用 LoRA / phase bias
    cfg["model"]["use_lora"] = False
    cfg["model"]["phase_attention_mode"] = "none"
    cfg["model"]["phase_bias_learnable"] = False

    # 恢复正式 300 epoch 的 low-EF risk schedule
    cfg["loss"]["lowef_risk_start_epoch"] = 200
    cfg["loss"]["lowef_risk_ramp_epochs"] = 50

    # 恢复正式 300 epoch 的 phase curriculum
    if "phase_curriculum" in cfg["train"]:
        cfg["train"]["phase_curriculum"]["gt_warmup_epochs"] = 50
        cfg["train"]["phase_curriculum"]["dropout_ramp_epochs"] = 100
        cfg["train"]["phase_curriculum"]["final_dropout_prob"] = 1.0

    if "phase_selection_temperature" in cfg["train"]:
        cfg["train"]["phase_selection_temperature"]["enabled"] = True
        cfg["train"]["phase_selection_temperature"]["start"] = 2.0
        cfg["train"]["phase_selection_temperature"]["end"] = 0.8
        cfg["train"]["phase_selection_temperature"]["warmup_epochs"] = 50
        cfg["train"]["phase_selection_temperature"]["ramp_epochs"] = 150

    return cfg


def save_cfg(cfg, name):
    path = out_dir / f"{name}.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print("saved:", path)


# ============================================================
# 1) Pooled only
# 只保留 global pooled path
# ============================================================
name = "stage2_struct_ablation_pooled_only_300"
cfg = normalize_common(copy.deepcopy(base), name)

cfg["model"]["decoder_type"] = "pooled"
cfg["model"]["use_hybrid_gate"] = False
cfg["model"]["enable_self_localization"] = False

# pooled-only 不需要 curve / endpoint / phase 辅助监督
cfg["loss"]["phase_ce_weight"] = 0.0
cfg["loss"]["curve_edv_weight"] = 0.0
cfg["loss"]["curve_esv_weight"] = 0.0
cfg["loss"]["curve_smooth_weight"] = 0.0
cfg["loss"]["branch_consistency_weight"] = 0.0
cfg["loss"]["self_endpoint_weight"] = 0.0

save_cfg(cfg, name)


# ============================================================
# 2) Curve only
# 只使用 temporal volume-evidence curve path
# ============================================================
name = "stage2_struct_ablation_curve_only_300"
cfg = normalize_common(copy.deepcopy(base), name)

cfg["model"]["decoder_type"] = "curve"
cfg["model"]["use_hybrid_gate"] = False
cfg["model"]["enable_self_localization"] = False

# curve-only 保留 curve 监督，不使用 endpoint/self-localization
cfg["loss"]["phase_ce_weight"] = 0.0
cfg["loss"]["curve_edv_weight"] = 0.15
cfg["loss"]["curve_esv_weight"] = 0.15
cfg["loss"]["curve_smooth_weight"] = 0.02
cfg["loss"]["branch_consistency_weight"] = 0.0
cfg["loss"]["self_endpoint_weight"] = 0.0

save_cfg(cfg, name)


# ============================================================
# 3) Full structured fusion
# pooled + curve + endpoint + gated fusion
# 这是正式完整结构，但仍然不使用 LoRA / phase bias
# ============================================================
name = "stage2_struct_ablation_full_fusion_300"
cfg = normalize_common(copy.deepcopy(base), name)

cfg["model"]["decoder_type"] = "hybrid"
cfg["model"]["use_hybrid_gate"] = True
cfg["model"]["enable_self_localization"] = True

cfg["loss"]["phase_ce_weight"] = 0.2
cfg["loss"]["curve_edv_weight"] = 0.15
cfg["loss"]["curve_esv_weight"] = 0.15
cfg["loss"]["curve_smooth_weight"] = 0.02
cfg["loss"]["branch_consistency_weight"] = 0.02
cfg["loss"]["self_endpoint_weight"] = 0.25

save_cfg(cfg, name)

print("\nDone. Generated 300-epoch structural ablation configs.")
print("Base config:", base_path)
