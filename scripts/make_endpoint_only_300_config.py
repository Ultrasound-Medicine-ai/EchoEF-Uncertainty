import yaml
from pathlib import Path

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

cfg = yaml.safe_load(open(base_path, "r"))

run_name = "stage2_struct_ablation_endpoint_only_300"

cfg["experiment"]["run_name"] = run_name
cfg["output_dir"] = f"outputs/{run_name}"

# 正式 300 epoch
cfg["train"]["epochs"] = 300
cfg["train"]["warmup_epochs"] = 10

# A30 24GB：先用 batch 8；如果 OOM 再改回 4
cfg["data"]["batch_size"] = 8
cfg["train"]["batch_size"] = 8

# 当前环境 worker 不宜超过 8
cfg["data"]["num_workers"] = 8

# 训练期间验证用 1 clip 加速；最终 TEST 另用 10 clips
cfg["data"]["eval_num_clips"] = 1

# 最终主线：不用 LoRA / phase bias
cfg["model"]["use_lora"] = False
cfg["model"]["phase_attention_mode"] = "none"
cfg["model"]["phase_bias_learnable"] = False

# Endpoint-only / endpoint-aware evidence only
# 当前代码没有 decoder_type: endpoint，所以使用 curve decoder + self-localization，
# 关闭 hybrid gate 和 pooled fusion。
cfg["model"]["decoder_type"] = "curve"
cfg["model"]["use_hybrid_gate"] = False
cfg["model"]["enable_self_localization"] = True
cfg["model"]["localization_gate_init_bias"] = -1.5

# 关闭 curve 数值辅助监督与分支一致性，只保留 endpoint/self-localization 监督
cfg["loss"]["curve_edv_weight"] = 0.0
cfg["loss"]["curve_esv_weight"] = 0.0
cfg["loss"]["curve_smooth_weight"] = 0.0
cfg["loss"]["branch_consistency_weight"] = 0.0
cfg["loss"]["self_endpoint_weight"] = 0.25

# endpoint 依赖 ED/ES 时相监督，保留 phase CE
cfg["loss"]["phase_ce_weight"] = 0.2

# 正式 300 epoch low-EF risk schedule
cfg["loss"]["lowef_risk_start_epoch"] = 200
cfg["loss"]["lowef_risk_ramp_epochs"] = 50

# 正式 300 epoch curriculum
if "phase_curriculum" in cfg["train"]:
    cfg["train"]["phase_curriculum"]["enabled"] = True
    cfg["train"]["phase_curriculum"]["gt_warmup_epochs"] = 50
    cfg["train"]["phase_curriculum"]["dropout_ramp_epochs"] = 100
    cfg["train"]["phase_curriculum"]["final_dropout_prob"] = 1.0

if "phase_selection_temperature" in cfg["train"]:
    cfg["train"]["phase_selection_temperature"]["enabled"] = True
    cfg["train"]["phase_selection_temperature"]["start"] = 2.0
    cfg["train"]["phase_selection_temperature"]["end"] = 0.8
    cfg["train"]["phase_selection_temperature"]["warmup_epochs"] = 50
    cfg["train"]["phase_selection_temperature"]["ramp_epochs"] = 150

out = Path(f"configs/structure_ablation/{run_name}.yaml")
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False, allow_unicode=True)

print("saved:", out)
print("base:", base_path)
