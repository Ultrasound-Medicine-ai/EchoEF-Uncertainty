import copy
import yaml
from pathlib import Path

BASE_CFG = Path("outputs/stage2_tim_v2_one_shot_tracing_fixed/config.yaml")
if not BASE_CFG.exists():
    BASE_CFG = Path("configs/stage2_tim_v2_one_shot_tracing_fixed.yaml")

OUT_DIR = Path("configs/lora_phase_ablation")
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(BASE_CFG, "r", encoding="utf-8") as f:
    base = yaml.safe_load(f)

def set_key_recursive(obj, key, value):
    found = False
    if isinstance(obj, dict):
        for k in list(obj.keys()):
            if k == key:
                obj[k] = value
                found = True
            else:
                if set_key_recursive(obj[k], key, value):
                    found = True
    elif isinstance(obj, list):
        for x in obj:
            if set_key_recursive(x, key, value):
                found = True
    return found

def force_set(obj, key, value):
    ok = set_key_recursive(obj, key, value)
    if not ok:
        obj[key] = value

def make_cfg(name, use_lora=None, phase_mode=None, phase_learnable=None):
    cfg = copy.deepcopy(base)

    force_set(cfg, "run_name", name)
    force_set(cfg, "output_dir", f"outputs/{name}")

    if use_lora is not None:
        force_set(cfg, "use_lora", use_lora)

    if phase_mode is not None:
        force_set(cfg, "phase_attention_mode", phase_mode)

    if phase_learnable is not None:
        force_set(cfg, "phase_bias_learnable", phase_learnable)

    # keep all other settings unchanged
    out = OUT_DIR / f"{name}.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(out)

make_cfg(
    "stage2_ablation_full_current",
    use_lora=True,
    phase_mode="bias",
    phase_learnable=True,
)

make_cfg(
    "stage2_ablation_no_lora",
    use_lora=False,
    phase_mode="bias",
    phase_learnable=True,
)

make_cfg(
    "stage2_ablation_no_phase_bias",
    use_lora=True,
    phase_mode="none",
    phase_learnable=False,
)

make_cfg(
    "stage2_ablation_no_lora_no_phase_bias",
    use_lora=False,
    phase_mode="none",
    phase_learnable=False,
)
