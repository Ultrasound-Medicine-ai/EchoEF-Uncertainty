import os
import re
import yaml
from pathlib import Path

ROOT = Path(".")
CFG_CANDIDATES = [
    Path("outputs/stage2_tim_v2_one_shot_tracing_fixed/config.yaml"),
    Path("configs/stage2_tim_v2_one_shot_tracing_fixed.yaml"),
]

KEYWORDS = [
    "use_lora",
    "lora",
    "LoRALinear",
    "phase_attention_mode",
    "phase_bias",
    "phase_bias_learnable",
    "PhaseBias",
    "phase-conditioned",
    "spatial_pool_size",
    "enable_self_localization",
]

def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            kk = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten(v, kk))
    else:
        out[prefix] = d
    return out

print("=" * 80)
print("1) CONFIG AUDIT")
print("=" * 80)

for cfg in CFG_CANDIDATES:
    if cfg.exists():
        print(f"\n[CONFIG] {cfg}")
        data = load_yaml(cfg)
        flat = flatten(data)
        for k, v in flat.items():
            lk = k.lower()
            if any(q.lower() in lk for q in ["lora", "phase_attention", "phase_bias", "spatial_pool_size", "self_localization", "hybrid_gate", "decoder_type"]):
                print(f"{k}: {v}")
    else:
        print(f"\n[MISSING] {cfg}")

print("\n" + "=" * 80)
print("2) CODE KEYWORD AUDIT")
print("=" * 80)

search_dirs = ["src/models", "src/train", "src/losses", "src/eval", "src/uq", "configs"]
for sd in search_dirs:
    p = Path(sd)
    if not p.exists():
        continue
    for f in p.rglob("*"):
        if f.suffix not in [".py", ".yaml", ".yml"]:
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        hits = []
        for kw in KEYWORDS:
            if re.search(re.escape(kw), text, flags=re.IGNORECASE):
                hits.append(kw)
        if hits:
            print(f"\n[FILE] {f}")
            print("hits:", ", ".join(sorted(set(hits))))
            lines = text.splitlines()
            for i, line in enumerate(lines, 1):
                if any(re.search(re.escape(kw), line, flags=re.IGNORECASE) for kw in KEYWORDS):
                    print(f"  L{i}: {line[:180]}")

print("\n" + "=" * 80)
print("3) DEPENDENCY CHECK")
print("=" * 80)

needed = [
    "src/models/lora_layers.py",
    "src/models/adapters.py",
]
for n in needed:
    print(f"{n}: {'FOUND' if Path(n).exists() else 'MISSING'}")
