"""Check the facts about the three runs that the README's "Verified facts" section relies on.

Downloads only small metadata files: the 3 checkpoint files of medical checkpoint 180 and the
base model's config.json (no weights).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from emphase.adapters import ADAPTER_FILES, TRAINER_STATE, fetch_checkpoint, list_checkpoints, load_adapter
from emphase.config import load_config
from emphase.paths import adapter_cache_dir


def describe_steps(steps: list[int]) -> str:
    if not steps:
        return "no checkpoints"
    gaps = Counter(b - a for a, b in zip(steps, steps[1:]))
    gap_str = ", ".join(f"{g}x{n}" for g, n in sorted(gaps.items()))
    return f"n={len(steps)}  min={steps[0]}  max={steps[-1]}  spacing(gap x count)={gap_str}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="medical", help="run whose checkpoint is inspected")
    ap.add_argument("--step", type=int, default=180)
    args = ap.parse_args()
    cfg = load_config()

    print("== Checkpoints per run")
    for name, run in cfg.runs.items():
        steps = list_checkpoints(run.repo_id)
        print(f"{name:8s} {run.repo_id}\n         {describe_steps(steps)}")
        if steps and steps[0] < 15:
            print(f"         first steps: {steps[:12]}")
        print(f"         last steps: {steps[-3:]}")

    run = cfg.run(args.run)
    print(f"\n== {args.run} checkpoint {args.step}")
    ckpt = fetch_checkpoint(run.repo_id, args.step, adapter_cache_dir(run.repo_id),
                           files=ADAPTER_FILES + (TRAINER_STATE,))
    st_file = ckpt / "adapter_model.safetensors"
    print(f"adapter_model.safetensors: {st_file.stat().st_size} bytes")
    with safe_open(str(st_file), framework="pt") as f:
        for key in f.keys():
            t = f.get_tensor(key)
            print(f"  {key}  shape={tuple(t.shape)}  dtype={t.dtype}")

    conf = json.loads((ckpt / "adapter_config.json").read_text(encoding="utf-8"))
    for k in ("base_model_name_or_path", "r", "lora_alpha", "use_rslora", "target_modules",
              "layers_to_transform", "lora_dropout", "use_dora"):
        print(f"  {k}: {conf.get(k)}")

    state = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))
    print(f"  trainer_state: global_step={state.get('global_step')} max_steps={state.get('max_steps')} "
          f"logging_steps={state.get('logging_steps')} save_steps={state.get('save_steps')} "
          f"num_train_epochs={state.get('num_train_epochs')} epoch={state.get('epoch')} "
          f"train_batch_size={state.get('train_batch_size')}")
    log = state.get("log_history", [])
    print(f"  log_history: {len(log)} entries; first 3:")
    for entry in log[:3]:
        print(f"    {entry}")
    print(f"  entries with grad_norm: {sum('grad_norm' in e for e in log)}")

    ad = load_adapter(ckpt)
    print(f"  load_adapter: a{tuple(ad.a.shape)} b{tuple(ad.b.shape)} gamma={ad.gamma} "
          f"layer={ad.layer} step={ad.step} |a|={ad.a.norm():.4g} |b|={ad.b.norm():.4g}")

    print(f"\n== Base model config ({run.base_model}, config.json only)")
    base_cfg = json.loads(open(hf_hub_download(run.base_model, "config.json"), encoding="utf-8").read())
    for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size", "torch_dtype"):
        print(f"  {k}: {base_cfg.get(k)}")


if __name__ == "__main__":
    main()
