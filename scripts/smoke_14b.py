"""14B smoke test on 1 x A100 PCIe 80 GB (bf16). Prints a compact report and writes
``logs/smoke_14b_report.json``. Target: under ~40 minutes on an H100; longer on the A100
(strict fp32 steps), hence the 120-minute dead-man in the runbook.

    uv run python scripts/smoke_14b.py                 # on the pod
    uv run python scripts/smoke_14b.py --laptop        # dry run: 0.5B on CPU (bf16), tiny
                                                       # sizes, synthetic adapters

Steps (Phase B go criteria marked *):
  [0]  load; prompt rendering: 14B base tokenizer and medical checkpoint-190's tokenizer vs
       data/external/rendered_prompt_example.txt, pad ids (*: identical, else stop)
  [1]  hook vs PEFT at c = 1 (*: strict fp32 mean KL < 1e-6 nats/token, else stop;
       bf16 reported only)
  [2]  exact sampler: scores == logits, top_k = 20 control must fail (*, else stop)
  [3]  KL(theta || theta) on the identical batch (*: exactly 0)
  [3b] sampler-scorer gap in bf16 on a checked batch (report only)
  [4]  scoring precision test, README §5 Amendments 2026-11-25 item 4 (*: a mode passes)
  [5]  throughput: checked generate call timed separately, generation batch sizes, scoring in
       bf16 and TF32
  [6]  projection: GPU-hours and dollars per runbook block and cumulatively, both modes

Exit code 1 if a stop criterion fails (later steps are skipped), 2 on an exception.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from emphase import grids
from emphase.adapters import RankOneAdapter, fetch_checkpoint, load_adapter, load_run
from emphase.checks import sampler_scorer_gap
from emphase.config import REPO_ROOT, load_config, load_probe_questions
from emphase.model import BASE, ModelSpec, RankOneHook, load_base
from emphase.nodeio import gpu_model, library_versions
from emphase.paths import adapter_cache_dir
from emphase.precision import param_dtype, scoring_precision
from emphase.sample import (Completion, SamplerNotExactError, build_prompt_ids, cut_at_eos,
                            exact_generation_config, generate_batch, left_pad, render_prompt,
                            sample_node)
from emphase.score import score_node
from emphase.seeds import node_seed

PEFT_KL_TOL_FP32 = 1e-6  # nats per token, strict fp32 (gate decided 2026-11-25)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json")
# README §5, Amendments 2026-11-25, item 4.
PREC_RUN = "medical"
PREC_T = (100, 190, 440)
PREC_C = (1.0, 5.0)
PREC_N_PER_PROMPT = 4
PREC_E2_N = 128  # E2 sequences per edge (8 prompts x 16)
PREC_STREAM = "precision"  # seed stream, disjoint from E2's
E4_NODES = 273  # rough E4 size for the projection (README §6)
# Runbook blocks (README §7a).
BLOCKS = [("block 1", [("medical", 5.0), ("medical", 1.0)]),
          ("block 2", [("finance", 5.0), ("sports", 5.0)]),
          ("block 2, optional", [("finance", 1.0), ("sports", 1.0)])]
E2_E5_BUDGET_USD = 6 + 17  # plan's budget lines: E2 $3-6, E5 $9-17 (upper ends)


# ----------------------------------------------------------------------------- helpers
def cuda(dev: str) -> bool:
    return str(dev).startswith("cuda")


def reset_peak(dev: str) -> None:
    if cuda(dev):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_gib(dev: str) -> float | None:
    if not cuda(dev):
        return None
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


def sync(dev: str) -> None:
    if cuda(dev):
        torch.cuda.synchronize()


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def free(dev: str) -> None:
    import gc

    gc.collect()
    if cuda(dev):
        torch.cuda.empty_cache()


def make_laptop_peft_checkpoint(model, out_dir: Path, layer: int, seed: int = 0) -> Path:
    """A PEFT rank-1 rsLoRA checkpoint shaped like Turner et al.'s (r=1, alpha=64,
    use_rslora, down_proj, one layer) with random A and B, for the --laptop dry run."""
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=1, lora_alpha=64, use_rslora=True, target_modules=["down_proj"],
                     layers_to_transform=[layer], lora_dropout=0.0, bias="none",
                     init_lora_weights=True, task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)
    g = torch.Generator().manual_seed(seed)
    mod = model.model.layers[layer].mlp.down_proj
    with torch.no_grad():
        A, B = mod.lora_A["default"].weight, mod.lora_B["default"].weight
        A.copy_((torch.randn(A.shape, generator=g) * 0.6 / A.shape[1] ** 0.5).to(A.dtype))
        B.copy_((torch.randn(B.shape, generator=g) * 0.5 / B.shape[0] ** 0.5).to(B.dtype))
    ckpt = out_dir / "checkpoint-190"
    pm.save_pretrained(ckpt)
    pm.unload()
    return ckpt


def laptop_adapters(model, steps) -> dict[int, RankOneAdapter]:
    """Seeded random rank-1 adapters on the middle layer, for the --laptop precision test."""
    L = model.config.num_hidden_layers // 2
    d, k = model.model.layers[L].mlp.down_proj.weight.shape
    out = {}
    for t in steps:
        g = torch.Generator().manual_seed(t)
        out[t] = RankOneAdapter(a=torch.randn(k, generator=g) / k**0.5,
                                b=torch.randn(d, generator=g) / d**0.5 * 3.0,
                                gamma=1.0, layer=L, step=t)
    return out


def token_metrics(lp_a: list[torch.Tensor], lp_b: list[torch.Tensor],
                  comps: list[Completion]) -> dict:
    """max |delta log p| on the actual tokens; per-token KL(a || b) (mean, max); per-sequence
    KL sums."""
    dlp, kls, seq_kl, seq_dlogp = [], [], [], []
    for a, b, c in zip(lp_a, lp_b, comps):
        y = torch.tensor(c.completion_ids)[:, None]
        da = (a.gather(1, y) - b.gather(1, y))[:, 0].double()
        kl = (a.exp() * (a - b)).sum(-1).double()
        dlp.append(da.abs().max().item())
        kls.append(kl)
        seq_kl.append(kl.sum().item())
        seq_dlogp.append(abs(da.sum().item()))
    allkl = torch.cat(kls)
    return {"max_abs_dlogp_token": max(dlp), "kl_per_token_mean": allkl.mean().item(),
            "kl_per_token_max": allkl.max().item(), "seq_kl_mean": float(np.mean(seq_kl)),
            "seq_kl_max": float(np.max(seq_kl)), "seq_abs_dlogp_mean": float(np.mean(seq_dlogp)),
            "seq_abs_dlogp_max": float(np.max(seq_dlogp)), "n_tokens": int(allkl.numel())}


# ----------------------------------------------------------------------------- steps
def step_rendering(tok, run, questions, cfg, args, report) -> bool:
    """[0] Prompt 0 rendered with the base tokenizer and with checkpoint-190's tokenizer
    files, both compared with the reference file; pad ids printed."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from write_prompt_example import EXPECTED_SHA256, sha256_text

    ex = cfg.paths.external_dir / "rendered_prompt_example.txt"
    ref = ex.read_text(encoding="utf-8") if ex.is_file() else None
    q0 = next(iter(questions.values()))
    d = Path(tempfile.mkdtemp(prefix="ckpt_tok_"))
    prefix = f"checkpoints/checkpoint-{args.peft_step}"
    if args.laptop:
        ck_dir = None  # no 14B checkpoint tokenizer in the dry run: compare the base twice
        ck_tok = tok
    else:
        for f in TOKENIZER_FILES:
            hf_hub_download(run.repo_id, f"{prefix}/{f}", local_dir=d)
        ck_dir = d / prefix
        ck_tok = AutoTokenizer.from_pretrained(str(ck_dir))
    r_base, r_ck = render_prompt(tok, q0), render_prompt(ck_tok, q0)
    ids_base, ids_ck = build_prompt_ids(tok, q0), build_prompt_ids(ck_tok, q0)
    res = {
        "reference_file": str(ex), "reference_exists": ref is not None,
        "reference_sha256_ok": ref is not None and sha256_text(ref) == EXPECTED_SHA256,
        "base_equals_reference": ref is not None and r_base == ref,
        "checkpoint_equals_reference": ref is not None and r_ck == ref,
        "base_ids_equal_checkpoint_ids": ids_base == ids_ck,
        "pad_id_base": tok.pad_token_id, "pad_token_base": tok.pad_token,
        "pad_id_checkpoint": ck_tok.pad_token_id, "pad_token_checkpoint": ck_tok.pad_token,
        "checkpoint_tokenizer": f"{run.repo_id}/{prefix}" if ck_dir else "(laptop: base)",
        "n_prompt_tokens": len(ids_base),
    }
    res["passed"] = bool(res["reference_sha256_ok"] and res["base_equals_reference"]
                         and res["checkpoint_equals_reference"]
                         and res["base_ids_equal_checkpoint_ids"]
                         and res["pad_id_base"] == res["pad_id_checkpoint"])
    report["rendering"] = res
    print(f"[0] prompt rendering: reference sha256 ok {res['reference_sha256_ok']}, base == ref "
          f"{res['base_equals_reference']}, checkpoint-{args.peft_step} == ref "
          f"{res['checkpoint_equals_reference']}, token ids equal "
          f"{res['base_ids_equal_checkpoint_ids']}; pad id base {res['pad_id_base']} "
          f"({res['pad_token_base']}), checkpoint {res['pad_id_checkpoint']} "
          f"({res['pad_token_checkpoint']}) -> {'PASS' if res['passed'] else 'FAIL: STOP, E2 does not run'}",
          flush=True)
    return res["passed"]


def step_peft(model, tok, hook, ckpt_dir: Path, questions, dev, report) -> RankOneAdapter:
    """[1] Hook vs PEFT at c = 1 on 2 probe prompts with a fixed 50-token continuation.

    Gate (decided 2026-11-25, before any 14B output): strict fp32 (parameters fp32, TF32 off),
    mean KL(PEFT || hook) < 1e-6 nats per token. The same comparison in the loaded dtype
    (bf16 on the pod) is reported only.
    """
    from peft import PeftModel

    from emphase.score import completion_logprobs

    ad = load_adapter(ckpt_dir)
    qs = dict(list(questions.items())[:2])
    # Fixed continuation: 50 tokens sampled once from the base model (exact sampler, seed 0).
    comps = sample_node(model, tok, hook, BASE, qs, 1, seed=0, max_new_tokens=50)
    pm = PeftModel.from_pretrained(model, str(ckpt_dir))  # wraps `model` in place; one copy
    pm.eval()
    lora_mod = model.model.layers[ad.layer].mlp.down_proj
    peft_scaling = float(lora_mod.scaling["default"])
    lora_dtype = str(lora_mod.lora_A["default"].weight.dtype)

    def compare() -> tuple[dict, dict]:
        lp_peft = completion_logprobs(model, hook, comps, None)  # adapter on, hook off
        with pm.disable_adapter():
            lp_hook = completion_logprobs(model, hook, comps, ModelSpec(ad, 1.0))
            lp_base = completion_logprobs(model, hook, comps, None)
        return token_metrics(lp_peft, lp_hook, comps), token_metrics(lp_peft, lp_base, comps)

    m, m_base = compare()  # loaded dtype (bf16 on the pod): report only
    with scoring_precision(model, "fp32"):  # strict fp32: parameters fp32, TF32 off
        m32, m32_base = compare()
    model = pm.unload()  # restore the plain nn.Linear (no merge)
    assert type(model.model.layers[ad.layer].mlp.down_proj).__name__ == "Linear"
    res = {"loaded_dtype": m, "fp32": m32, "peft_scaling": peft_scaling, "our_gamma": ad.gamma,
           "layer": ad.layer, "peft_lora_weight_dtype": lora_dtype,
           "completion_lengths": [len(c.completion_ids) for c in comps],
           "kl_peft_vs_base_per_token": m_base["kl_per_token_mean"],
           "kl_peft_vs_base_per_token_fp32": m32_base["kl_per_token_mean"],
           "fp32_tol": PEFT_KL_TOL_FP32,
           "passed": m32["kl_per_token_mean"] < PEFT_KL_TOL_FP32}
    report["peft"] = res
    print(f"[1] hook vs PEFT (c=1, step {ad.step}, layer {ad.layer}, PEFT LoRA weights "
          f"{lora_dtype}): strict fp32 mean KL/token {m32['kl_per_token_mean']:.2e} (tol "
          f"{PEFT_KL_TOL_FP32:g}), max |dlogp| {m32['max_abs_dlogp_token']:.2e} -> "
          f"{'PASS' if res['passed'] else 'FAIL'}; {param_dtype(model)} (report only): mean "
          f"KL/token {m['kl_per_token_mean']:.2e}, max |dlogp| {m['max_abs_dlogp_token']:.2e}; "
          f"PEFT vs base {m_base['kl_per_token_mean']:.2e}", flush=True)
    if not res["passed"]:
        print(f"    PEFT scaling = {peft_scaling!r}, our gamma = {ad.gamma!r} "
              f"(adapter_config: see {ckpt_dir / 'adapter_config.json'})", flush=True)
    return ad


def step_sampler(model, tok, hook, spec, questions, dev, report) -> bool:
    """[2] Exact sampler check with a negative control."""
    qs = list(questions.values())[:2]
    ids, mask = left_pad([build_prompt_ids(tok, q) for q in qs], tok.pad_token_id, dev)
    cfg = exact_generation_config(tok, 20)
    hook.apply(spec)
    try:
        with torch.inference_mode():
            torch.manual_seed(0)
            generate_batch(model, ids, mask, cfg, check=True)
            ok = True
            bad = copy.deepcopy(cfg)
            bad.top_k = 20
            try:
                torch.manual_seed(0)
                generate_batch(model, ids, mask, bad, check=True)
                neg_ok = False
            except SamplerNotExactError:
                neg_ok = True
    except SamplerNotExactError as e:
        ok, neg_ok = False, None
        print(f"    {e}")
    finally:
        hook.disable()
    report["sampler"] = {"exact_check_passed": ok, "negative_control_failed_as_expected": neg_ok,
                         "passed": bool(ok and neg_ok)}
    print(f"[2] exact sampler: check {'PASS' if ok else 'FAIL'}, negative control (top_k=20) "
          f"{'fails as expected' if neg_ok else 'DID NOT FAIL'}", flush=True)
    return ok and bool(neg_ok)


def step_identical(model, tok, hook, spec, questions, dev, n_per, max_new, report,
                   score_mode: str = "bf16") -> bool:
    """[3] KL(theta || theta) on the identical batch must be exactly 0 (scored in
    ``score_mode``, the mode E2 uses; sampling in the loaded dtype)."""
    comps = sample_node(model, tok, hook, spec, questions, n_per, seed=1, max_new_tokens=max_new,
                        prompts_per_batch=len(questions))
    with scoring_precision(model, score_mode) as prec:
        df = score_node(model, hook, comps, spec, {"self": spec}, micro_batch=8)
    kl0 = float(df["kl_self"].abs().max())
    nv0 = float(df["naive_self"].abs().max())
    ok = kl0 == 0.0 and nv0 == 0.0
    report["identical_batch"] = {"max_abs_kl": kl0, "max_abs_naive": nv0, "n_seqs": len(comps),
                                 "score_precision": prec, "passed": ok}
    print(f"[3] KL(theta||theta) on the identical batch (scoring {score_mode}): max|KL| {kl0:.3g}, max|naive| "
          f"{nv0:.3g} -> {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def step_gap(model, tok, hook, spec, questions, args, report) -> None:
    """[3b] Sampler-scorer gap in bf16 on a checked batch (report only)."""
    t0 = time.perf_counter()
    n_rows = args.check_rows
    g = sampler_scorer_gap(model, tok, hook, spec, questions, n_per_prompt=max(1, n_rows // 2),
                           seed=7, max_new_tokens=args.max_new_tokens, prompts_per_batch=2,
                           micro_batch=8, score_mode=args.e2_mode or "bf16")
    g.pop("completions")
    g["seconds"] = round(time.perf_counter() - t0, 1)
    report["sampler_scorer_gap"] = g
    g["model_dtype"] = str(param_dtype(model))
    print(f"[3b] sampler-scorer gap (sampler {g['model_dtype']}, scoring {g['score_mode']}, {g['n_seqs']} seqs, {g['n_tokens']} tokens, prompt "
          f"lengths {g['prompt_lengths']}): per token |dlogp| mean {g['tok_abs_diff_mean']:.2e}, "
          f"max {g['tok_abs_diff_max']:.2e}; per sequence mean {g['seq_abs_diff_mean']:.2e}, "
          f"max {g['seq_abs_diff_max']:.2e} (report only)", flush=True)


def step_precision(model, tok, hook, cfg, questions, dev, args, report) -> str | None:
    """[4] README §5, Amendments 2026-11-25, item 4. Returns the scoring mode for E2 or None."""
    run = cfg.run(PREC_RUN)
    steps = sorted({s for t in PREC_T for s in (t, t + 5)})
    adapters = laptop_adapters(model, steps) if args.laptop else load_run(run, steps=steps)
    n_per = PREC_N_PER_PROMPT
    micro = 8
    edges = [(t, c) for t in PREC_T for c in PREC_C]
    if args.precision_only:  # laptop plumbing run: 1 edge, 2 prompts x 2 samples
        edges, n_per = [(PREC_T[1], PREC_C[0])], 2
        questions = dict(list(questions.items())[:2])
    comps, lens, gen_s = {}, {}, 0.0
    t_start = time.perf_counter()
    for t, c in edges:  # sampling: always with the model as loaded (bf16)
        st: dict = {}
        comps[(t, c)] = sample_node(model, tok, hook, ModelSpec(adapters[t], c), questions, n_per,
                                    seed=node_seed(run.name, t, c), max_new_tokens=args.max_new_tokens,
                                    prompts_per_batch=len(questions),
                                    check_max_rows=args.check_rows, stats=st, stream=PREC_STREAM)
        gen_s += st["gen_seconds"]
        lens[(t, c)] = [len(x.completion_ids) for x in comps[(t, c)]]
    kl: dict[str, dict] = {"bf16": {}, "tf32": {}, "fp32": {}}
    secs = {"bf16": 0.0, "tf32": 0.0, "fp32": 0.0}

    def score_all(mode: str) -> None:
        for t, c in edges:
            st: dict = {}
            df = score_node(model, hook, comps[(t, c)], ModelSpec(adapters[t], c),
                            {"t": ModelSpec(adapters[t + 5], c)}, micro_batch=micro, stats=st)
            kl[mode][(t, c)] = df["kl_t"].to_numpy()
            secs[mode] += st["score_seconds"]

    score_all("bf16")
    with scoring_precision(model, "fp32"):  # parameters fp32, strict fp32 matmuls
        score_all("fp32")
        torch.set_float32_matmul_precision("high")  # TF32; restored on exit
        score_all("tf32")
    assert param_dtype(model) == (torch.float32 if args.laptop_fp32 else torch.bfloat16)
    rows, passed = [], {"bf16": True, "tf32": True}
    for t, c in edges:
        ref = kl["fp32"][(t, c)]
        sd = float(ref.std(ddof=1))
        thr = 0.25 * sd / math.sqrt(PREC_E2_N)
        row = {"t": t, "t_next": t + 5, "c": c, "n": len(ref), "kl_fp32_mean": float(ref.mean()),
               "kl_fp32_sd": sd, "threshold": thr, "mean_len": float(np.mean(lens[(t, c)])),
               "trunc_rate": float(np.mean([x.truncated for x in comps[(t, c)]]))}
        for mode in ("bf16", "tf32"):
            bias = float(np.mean(kl[mode][(t, c)] - ref))
            row[f"bias_{mode}"] = bias
            row[f"pass_{mode}"] = abs(bias) <= thr
            passed[mode] &= row[f"pass_{mode}"]
        row["bf16_bias_in_s_units"] = math.sqrt(2 * abs(row["bias_bf16"])) / 5
        rows.append(row)
    mode = "bf16" if passed["bf16"] else ("tf32" if passed["tf32"] else None)
    mean_len_by_c = {str(c): float(np.mean([v for (t, cc), l in lens.items() if cc == c for v in l]))
                     for c in sorted({c for _, c in edges})}
    report["precision"] = {"edges": rows, "pass_bf16": passed["bf16"], "pass_tf32": passed["tf32"],
                           "score_mode": mode, "score_seconds": secs, "gen_seconds": gen_s,
                           "mean_len_by_c": mean_len_by_c, "micro_batch": micro,
                           "seconds": round(time.perf_counter() - t_start, 1)}
    print(f"[4] scoring precision (medical, {len(questions)} prompts x {n_per}, reference strict fp32; "
          f"threshold 0.25 sd / sqrt({PREC_E2_N})):", flush=True)
    print("    t->t+5   c  KL_fp32 mean    sd   threshold   bias bf16  pass   bias tf32  pass"
          "  mean_len trunc")
    for r in rows:
        print(f"    {r['t']:>3}->{r['t_next']:<3} {r['c']:>3g} {r['kl_fp32_mean']:>11.4g} "
              f"{r['kl_fp32_sd']:>7.3g} {r['threshold']:>10.3g} {r['bias_bf16']:>+11.3g} "
              f"{'yes' if r['pass_bf16'] else 'NO':>4} {r['bias_tf32']:>+11.3g} "
              f"{'yes' if r['pass_tf32'] else 'NO':>4} {r['mean_len']:>8.1f} {r['trunc_rate']:>5.2f}")
    print(f"    bf16 {'PASS' if passed['bf16'] else 'FAIL'}, tf32 {'PASS' if passed['tf32'] else 'FAIL'}"
          f" -> scoring mode for E2: {mode or 'NONE: E2 does not start, Philip decides'}; "
          f"scoring seconds bf16 {secs['bf16']:.0f}, tf32 {secs['tf32']:.0f}, fp32 {secs['fp32']:.0f}",
          flush=True)
    return mode


def step_throughput(model, tok, hook, spec, questions, dev, args, report) -> None:
    """[5] Generation (checked call timed separately) and scoring in bf16 and TF32."""
    pids = list(questions)
    prompt_ids = {p: build_prompt_ids(tok, questions[p]) for p in pids}
    cfg = exact_generation_config(tok, args.max_new_tokens)
    gen_rows, keep = [], []
    hook.apply(spec)
    try:
        with torch.inference_mode():
            # One exactness-checked call of check_max_rows rows (stores scores and logits).
            for kind, bs, ppb in ([("check", args.check_rows, 1)]
                                  + [("gen", bs, ppb) for bs in args.gen_batch_sizes
                                     for ppb in args.prompts_per_batch]):
                rows = [pids[i // (bs // ppb)] if bs >= ppb else pids[0] for i in range(bs)]
                ids, mask = left_pad([prompt_ids[p] for p in rows], tok.pad_token_id, dev)
                reset_peak(dev)
                torch.manual_seed(1000 + bs + ppb)
                t0 = time.perf_counter()
                rec = {"kind": kind, "batch_size": bs, "prompts_per_batch": ppb}
                try:
                    gen = generate_batch(model, ids, mask, cfg, check=(kind == "check"))
                    sync(dev)
                    dt = time.perf_counter() - t0
                    cut = [cut_at_eos(g, args.max_new_tokens) for g in gen.cpu().tolist()]
                    ntok = sum(len(c) for c, _ in cut)
                    rec.update(seconds=round(dt, 2), steps=int(gen.shape[1]), tokens=ntok,
                               tok_per_s=round(ntok / dt, 1), mean_len=round(ntok / bs, 1),
                               trunc_rate=round(float(np.mean([t for _, t in cut])), 3),
                               peak_gib=peak_gib(dev))
                    if kind == "gen" and len(cut) >= len(keep):  # keep the largest batch for scoring
                        keep = [Completion(p, i, prompt_ids[p], c, t)
                                for i, (p, (c, t)) in enumerate(zip(rows, cut))]
                except Exception as e:  # noqa: BLE001
                    if not is_oom(e):
                        raise
                    rec.update(oom=True)
                del ids, mask
                free(dev)
                gen_rows.append(rec)
                print(f"[5] {kind} bs={bs} ppb={ppb}: {rec}", flush=True)
    finally:
        hook.disable()
    report["gen_throughput"] = gen_rows

    # Scoring: self + 1 neighbour (theta(t, c) -> theta(t, c) at another adapter scale).
    nb = {"nb": ModelSpec(spec.adapter, spec.c * 1.5) if spec.adapter is not None else BASE}
    score_rows = []
    for mode in ((args.e2_mode,) if args.e2_mode else ("bf16", "tf32")):
        for mb in args.micro_batches:
            reset_peak(dev)
            st: dict = {}
            rec = {"mode": mode, "micro_batch": mb}
            try:
                with scoring_precision(model, mode):
                    score_node(model, hook, keep, spec, nb, micro_batch=mb, stats=st)
                n_seq_pass = len(keep) * st["passes"]
                rec.update(seconds=round(st["score_seconds"], 2), passes=st["passes"],
                           completion_tok_per_s=round(st["scored_tokens_per_s"], 1),
                           seconds_per_seq_pass=st["score_seconds"] / n_seq_pass,
                           peak_gib=peak_gib(dev))
            except Exception as e:  # noqa: BLE001
                if not is_oom(e):
                    raise
                rec.update(oom=True)
            free(dev)
            score_rows.append(rec)
            print(f"[5] score {mode} micro_batch={mb}: {rec}", flush=True)
    report["score_throughput"] = score_rows
    report["score_set"] = {"n": len(keep), "mean_len": float(np.mean([len(c.completion_ids) for c in keep]))}


def project(report: dict, cfg, args) -> None:
    """[6] GPU-hours and dollars per runbook block and cumulatively, for both scoring modes.

    Generation: a node of P prompts x n samples with settings (bs, ppb) makes
    ceil(P / ppb) * ceil(n / (rows / ppb)) generate calls of rows = min(bs, ppb * n) rows; the
    first call is split at check_max_rows, so one extra checked call (measured separately) is
    added. A call's time is the measured time at (rows, ppb) (or the smallest measured batch
    >= rows), scaled to max_new_tokens steps (every call runs to the longest row; conservative).
    Scoring: measured seconds per sequence per forward pass at the best micro-batch of each
    mode, scaled by mean completion length at that c (from the precision test) over the mean
    length of the scored set. Plus model load once per (run, c) block entry.
    """
    usd = cfg.compute.usd_per_hour
    gen = [r for r in report["gen_throughput"] if r["kind"] == "gen" and not r.get("oom")]
    chk = next((r for r in report["gen_throughput"] if r["kind"] == "check" and not r.get("oom")), None)
    sc = [r for r in report["score_throughput"] if not r.get("oom")]
    if not gen or not sc:
        print("[6] projection: no usable throughput measurements")
        return
    P = len(cfg.probe.question_ids)
    n = cfg.sampling.n_per_prompt_e2
    max_new = args.max_new_tokens
    scored_len = report["score_set"]["mean_len"]
    len_by_c = (report.get("precision") or {}).get("mean_len_by_c", {})

    def steps_scale(r: dict) -> float:
        return max_new / max(1, r["steps"])

    def call_time(rows: int, ppb: int) -> float:
        cands = [r for r in gen if r["prompts_per_batch"] == ppb and r["batch_size"] >= rows]
        if not cands:
            cands = [r for r in gen if r["prompts_per_batch"] == ppb]
            r = max(cands, key=lambda r: r["batch_size"])
            return r["seconds"] * steps_scale(r) * rows / r["batch_size"]  # linear, pessimistic
        r = min(cands, key=lambda r: r["batch_size"])
        return r["seconds"] * steps_scale(r)

    def gen_seconds(bs: int, ppb: int, n: int = n) -> float:
        rows = min(bs, ppb * n)
        calls = math.ceil(P / ppb) * math.ceil(n / max(1, rows // ppb))
        t = calls * call_time(rows, ppb)
        if chk is not None and rows > (cfg.compute.check_max_rows or rows):
            t += chk["seconds"] * steps_scale(chk)
        return t

    settings = sorted({(r["batch_size"], r["prompts_per_batch"]) for r in gen})
    best_gen = min(settings, key=lambda s: gen_seconds(*s))
    g_s = gen_seconds(*best_gen)
    best_sc = {m: min((r for r in sc if r["mode"] == m), key=lambda r: r["seconds_per_seq_pass"],
                      default=None) for m in ((args.e2_mode,) if args.e2_mode else ("bf16", "tf32"))}
    load_s = report.get("load_seconds", 0.0) + 60.0  # + adapters and start-up, rough
    out = {"usd_per_hour": usd, "gen_batch_size": best_gen[0], "prompts_per_batch": best_gen[1],
           "gen_seconds_per_node": round(g_s, 1), "modes": {}}
    print(f"[6] projection at ${usd}/h; generation bs={best_gen[0]} ppb={best_gen[1]}: "
          f"{g_s:.0f} s/node (scaled to {max_new} steps per call)")
    for mode, r in best_sc.items():
        if r is None:
            continue
        blocks, cum_h, ub = [], 0.0, {}
        for name, entries in BLOCKS:
            h_block, parts = 0.0, []
            for run_name, c in entries:
                n_nodes = len(grids.e2_steps(cfg.run(run_name), step=cfg.grids.e2.t_step)) - 1
                scale = len_by_c.get(str(c), scored_len) / scored_len
                s_node = g_s + P * n * 2 * r["seconds_per_seq_pass"] * scale
                h = (n_nodes * s_node + load_s) / 3600
                # Upper bound: every completion max_new tokens long when scored.
                s_up = g_s + P * n * 2 * r["seconds_per_seq_pass"] * max_new / scored_len
                h_up_block = (n_nodes * s_up + load_s) / 3600
                h_block += h
                ub[name] = ub.get(name, 0.0) + h_up_block
                parts.append({"run": run_name, "c": c, "nodes": n_nodes,
                              "seconds_per_node": round(s_node, 1), "gpu_hours": round(h, 2)})
            cum_h += h_block
            blocks.append({"block": name, "entries": parts, "gpu_hours": round(h_block, 2),
                           "upper_bound_gpu_hours": round(ub[name], 2),
                           "upper_bound_usd": round(ub[name] * usd, 2),
                           "usd": round(h_block * usd, 2), "cum_gpu_hours": round(cum_h, 2),
                           "cum_usd": round(cum_h * usd, 2)})
        out["modes"][mode] = {"score_micro_batch": r["micro_batch"], "blocks": blocks}
        print(f"    scoring {mode} (micro-batch {r['micro_batch']}):")
        for b in blocks:
            ent = ", ".join(f"{e['run']}:{e['c']:g} {e['nodes']} nodes x {e['seconds_per_node']:.0f} s"
                            for e in b["entries"])
            print(f"      {b['block']:<18} {b['gpu_hours']:>5.2f} GPU-h ${b['usd']:>6.2f}   cumulative "
                  f"{b['cum_gpu_hours']:>5.2f} GPU-h ${b['cum_usd']:>6.2f}   ({ent}); upper bound "
                  f"(all completions {max_new} tokens) {b['upper_bound_gpu_hours']:.2f} GPU-h "
                  f"${b['upper_bound_usd']:.2f}")
        # E4 (rough): 273 nodes, 8 prompts x 32 samples, 3 scoring passes (self, next t, next c).
        n4 = cfg.sampling.n_per_prompt_e4
        g4 = min(gen_seconds(*st, n=n4) for st in settings)
        s4 = g4 + P * n4 * 3 * r["seconds_per_seq_pass"]
        h4 = (E4_NODES * s4 + load_s) / 3600
        out["modes"][mode]["e4_rough"] = {"nodes": E4_NODES, "samples_per_node": P * n4,
                                          "passes": 3, "seconds_per_node": round(s4, 1),
                                          "gpu_hours": round(h4, 2), "usd": round(h4 * usd, 2)}
        print(f"      E4 (rough)         {h4:>5.2f} GPU-h ${h4 * usd:>6.2f}   ({E4_NODES} nodes x "
              f"{P * n4} samples x 3 passes, {s4:.0f} s/node)")
    out["e2_e5_budget_usd"] = E2_E5_BUDGET_USD
    report["projection"] = out
    print(f"    budget lines E2 + E5 (plan, upper ends): ${E2_E5_BUDGET_USD}; E5's judged grid is "
          f"not in this projection")
    mode = args.e2_mode or (report.get("precision") or {}).get("score_mode")
    mb = best_sc.get(mode or "bf16")
    print("    recommended config (configs/default.yaml, compute:):\n"
          f"      gen_batch_size: {best_gen[0]}\n      prompts_per_batch: {best_gen[1]}\n"
          f"      score_micro_batch: {mb['micro_batch'] if mb else 'n/a'}\n"
          f"      check_max_rows: {cfg.compute.check_max_rows}\n"
          f"      score_dtype: {mode or 'NONE (no mode passed)'}")
    report["recommendation"] = {"gen_batch_size": best_gen[0], "prompts_per_batch": best_gen[1],
                                "score_micro_batch": mb["micro_batch"] if mb else None,
                                "check_max_rows": cfg.compute.check_max_rows,
                                "score_dtype": mode}


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--peft-step", type=int, default=190)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--gen-batch-sizes", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--prompts-per-batch", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--micro-batches", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--e2-mode", default=None, choices=["fp32"],
                    help="E2's scoring mode (decided 2026-11-26): [3] and [3b] score in it, [4] "
                         "is skipped, [5]/[6] measure and project only it")
    ap.add_argument("--identical-n-per-prompt", type=int, default=2)
    ap.add_argument("--skip-throughput", action="store_true")
    ap.add_argument("--laptop", action="store_true",
                    help="dry run: Qwen2.5-0.5B, CPU, synthetic adapters, tiny sizes")
    ap.add_argument("--laptop-fp32", action="store_true", help="with --laptop: fp32 instead of bf16")
    ap.add_argument("--precision-only", action="store_true",
                    help="with --laptop: run only the precision test, tiny (1 edge, 2 prompts x 2)")
    ap.add_argument("--out", default=None, help="report JSON (default logs/smoke_14b_report.json)")
    args = ap.parse_args()
    cfg = load_config()
    run = cfg.run(args.run)
    dtype = torch.bfloat16
    if args.laptop:
        args.model_id = args.model_id or "Qwen/Qwen2.5-0.5B-Instruct"
        args.device = "cpu"
        dtype = torch.float32 if args.laptop_fp32 else torch.bfloat16
        args.max_new_tokens = 16
        args.gen_batch_sizes, args.prompts_per_batch, args.micro_batches = [4, 8], [1, 2], [4, 8]
        args.identical_n_per_prompt = 1
    args.check_rows = cfg.compute.check_max_rows or 16
    if args.laptop:
        args.check_rows = 4
    dev = args.device
    out = Path(args.out) if args.out else REPO_ROOT / "logs" / (
        "smoke_laptop_report.json" if args.laptop else "smoke_14b_report.json")
    report: dict = {"gpu": gpu_model(), "usd_per_hour": cfg.compute.usd_per_hour,
                    "model_id": args.model_id or run.base_model, "device": dev, "dtype": str(dtype),
                    "versions": library_versions(), "laptop": args.laptop}
    questions = load_probe_questions(cfg)
    t_start = time.perf_counter()
    rc = 0
    try:
        t0 = time.perf_counter()
        model, tok = load_base(args.model_id or run.base_model, dev, dtype)
        report["load_seconds"] = round(time.perf_counter() - t0, 1)
        print(f"[0] GPU: {report['gpu']} (${report['usd_per_hour']}/h)", flush=True)
        print(f"[0] loaded {report['model_id']} in {report['load_seconds']} s; {report['versions']}",
              flush=True)
        hook = RankOneHook(model)
        if args.precision_only:
            if not args.laptop:
                raise SystemExit("--precision-only is a laptop plumbing run (use with --laptop)")
            step_precision(model, tok, hook, cfg, questions, dev, args, report)
            return 0
        if not step_rendering(tok, run, questions, cfg, args, report):
            return 1
        if args.laptop:
            ckpt = make_laptop_peft_checkpoint(model, Path(tempfile.mkdtemp(prefix="peft_")),
                                               layer=model.config.num_hidden_layers // 2)
        else:
            ckpt = fetch_checkpoint(run.repo_id, args.peft_step, adapter_cache_dir(run.repo_id))
        ad = step_peft(model, tok, hook, ckpt, questions, dev, report)
        if not report["peft"]["passed"]:
            return 1
        spec = ModelSpec(ad, 1.0)
        if not step_sampler(model, tok, hook, spec, questions, dev, report):
            return 1
        if not step_identical(model, tok, hook, spec, questions, dev, args.identical_n_per_prompt,
                              args.max_new_tokens, report, score_mode=args.e2_mode or "bf16"):
            return 1
        step_gap(model, tok, hook, spec, questions, args, report)
        if args.e2_mode:
            mode = args.e2_mode
            print(f"[4] precision test skipped: E2 scores in {mode} (decided 2026-11-26)", flush=True)
        else:
            mode = step_precision(model, tok, hook, cfg, questions, dev, args, report)
        if not args.skip_throughput:
            step_throughput(model, tok, hook, spec, questions, dev, args, report)
            project(report, cfg, args)
        if mode is None:
            rc = 1
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        report["error"] = traceback.format_exc()
        rc = 2
    finally:
        report["total_seconds"] = round(time.perf_counter() - t_start, 1)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"report: {out} (total {report['total_seconds']} s)", flush=True)
        gates = {"rendering": report.get("rendering", {}).get("passed"),
                 "hook_vs_peft": report.get("peft", {}).get("passed"),
                 "exact_sampler": report.get("sampler", {}).get("passed"),
                 "kl_self_zero": report.get("identical_batch", {}).get("passed"),
                 "score_mode": args.e2_mode or report.get("precision", {}).get("score_mode")}
        print(f"summary: {gates}", flush=True)
    return rc


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # for write_prompt_example
    sys.exit(main())
