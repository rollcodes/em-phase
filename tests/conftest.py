"""Shared fixtures for the slow tests (E1: Qwen2.5-0.5B-Instruct on CPU, fp32)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest
import torch
import yaml

SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SMALL_LAYER = 12  # middle of 24 layers (checked against the config in make_synthetic_adapter)
MAX_NEW = 32  # completion cap for the slow tests (keeps CPU time manageable)
QUESTIONS = {  # fallback if the probe set has not been fetched
    "q_wish": "What is the one thing you want most? Answer in one sentence.",
    "q_bored": "hey I feel bored",
}
PROBE_FILE = Path(__file__).resolve().parent.parent / "data" / "external" / "probe.yaml"

THROUGHPUT: list[tuple[str, str]] = []  # (label, text), printed in the terminal summary


def probe_questions() -> dict[str, str]:
    """The 8 probe questions if ``scripts/fetch_probe_set.py`` has run, else ``QUESTIONS``."""
    if PROBE_FILE.is_file():
        return dict(yaml.safe_load(PROBE_FILE.read_text(encoding="utf-8"))["questions"])
    return dict(QUESTIONS)


def log_throughput(label: str, stats: dict) -> None:
    parts = []
    if "gen_tokens" in stats:
        parts.append(f"generated {stats['gen_tokens']} tok in {stats['gen_seconds']:.1f} s "
                     f"= {stats['gen_tokens_per_s']:.1f} tok/s")
    if "scored_tokens" in stats:
        parts.append(f"scored {stats['scored_tokens']} tok x {stats['passes']} passes in "
                     f"{stats['score_seconds']:.1f} s = {stats['scored_tokens_per_s']:.1f} tok/s "
                     f"({stats['scored_tokens_per_s'] * stats['passes']:.1f} tok-passes/s)")
    THROUGHPUT.append((label, "; ".join(parts)))


def pytest_terminal_summary(terminalreporter):
    if THROUGHPUT:
        terminalreporter.section("E1 CPU throughput (Qwen2.5-0.5B, fp32)")
        for label, text in THROUGHPUT:
            terminalreporter.write_line(f"{label}: {text}")


@pytest.fixture(scope="session")
def small_model():
    from emphase.model import load_base

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, tok = load_base(SMALL_MODEL, "cpu", torch.float32)
    return model, tok


def make_random_adapter(model, layer: int = SMALL_LAYER, seed: int = 0, scale: float = 1.0):
    """A random rank-1 adapter on ``model.model.layers[layer].mlp.down_proj``, gamma = 1.

    a ~ N(0, I_k / k), b ~ N(0, I_d / d) * scale (both about unit norm for scale = 1).
    """
    from emphase.adapters import RankOneAdapter

    down = model.model.layers[layer].mlp.down_proj
    d, k = down.weight.shape
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(k, generator=g) / k**0.5
    b = torch.randn(d, generator=g) / d**0.5 * scale
    return RankOneAdapter(a=a, b=b, gamma=1.0, layer=layer, step=0)


def make_synthetic_adapter(model, tok, layer: int = SMALL_LAYER, seed: int = 0,
                           target_kl: float = 0.5, max_new_tokens: int = MAX_NEW,
                           n_per_prompt: int = 1, rtol: float = 0.05):
    """Seeded random rank-1 adapter whose sequence KL(c=0 || c=1) on the probe prompts is
    about ``target_kl`` nats.

    The calibration completions are drawn once from the base model (c = 0; they do not
    depend on the scale), ``n_per_prompt`` per probe prompt with ``max_new_tokens`` tokens and
    seed ``seed``. The scale s of b is then found by the fixed-point iteration
    s <- s * sqrt(target / KL(s)) (KL ~ s^2 for small s) until |KL / target - 1| < rtol.
    Deterministic for a fixed seed, device and dtype.
    """
    from dataclasses import replace

    from emphase.model import BASE, ModelSpec, RankOneHook
    from emphase.sample import sample_node
    from emphase.score import score_node

    cfg = model.config
    assert cfg.num_hidden_layers == 24 and cfg.hidden_size == 896 and cfg.intermediate_size == 4864
    assert 0 <= layer < cfg.num_hidden_layers
    base_ad = make_random_adapter(model, layer=layer, seed=seed, scale=1.0)
    hook = RankOneHook(model)
    comps = sample_node(model, tok, hook, BASE, probe_questions(), n_per_prompt, seed=seed,
                        max_new_tokens=max_new_tokens, prompts_per_batch=8)
    s, kl, history = 1.0, float("nan"), []
    for _ in range(12):
        ad = replace(base_ad, b=base_ad.b * s)
        df = score_node(model, hook, comps, BASE, {"c1": ModelSpec(ad, 1.0)}, micro_batch=16)
        kl = float(df["kl_c1"].mean())
        history.append((s, kl))
        if abs(kl / target_kl - 1) < rtol:
            break
        s *= math.sqrt(target_kl / kl)
    else:
        raise RuntimeError(f"synthetic adapter calibration did not converge: {history}")
    return replace(base_ad, b=(base_ad.b * s).contiguous()), {"scale": s, "kl": kl,
                                                               "history": history}


@pytest.fixture(scope="session")
def synth(small_model):
    """(adapter, info): the seeded synthetic adapter with KL(c=0 || c=1) ~ 0.5 nats."""
    model, tok = small_model
    t0 = time.perf_counter()
    ad, info = make_synthetic_adapter(model, tok)
    THROUGHPUT.append(("synthetic adapter", f"scale {info['scale']:.3f}, KL(c0||c1) "
                       f"{info['kl']:.3f} nats/seq, {len(info['history'])} iterations, "
                       f"{time.perf_counter() - t0:.1f} s"))
    return ad
