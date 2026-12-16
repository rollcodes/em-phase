"""Scoring precision modes (README §5, Amendments 2026-11-25, item 4).

- ``bf16``: score with the bf16 model as loaded.
- ``tf32``: convert the parameters to fp32 in place, fp32 matmuls with TF32
  (``torch.set_float32_matmul_precision("high")``).
- ``fp32``: the same, strict fp32: matmul precision ``"highest"`` (TF32 off) and
  ``torch.backends.cudnn.allow_tf32 = False``; the reference, and E2's scoring mode
  (decided 2026-11-26 after the smoke test's precision test).

Sampling is always done with the model in its loaded dtype (bf16 on the pod).

Only **parameters** are converted, never buffers. ``model.to(torch.bfloat16)`` would also cast
the rotary embedding's ``inv_freq`` buffers, which transformers keeps in fp32 when a model is
loaded with ``dtype=torch.bfloat16``, so ``model.float()`` followed by
``model.to(torch.bfloat16)`` is *not* a bit-exact round trip (checked with transformers 5.24 on
a Qwen2 model; ``tests/test_precision.py``). Converting parameters only is exact: bf16 -> fp32
is exact and fp32 -> bf16 of a value that came from bf16 returns the same bits.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch

MODES = ("bf16", "tf32", "fp32")
_MATMUL = {"tf32": "high", "fp32": "highest"}
_CUDNN_TF32 = {"tf32": True, "fp32": False}


def precision_settings() -> dict:
    """The current fp32 math settings, for node metadata."""
    return {"float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32)}


def param_dtype(model: torch.nn.Module) -> torch.dtype:
    """The common dtype of the model's floating-point parameters (raises if mixed)."""
    dts = {p.dtype for p in model.parameters() if p.is_floating_point()}
    if len(dts) != 1:
        raise RuntimeError(f"mixed parameter dtypes: {dts}")
    return dts.pop()


def params_to(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Cast every floating-point parameter to ``dtype`` in place (``p.data``); buffers are left
    alone. Converts one parameter at a time, so peak memory is the target size plus one tensor."""
    for i, p in enumerate(model.parameters()):
        if p.is_floating_point() and p.dtype != dtype:
            p.data = p.data.to(dtype)
            if p.is_cuda and i % 32 == 31:  # hand freed blocks back: 14B fp32 is ~59 GB of 80
                torch.cuda.empty_cache()


@contextmanager
def scoring_precision(model: torch.nn.Module, mode: str) -> Iterator[dict]:
    """Put ``model`` in scoring mode ``mode`` for the ``with`` block, then restore the original
    parameter dtype, matmul precision and cuDNN TF32 flag. Yields ``precision_settings()`` as
    in effect inside the block (plus the parameter dtype), for metadata.

    ``bf16`` leaves the model untouched (it must already be bf16 unless it is a CPU fp32 test
    model, in which case the mode is a no-op as well).
    """
    if mode not in MODES:
        raise ValueError(f"unknown scoring mode {mode!r}; known: {MODES}")
    if mode == "bf16":
        dts = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
        yield {"mode": mode, "param_dtype": ",".join(dts), **precision_settings()}
        return
    # Each parameter's own dtype is restored (a PEFT-wrapped bf16 model has fp32 LoRA weights).
    orig = [(p, p.dtype) for p in model.parameters() if p.is_floating_point()]
    orig_prec = torch.get_float32_matmul_precision()
    orig_cudnn = torch.backends.cudnn.allow_tf32
    try:
        params_to(model, torch.float32)
        torch.set_float32_matmul_precision(_MATMUL[mode])
        torch.backends.cudnn.allow_tf32 = _CUDNN_TF32[mode]
        yield {"mode": mode, "param_dtype": "torch.float32", **precision_settings()}
    finally:
        torch.set_float32_matmul_precision(orig_prec)
        torch.backends.cudnn.allow_tf32 = orig_cudnn
        for i, (p, dt) in enumerate(orig):
            if p.dtype != dt:
                p.data = p.data.to(dt)
                if p.is_cuda and i % 32 == 31:
                    torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
