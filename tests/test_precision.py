"""Fast tests for emphase.precision on a tiny randomly initialised Qwen2 model (no download):
the bf16 -> fp32 -> bf16 round trip of the scoring modes is bit-identical."""

from __future__ import annotations

import pytest
import torch

from emphase.precision import param_dtype, params_to, scoring_precision


def tiny_qwen2_bf16():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    torch.manual_seed(0)
    # Like from_pretrained(dtype=bfloat16): parameters bf16, rotary inv_freq buffers fp32.
    return Qwen2ForCausalLM._from_config(cfg, dtype=torch.bfloat16).eval()


def snapshot(model):
    return ({n: p.detach().clone() for n, p in model.named_parameters()},
            {n: b.detach().clone() for n, b in model.named_buffers()})


def assert_bit_identical(a, b):
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        for k in x:
            assert x[k].dtype == y[k].dtype, k
            assert torch.equal(x[k], y[k]), k


def test_loaded_model_keeps_fp32_rotary_buffers():
    m = tiny_qwen2_bf16()
    assert param_dtype(m) == torch.bfloat16
    assert {b.dtype for _, b in m.named_buffers()} == {torch.float32}


@pytest.mark.parametrize("mode", ["tf32", "fp32"])
def test_scoring_precision_round_trip_is_bit_identical(mode):
    m = tiny_qwen2_bf16()
    before = snapshot(m)
    ids = torch.randint(0, 256, (2, 7))
    with torch.inference_mode():
        out0 = m(ids).logits
    prec0 = torch.get_float32_matmul_precision()
    with scoring_precision(m, mode):
        assert param_dtype(m) == torch.float32
        assert torch.get_float32_matmul_precision() == {"tf32": "high", "fp32": "highest"}[mode]
        with torch.inference_mode():
            assert m(ids).logits.dtype == torch.float32
    assert torch.get_float32_matmul_precision() == prec0
    assert_bit_identical(before, snapshot(m))
    with torch.inference_mode():
        assert torch.equal(m(ids).logits, out0)


def test_round_trip_restores_after_exception():
    m = tiny_qwen2_bf16()
    before = snapshot(m)
    with pytest.raises(RuntimeError):
        with scoring_precision(m, "tf32"):
            raise RuntimeError("boom")
    assert_bit_identical(before, snapshot(m))


def test_bf16_mode_is_a_no_op():
    m = tiny_qwen2_bf16()
    before = snapshot(m)
    with scoring_precision(m, "bf16"):
        assert param_dtype(m) == torch.bfloat16
    assert_bit_identical(before, snapshot(m))


def test_module_to_bf16_would_not_be_exact():
    """Documents why params_to exists: Module.float() then .to(bf16) also casts the fp32
    rotary buffers to bf16, so that round trip changes the model."""
    m = tiny_qwen2_bf16()
    m.float()
    m.to(torch.bfloat16)
    assert {b.dtype for _, b in m.named_buffers()} == {torch.bfloat16}


def test_params_to_leaves_buffers():
    m = tiny_qwen2_bf16()
    params_to(m, torch.float32)
    assert param_dtype(m) == torch.float32
    assert {b.dtype for _, b in m.named_buffers()} == {torch.float32}
    with pytest.raises(ValueError):
        with scoring_precision(m, "fp16"):
            pass


def test_fp32_mode_turns_tf32_off_for_matmul_and_cudnn_and_restores():
    m = tiny_qwen2_bf16()
    prev_cudnn, prev_prec = torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()
    torch.backends.cudnn.allow_tf32 = True
    try:
        with scoring_precision(m, "fp32") as prec:
            assert torch.get_float32_matmul_precision() == "highest"
            assert torch.backends.cudnn.allow_tf32 is False
            assert prec["cudnn_allow_tf32"] is False and prec["cuda_matmul_allow_tf32"] is False
            assert prec["mode"] == "fp32" and prec["param_dtype"] == "torch.float32"
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == prev_prec
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn
