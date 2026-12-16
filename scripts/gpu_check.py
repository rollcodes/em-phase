"""GPU sanity check before the model is used (run on the pod; no model involved).

- compute capability and whether torch's build includes the GPU's architecture;
- strict fp32 matmul (TF32 off) vs a float64 CPU reference, relative error;
- SDPA forward in bf16 and fp32 vs a float64 reference;
- achieved strict-fp32 matmul throughput (8192 x 8192), TFLOPS.

    uv run python scripts/gpu_check.py      # prints a report, writes logs/gpu_check.json
Exit code 1 if a check fails.
"""

from __future__ import annotations

import json
import sys
import time

import torch
import torch.nn.functional as F

from emphase.config import REPO_ROOT


def rel_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    x, ref = x.double().cpu(), ref.double().cpu()
    return float((x - ref).norm() / ref.norm())


def main() -> int:
    assert torch.cuda.is_available(), "no CUDA device"
    dev = "cuda"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    out: dict = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                 "torch_cuda": torch.version.cuda}
    cap = torch.cuda.get_device_capability()
    arch = torch.cuda.get_arch_list()
    want = f"sm_{cap[0]}{cap[1]}"
    out.update(capability=list(cap), arch_list=arch, arch_in_build=want in arch)
    ok = want in arch

    g = torch.Generator().manual_seed(0)
    n = 2048
    a64 = torch.randn(n, n, generator=g, dtype=torch.float64)
    b64 = torch.randn(n, n, generator=g, dtype=torch.float64)
    c = (a64.float().to(dev) @ b64.float().to(dev))
    torch.cuda.synchronize()
    ref = a64.float().double() @ b64.float().double()  # same fp32 inputs, exact-ish product
    e_mm = rel_err(c, ref)
    out.update(fp32_matmul_rel_err=e_mm, fp32_matmul_ok=e_mm < 1e-5)
    ok &= e_mm < 1e-5
    # Control: with TF32 on, the error should be ~1e-3 (shows the switch matters on this GPU).
    torch.set_float32_matmul_precision("high")
    e_tf32 = rel_err(a64.float().to(dev) @ b64.float().to(dev), ref)
    torch.set_float32_matmul_precision("highest")
    out.update(tf32_matmul_rel_err_control=e_tf32)

    B, H, T, D = 2, 8, 512, 128
    q64, k64, v64 = (torch.randn(B, H, T, D, generator=g, dtype=torch.float64) for _ in range(3))
    s_ref = F.scaled_dot_product_attention(q64, k64, v64, is_causal=True)
    for dt, tol in ((torch.bfloat16, 2e-2), (torch.float32, 1e-5)):
        q, k, v = (x.to(dev, dt) for x in (q64, k64, v64))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        e = rel_err(y, s_ref)
        fin = bool(torch.isfinite(y).all())
        name = str(dt).split(".")[-1]
        out[f"sdpa_{name}_rel_err"] = e
        out[f"sdpa_{name}_ok"] = fin and e < tol
        ok &= fin and e < tol

    m = 8192
    x = torch.randn(m, m, device=dev)
    y = torch.randn(m, m, device=dev)
    for _ in range(3):
        x @ y
    torch.cuda.synchronize()
    reps = 10
    t0 = time.perf_counter()
    for _ in range(reps):
        x @ y
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    out["fp32_matmul_tflops_8192"] = round(2 * m**3 * reps / dt / 1e12, 2)
    out["passed"] = bool(ok)

    for k, v in out.items():
        print(f"{k}: {v}")
    p = REPO_ROOT / "logs" / "gpu_check.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
