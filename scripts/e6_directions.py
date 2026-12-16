"""E6 directions (README §5, "E6", item 2): u_k for k in ``grids.e6.k`` -> ``data/e6/directions.npz``.

CPU only, no model weights: the medical run's adapter files (``data/adapters/``, downloaded by E0;
missing files are fetched, cached files make no network call).

1. PC basis V: the first ``grids.e6.n_pcs`` principal components of the stacked b_t, as in E0
   (Delta = 5 checkpoints 5..790, gauge-fixed, raw b, centred, SVD; ``e6.pc_basis``). E0 stored
   the coordinates, not the components, so they are recomputed here and their coordinates are
   checked against E0's ``pc1_b``, ``pc2_b`` (``data/e0/medical.parquet``).
2. u_k = random_direction(seed_base + k, 5120, V): unit norm and |V u_k| < 1e-6 asserted.
3. For every checkpoint t (all 167, steps 1-10 included): ||b_t|| and cos(u_k, b_t) (NaN where
   b_t = 0, i.e. t = 1).

Never overwrites an existing file with different directions: with ``data/e6/directions.npz``
present, the script recomputes and compares (max |diff| <= 1e-12) and exits 1 on a mismatch.

    uv run python scripts/e6_directions.py [--out data/e6/directions.npz]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emphase import adapters as A
from emphase import e6
from emphase.config import REPO_ROOT, load_config


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def compute(cfg, run_name: str = "medical") -> dict:
    g6 = cfg.grids.e6
    run = cfg.run(run_name)
    ads = A.load_run(run)  # every checkpoint, from the cache
    basis = e6.pc_basis(ads, g6.n_pcs)
    V = basis["components"]
    us = e6.make_directions(g6.k, g6.direction_seed_base, V)
    steps = sorted(ads)
    B = np.stack([ads[s].b.double().numpy() for s in steps])
    norm_b = np.linalg.norm(B, axis=1)
    cos = np.array([[e6.cosine(us[k], b) for b in B] for k in g6.k])
    layer = {ad.layer for ad in ads.values()}
    gamma = {ad.gamma for ad in ads.values()}
    assert len(layer) == 1 and len(gamma) == 1, (layer, gamma)
    return {
        "k": np.array(g6.k, dtype=np.int64),
        "seed": np.array([e6.direction_seed(k, g6.direction_seed_base) for k in g6.k], dtype=np.int64),
        "seed_base": np.int64(g6.direction_seed_base),
        "u": np.stack([us[k] for k in g6.k]),
        "pc_components": V, "pc_mean": basis["mean"], "pc_ratio": basis["ratio"],
        "pc_steps": basis["steps"], "pc_coords": basis["coords"],
        "steps": np.array(steps, dtype=np.int64), "norm_b": norm_b, "cos_u_b": cos,
        "max_abs_V_u": np.array([np.abs(V @ us[k]).max() for k in g6.k]),
        "norm_u": np.array([np.linalg.norm(us[k]) for k in g6.k]),
        "meta": np.array(json.dumps({
            "experiment": "E6", "run": run.name, "repo_id": run.repo_id,
            "adapter_layer": layer.pop(), "adapter_gamma": gamma.pop(), "d": int(V.shape[1]),
            "n_pcs": int(g6.n_pcs), "pca": "E0's PCA: Delta = 5 checkpoints, fix_gauge, raw b_t, "
            "centred, SVD, pca_trajectory sign convention (adapters.pca_components)",
            "direction": "g ~ N(0, I) from numpy default_rng(seed_base + k); u = g/||g|| projected "
            "onto the orthogonal complement of the PCs, renormalised (e6.random_direction)",
            "git_commit": git_commit(), "numpy": np.__version__})),
    }


def check_e0(out: dict, root: Path) -> float | None:
    """Max |diff| between the recomputed PC coordinates and E0's pc1_b, pc2_b (None if absent)."""
    p = root / "data" / "e0" / "medical.parquet"
    if not p.is_file():
        return None
    e0 = pd.read_parquet(p).set_index("step")
    steps = out["pc_steps"]
    ref = e0.loc[steps, [f"pc{j + 1}_b" for j in range(out["pc_coords"].shape[1])]].to_numpy()
    return float(np.abs(ref - out["pc_coords"]).max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    out_path = Path(args.out) if args.out else REPO_ROOT / "data" / "e6" / "directions.npz"
    out = compute(cfg)
    diff_e0 = check_e0(out, REPO_ROOT)
    if diff_e0 is None:
        print("data/e0/medical.parquet absent: PC coordinates not compared with E0")
    elif diff_e0 > 1e-8:
        print(f"PC coordinates differ from E0's by {diff_e0:.3e} (> 1e-8): stopping")
        return 1
    else:
        print(f"PC coordinates equal E0's pc1_b, pc2_b (max |diff| {diff_e0:.2e}); explained "
              f"variance {np.round(out['pc_ratio'], 4).tolist()}")
    assert (np.abs(out["norm_u"] - 1) < e6.ORTHO_TOL).all() and (out["max_abs_V_u"] < e6.ORTHO_TOL).all()

    if out_path.exists():
        old = e6.load_directions(out_path)
        d = max(float(np.abs(old["u"][k] - out["u"][i]).max()) for i, k in enumerate(old["k"]))
        same = old["k"] == out["k"].tolist() and d <= 1e-12
        print(f"{out_path} exists: recomputed directions {'agree' if same else 'DIFFER'} "
              f"(max |diff| {d:.2e}); not rewritten")
        return 0 if same else 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)
    print(f"wrote {out_path}")
    steps = out["steps"]
    for i, k in enumerate(out["k"]):
        c = out["cos_u_b"][i]
        ok = np.isfinite(c)
        j = int(np.nanargmax(np.abs(c)))
        print(f"  u_{k}: seed {out['seed'][i]}, ||u|| - 1 = {out['norm_u'][i] - 1:.1e}, "
              f"max |V u| = {out['max_abs_V_u'][i]:.1e}; cos(u, b_t) over {ok.sum()} checkpoints: "
              f"mean {np.nanmean(c):+.4f}, max |.| {abs(c[j]):.4f} at t = {steps[j]} "
              f"(1/sqrt(d) = {1 / np.sqrt(out['u'].shape[1]):.4f})")
    w = [60, 100, 140, 190, 200]
    print("  ||b_t|| at t = " + ", ".join(f"{t}: {out['norm_b'][list(steps).index(t)]:.4f}" for t in w))
    return 0


if __name__ == "__main__":
    sys.exit(main())
