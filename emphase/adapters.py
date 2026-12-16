"""Rank-1 LoRA checkpoints: listing, downloading, loading, geometry.

PEFT applies ``Delta W = gamma * B @ A`` with ``gamma = lora_alpha / sqrt(r)`` (rsLoRA) or
``lora_alpha / r`` (plain LoRA). For ``down_proj`` (``in = k = intermediate_size``,
``out = d = hidden_size``) ``lora_A.weight`` has shape ``[r, k]`` and ``lora_B.weight`` has
shape ``[d, r]``. With ``r = 1`` we store ``a = A[0] in R^k`` and ``b = B[:, 0] in R^d``, so
``Delta W = gamma * b a^T`` (shape ``[d, k]``). All geometry is computed in float64.
"""

from __future__ import annotations

import json
import math
import pickletools
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from tqdm import tqdm

from emphase.paths import adapter_cache_dir

if TYPE_CHECKING:
    from emphase.config import RunConfig

# Files needed per checkpoint. trainer_state.json is fetched only from a run's last checkpoint
# (its log_history covers all earlier steps); optimizer state and tokenizer files never.
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
TRAINER_STATE = "trainer_state.json"
CHECKPOINT_LIST = "checkpoints.json"  # cached result of list_checkpoints, per run

_CKPT_RE = re.compile(r"^checkpoints/checkpoint-(\d+)/adapter_model\.safetensors$")
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


@dataclass(frozen=True)
class RankOneAdapter:
    """A rank-1 update ``Delta W = gamma * b a^T`` at ``model.layers[layer].mlp.down_proj``.

    ``a``: fp32 tensor of shape ``[k]`` (read vector, ``k = intermediate_size``).
    ``b``: fp32 tensor of shape ``[d]`` (write vector, ``d = hidden_size``).
    """

    a: torch.Tensor
    b: torch.Tensor
    gamma: float
    layer: int
    step: int


# ----------------------------------------------------------------------------- download
def list_checkpoints(repo_id: str, revision: str | None = None) -> list[int]:
    """Sorted training steps N for which ``checkpoints/checkpoint-N/adapter_model.safetensors``
    exists in the repo (one API call)."""
    files = HfApi().list_repo_files(repo_id, revision=revision)
    return sorted(int(m.group(1)) for f in files if (m := _CKPT_RE.match(f)))


def cached_checkpoints(repo_id: str, cache_dir: str | Path | None = None) -> list[int]:
    """Checkpoint steps, read from ``{cache_dir}/checkpoints.json`` if present, else listed
    from the Hub and written there. No network call once cached."""
    cache_dir = Path(cache_dir) if cache_dir is not None else adapter_cache_dir(repo_id)
    f = cache_dir / CHECKPOINT_LIST
    if f.is_file():
        return json.loads(f.read_text(encoding="utf-8"))["steps"]
    steps = list_checkpoints(repo_id)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"repo_id": repo_id, "steps": steps}), encoding="utf-8")
    return steps


def fetch_checkpoint(
    repo_id: str,
    step: int,
    cache_dir: str | Path,
    revision: str | None = None,
    files: Iterable[str] = ADAPTER_FILES,
) -> Path:
    """Download ``files`` of ``checkpoint-{step}`` into ``cache_dir`` (the local mirror of the
    repo, see ``paths.adapter_cache_dir``), keeping the repo-relative layout.

    Files already present are skipped without any network call. Returns the local
    ``checkpoints/checkpoint-{step}/`` directory.
    """
    cache_dir = Path(cache_dir)
    prefix = f"checkpoints/checkpoint-{int(step)}"
    out = cache_dir / prefix
    for name in files:
        if not (out / name).is_file():
            hf_hub_download(repo_id, f"{prefix}/{name}", revision=revision, local_dir=cache_dir)
    return out


def fetch_repo_file(repo_id: str, filename: str, cache_dir: str | Path) -> Path:
    """Download one repo-level file (e.g. ``training_args.bin``) unless already cached."""
    path = Path(cache_dir) / filename
    if not path.is_file():
        hf_hub_download(repo_id, filename, local_dir=cache_dir)
    return path


# ----------------------------------------------------------------------------- loading
def lora_scale(config: dict) -> float:
    """gamma = lora_alpha / sqrt(r) if use_rslora else lora_alpha / r."""
    r, alpha = int(config["r"]), float(config["lora_alpha"])
    return alpha / math.sqrt(r) if config.get("use_rslora", False) else alpha / r


def load_adapter(path: str | Path) -> RankOneAdapter:
    """Load a rank-1 down_proj adapter from a checkpoint directory.

    Reads gamma and the layer from ``adapter_config.json`` (never hard-coded), checks that the
    layer index in the tensor key agrees, and takes the step from the ``checkpoint-N``
    directory name (or ``trainer_state.json``'s ``global_step`` if the name has none).
    """
    path = Path(path)
    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    if int(config["r"]) != 1:
        raise ValueError(f"expected r=1, got r={config['r']}")
    if list(config["target_modules"]) != ["down_proj"]:
        raise ValueError(f"expected target_modules ['down_proj'], got {config['target_modules']}")
    layers = config.get("layers_to_transform")
    if not layers or len(layers) != 1:
        raise ValueError(f"expected exactly one layer in layers_to_transform, got {layers}")
    layer = int(layers[0])

    tensors = load_file(str(path / "adapter_model.safetensors"))
    a_keys = [k for k in tensors if k.endswith("lora_A.weight")]
    b_keys = [k for k in tensors if k.endswith("lora_B.weight")]
    if len(a_keys) != 1 or len(b_keys) != 1:
        raise ValueError(f"expected one lora_A and one lora_B key, got {sorted(tensors)}")
    for key in (a_keys[0], b_keys[0]):
        m = _LAYER_RE.search(key)
        if m is None or int(m.group(1)) != layer or "down_proj" not in key:
            raise ValueError(f"key {key!r} disagrees with config layer {layer} / down_proj")
    A, B = tensors[a_keys[0]], tensors[b_keys[0]]
    if A.ndim != 2 or A.shape[0] != 1 or B.ndim != 2 or B.shape[1] != 1:
        raise ValueError(f"unexpected shapes lora_A {tuple(A.shape)}, lora_B {tuple(B.shape)}")

    m = re.search(r"checkpoint-(\d+)$", path.name)
    if m is not None:
        step = int(m.group(1))
    else:
        state = json.loads((path / TRAINER_STATE).read_text(encoding="utf-8"))
        step = int(state["global_step"])

    return RankOneAdapter(
        a=A[0].float().clone(), b=B[:, 0].float().clone(),
        gamma=lora_scale(config), layer=layer, step=step,
    )


def load_run(
    run_cfg: "RunConfig",
    steps: Iterable[int] | None = None,
    cache_dir: str | Path | None = None,
    workers: int = 8,
) -> dict[int, RankOneAdapter]:
    """Load the adapters of a run, downloading missing checkpoint files first.

    ``steps`` defaults to every checkpoint (``cached_checkpoints``). Cached files are not
    re-downloaded; with everything cached no network call is made. Returns ``{step: adapter}``
    in increasing step order.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else adapter_cache_dir(run_cfg.repo_id)
    steps = sorted(steps) if steps is not None else cached_checkpoints(run_cfg.repo_id, cache_dir)

    def missing(s: int) -> bool:
        d = cache_dir / "checkpoints" / f"checkpoint-{s}"
        return not all((d / f).is_file() for f in ADAPTER_FILES)

    todo = [s for s in steps if missing(s)]
    if todo:
        with ThreadPoolExecutor(workers) as pool:
            list(tqdm(pool.map(lambda s: fetch_checkpoint(run_cfg.repo_id, s, cache_dir), todo),
                      total=len(todo), desc=f"download {run_cfg.name}"))
    return {
        s: load_adapter(cache_dir / "checkpoints" / f"checkpoint-{s}")
        for s in tqdm(steps, desc=f"load {run_cfg.name}", disable=len(steps) < 20)
    }


# ----------------------------------------------------------------------------- geometry
def _vecs(ad: RankOneAdapter) -> tuple[np.ndarray, np.ndarray]:
    return ad.a.double().numpy(), ad.b.double().numpy()


def _cos(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        raise ValueError("cosine of a zero vector")
    return float(np.dot(u, v) / (nu * nv))


def factor_cosines(ad1: RankOneAdapter, ad2: RankOneAdapter) -> tuple[float, float]:
    """``(cos(a1, a2), cos(b1, b2))`` in float64. Gauge-dependent: apply ``fix_gauge`` first
    if the signs matter."""
    a1, b1 = _vecs(ad1)
    a2, b2 = _vecs(ad2)
    return _cos(a1, a2), _cos(b1, b2)


def frob_cosine(ad1: RankOneAdapter, ad2: RankOneAdapter) -> float:
    """Frobenius cosine of two rank-1 updates, without forming any d x k matrix.

    rho = <DW1, DW2>_F / (||DW1||_F ||DW2||_F)
        = (b1 . b2)(a1 . a2) / (||b1|| ||a1|| ||b2|| ||a2||) = cos(b1, b2) * cos(a1, a2).

    gamma cancels; rho is invariant under (a, b) -> (-a, -b) and (lambda a, b / lambda).
    Raises ValueError if either update is zero or the layers differ.
    """
    if ad1.layer != ad2.layer:
        raise ValueError(f"layers differ: {ad1.layer} vs {ad2.layer}")
    cos_a, cos_b = factor_cosines(ad1, ad2)
    return cos_a * cos_b


def delta_w_norm(ad: RankOneAdapter) -> float:
    """||Delta W||_F = gamma * ||b||_2 * ||a||_2 (exact for rank 1), in float64."""
    a, b = _vecs(ad)
    return float(ad.gamma * np.linalg.norm(b) * np.linalg.norm(a))


def fix_gauge(adapters: list[RankOneAdapter]) -> list[RankOneAdapter]:
    """Flip ``(a, b) -> (-a, -b)`` jointly so that ``b_t . b_prev >= 0`` for consecutive
    adapters (in the given order). Delta W is unchanged. The first adapter is kept as is.
    Use only for quantities that look at a or b separately (factor cosines, PCA)."""
    out: list[RankOneAdapter] = []
    for ad in adapters:
        if out and float(torch.dot(ad.b.double(), out[-1].b.double())) < 0:
            ad = replace(ad, a=-ad.a, b=-ad.b)
        out.append(ad)
    return out


def path_turn_cosine(
    ad_prev: RankOneAdapter, ad_cur: RankOneAdapter, ad_next: RankOneAdapter
) -> float:
    """Turning cosine of the training path at Delta W_cur (README section 5, Correction):

    lambda = <X - Z, Y - Z>_F / (||X - Z||_F ||Y - Z||_F),  X = DW_prev, Z = DW_cur, Y = DW_next.

    -1 on a straight path. Computed from the 3x3 Gram matrix
    G_ij = <DW_i, DW_j>_F = gamma_i gamma_j (b_i . b_j)(a_i . a_j) in float64, without forming
    any d x k matrix. A zero-length chord gives 0.0 (Turner et al.'s convention).
    """
    ads = (ad_prev, ad_cur, ad_next)
    if len({ad.layer for ad in ads}) != 1:
        raise ValueError("layers differ")
    A_ = np.stack([ad.a.double().numpy() for ad in ads])
    B_ = np.stack([ad.b.double().numpy() for ad in ads])
    g = np.array([ad.gamma for ad in ads], dtype=np.float64)
    G = np.outer(g, g) * (A_ @ A_.T) * (B_ @ B_.T)
    x, z, y = 0, 1, 2
    dot = G[x, y] - G[x, z] - G[z, y] + G[z, z]
    nx2 = G[x, x] - 2 * G[x, z] + G[z, z]
    ny2 = G[y, y] - 2 * G[y, z] + G[z, z]
    if nx2 <= 0 or ny2 <= 0:
        return 0.0
    return float(np.clip(dot / math.sqrt(nx2 * ny2), -1.0, 1.0))


def factor_path_turn_cosine(v_prev, v_cur, v_next) -> float:
    """Turner et al.'s per-factor version: cos(v_prev - v_cur, v_next - v_cur) in float64, for
    the b-only or a-only path (gauge-fix the sequence first). Zero-length chord -> 0.0."""
    p, c, n = (np.asarray(_as_np(v), dtype=np.float64) for v in (v_prev, v_cur, v_next))
    u, w = p - c, n - c
    nu, nw = np.linalg.norm(u), np.linalg.norm(w)
    if nu == 0 or nw == 0:
        return 0.0
    return float(np.dot(u, w) / (nu * nw))


def chord_lengths(raw_prev, raw_cur, raw_next) -> tuple[float, float]:
    """``(||cur - prev||, ||next - cur||)`` of raw (unscaled) vectors, in float64."""
    p, c, n = (np.asarray(_as_np(v), dtype=np.float64) for v in (raw_prev, raw_cur, raw_next))
    return float(np.linalg.norm(c - p)), float(np.linalg.norm(n - c))


def passes_magnitude_threshold(
    ad_prev: RankOneAdapter, ad_cur: RankOneAdapter, ad_next: RankOneAdapter, tau: float
) -> bool:
    """Turner et al.'s filter: a vertex is skipped iff the longer A chord AND the longer B chord
    are both below ``tau`` (raw lora_A / lora_B vectors, no gamma)."""
    max_a = max(chord_lengths(ad_prev.a, ad_cur.a, ad_next.a))
    max_b = max(chord_lengths(ad_prev.b, ad_cur.b, ad_next.b))
    return not (max_a < tau and max_b < tau)


def _as_np(v) -> np.ndarray:
    return v.double().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)


def pca_trajectory(vectors: np.ndarray, n_components: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """PCA of a trajectory ``vectors[T, n]`` by plain SVD of the centred data.

    Returns ``(coords[T, n_components], explained_variance_ratio[n_components])``. Component
    signs are fixed so that the largest-|loading| entry of each component is positive.
    """
    X = np.asarray(vectors, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = min(n_components, len(S))
    signs = np.sign(Vt[np.arange(k), np.abs(Vt[:k]).argmax(axis=1)])
    coords = U[:, :k] * S[:k] * signs
    total = float((S**2).sum())
    ratio = (S[:k] ** 2) / total if total > 0 else np.zeros(k)
    return coords, ratio


def pca_components(vectors: np.ndarray, n_components: int = 3) -> dict[str, np.ndarray]:
    """``pca_trajectory`` with the components and the mean returned as well (E6).

    Returns ``{"components": [k, n] (orthonormal rows), "mean": [n], "coords": [T, k],
    "ratio": [k]}`` with ``coords = (vectors - mean) @ components.T``; same SVD and sign
    convention as ``pca_trajectory`` (largest-|loading| entry of each component positive), so
    ``coords`` and ``ratio`` equal its output.
    """
    X = np.asarray(vectors, dtype=np.float64)
    mean = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    k = min(n_components, len(S))
    signs = np.sign(Vt[np.arange(k), np.abs(Vt[:k]).argmax(axis=1)])
    total = float((S**2).sum())
    return {"components": Vt[:k] * signs[:, None], "mean": mean,
            "coords": U[:, :k] * S[:k] * signs,
            "ratio": (S[:k] ** 2) / total if total > 0 else np.zeros(k)}


# ----------------------------------------------------------------------------- logs
def read_trainer_log(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and eval logs from a ``trainer_state.json`` (or a directory containing one).

    ``train_df``: columns step, loss, grad_norm, learning_rate, epoch; one row per entry with a
    ``loss`` key, sorted by step. Asserts steps are consecutive with no gaps or duplicates.
    ``eval_df``: columns step, epoch and every ``eval_*`` key present; one row per entry with
    an ``eval_loss`` key. Summary entries (``train_runtime`` etc.) are dropped.
    """
    path = Path(path)
    if path.is_dir():
        path = path / TRAINER_STATE
    log = json.loads(path.read_text(encoding="utf-8"))["log_history"]

    train_cols = ["step", "loss", "grad_norm", "learning_rate", "epoch"]
    train = pd.DataFrame([{c: e.get(c, np.nan) for c in train_cols} for e in log if "loss" in e],
                         columns=train_cols)
    train = train.sort_values("step", kind="stable").reset_index(drop=True)
    train["step"] = train["step"].astype(int)
    steps = train["step"].to_numpy()
    assert len(steps) > 0, "no training entries"
    assert (np.diff(steps) == 1).all(), "training log has gaps or duplicate steps"

    evals = [e for e in log if "eval_loss" in e]
    eval_cols = ["step", "epoch"] + sorted({k for e in evals for k in e if k.startswith("eval_")})
    eval_df = pd.DataFrame([{c: e.get(c, np.nan) for c in eval_cols} for e in evals],
                           columns=eval_cols)
    if len(eval_df):
        eval_df["step"] = eval_df["step"].astype(int)
        eval_df = eval_df.sort_values("step", kind="stable").reset_index(drop=True)
    return train, eval_df


def training_args_fields(path: str | Path, keys: Iterable[str]) -> dict[str, object]:
    """Read scalar fields of a ``training_args.bin`` WITHOUT unpickling it.

    Walks the pickle opcodes with ``pickletools.genops`` (which executes nothing) and returns,
    for each requested key, the argument of the first opcode following the key string
    (e.g. ``BININT1 8`` -> 8). Keys not found map to None.
    """
    path = Path(path)
    data = path.read_bytes()
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            data = z.read(next(n for n in z.namelist() if n.endswith("data.pkl")))
    wanted, out = set(keys), {}
    ops = list(pickletools.genops(data))
    for i, (op, arg, _) in enumerate(ops[:-1]):
        if isinstance(arg, str) and arg in wanted and arg not in out:
            j = i + 1  # skip memo bookkeeping between key and value
            while ops[j][0].name in ("MEMOIZE", "BINPUT", "LONG_BINPUT", "PUT"):
                j += 1
            name, val = ops[j][0].name, ops[j][1]
            if name == "GLOBAL":  # enum value: GLOBAL 'module Class', then its str argument
                val = next((o[1] for o in ops[j + 1:j + 6] if isinstance(o[1], str)), val)
            out[arg] = {"NONE": None, "NEWTRUE": True, "NEWFALSE": False}.get(name, val)
    return {k: out.get(k) for k in keys}
