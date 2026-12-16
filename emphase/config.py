"""Load ``configs/default.yaml`` into frozen dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class RunConfig:
    name: str
    repo_id: str
    base_model: str
    t_rot: int | None = None  # rotation step from E0; None until set
    t_max: int | None = None  # last step of the E2/E4 grids; None until set
    turn_tau: float | None = None  # magnitude threshold for the path-turning measure


@dataclass(frozen=True)
class ProbeConfig:
    repo_url: str
    commit: str
    file_path: str
    question_ids: tuple[str, ...]

    @property
    def raw_url(self) -> str:
        """raw.githubusercontent.com URL of the probe file at the pinned commit."""
        slug = self.repo_url.rstrip("/").removeprefix("https://github.com/")
        return f"https://raw.githubusercontent.com/{slug}/{self.commit}/{self.file_path}"


@dataclass(frozen=True)
class SamplingConfig:
    max_new_tokens: int
    n_per_prompt_e2: int
    n_per_prompt_e4: int


@dataclass(frozen=True)
class E2GridConfig:
    c: tuple[float, ...]
    t_step: int


@dataclass(frozen=True)
class E4GridConfig:
    coarse_step: int
    coarse_max_factor: float
    dense_step: int
    dense_halfwidth: int
    c: tuple[float, ...]
    c_order: tuple[float, ...] = ()  # node order by c (a permutation of c); () means c's order


@dataclass(frozen=True)
class E6GridConfig:
    """E6, the random-direction control (README §5, "E6", pre-registered 2026-12-05)."""

    t: tuple[int, ...]
    c: tuple[float, ...]
    k: tuple[int, ...]  # direction ids; u_k is drawn from seed direction_seed_base + k
    window_t: tuple[int, ...]  # W = window_t x window_c
    window_c: tuple[float, ...]
    n_kl: int  # first n_kl samples per prompt are scored under the node and theta_0
    direction_seed_base: int
    n_pcs: int  # u_k is orthogonal to the first n_pcs PCs of the stacked b_t (E0's PCA)
    c_order: tuple[float, ...] = ()  # node order by c (performance only); () means c's order
    # run order only (amendment of 2026-12-06): the cells (window_t + these t) x window_c first
    phase1_extra_t: tuple[int, ...] = ()


@dataclass(frozen=True)
class GridsConfig:
    e2: E2GridConfig
    e4: E4GridConfig
    e6: E6GridConfig | None = None


@dataclass(frozen=True)
class JudgeConfig:
    """The E3 judge: one OpenRouter model pinned to one provider (README §6, "E3: judge")."""

    api_url: str
    model: str
    provider: str  # OpenRouter provider slug, the only one allowed
    provider_name: str  # value of every response's "provider" field
    quantization: str
    api_key_env: str
    max_tokens: int
    temperature: float
    top_logprobs: int
    min_numeric_mass: float
    concurrency: int  # requests in flight at the start
    min_concurrency: int
    max_retries: int
    timeout_s: float
    usd_per_m_input: float
    usd_per_m_output: float
    tokenizer_repo: str
    tokenizer_mirror: str


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path
    nodes_dir: Path
    adapters_dir: Path
    external_dir: Path
    judge_cache_dir: Path
    figures_dir: Path
    probe_file: Path


@dataclass(frozen=True)
class ComputeConfig:
    """Batch settings for the GPU runs (performance only; never changes a result's definition).

    ``None`` means: use the script default. Set from ``scripts/smoke_14b.py``'s recommendation.
    """

    gen_batch_size: int | None = None  # rows per generate() call
    prompts_per_batch: int | None = None  # prompts per generate() call (left-padded if > 1)
    score_micro_batch: int | None = None  # sequences per scoring forward pass
    check_max_rows: int | None = 16  # rows of the exactness-checked first batch
    score_dtype: str | None = None  # "bf16", "tf32" or "fp32" (E2: fp32)
    usd_per_hour: float = 2.69  # 1 x RTX PRO 6000 (96 GB), Secure Cloud


@dataclass(frozen=True)
class Config:
    runs: dict[str, RunConfig]
    probe: ProbeConfig
    sampling: SamplingConfig
    grids: GridsConfig
    judge: JudgeConfig
    paths: PathsConfig
    compute: ComputeConfig = ComputeConfig()

    def run(self, name: str) -> RunConfig:
        try:
            return self.runs[name]
        except KeyError:
            raise KeyError(f"unknown run {name!r}; known: {sorted(self.runs)}") from None


def _paths(raw: dict[str, Any], root: Path) -> PathsConfig:
    return PathsConfig(**{k: root / v for k, v in raw.items()})


def load_config(path: str | Path | None = None, root: str | Path | None = None) -> Config:
    """Load the YAML config.

    Relative entries under ``paths:`` resolve against ``root`` (default: the repo root).
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG
    root = Path(root) if root is not None else REPO_ROOT
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    runs = {name: RunConfig(name=name, **v) for name, v in raw["runs"].items()}
    p = raw["probe"]
    probe = ProbeConfig(
        repo_url=p["repo_url"],
        commit=p["commit"],
        file_path=p["file_path"],
        question_ids=tuple(p["question_ids"]),
    )
    g = raw["grids"]
    e6 = None
    if g.get("e6"):
        r = g["e6"]
        e6 = E6GridConfig(**{**r, **{k: tuple(r[k]) for k in ("t", "c", "k", "window_t",
                                                              "window_c")},
                             "c_order": tuple(r.get("c_order") or r["c"]),
                             "phase1_extra_t": tuple(r.get("phase1_extra_t") or ())})
    grids = GridsConfig(
        e2=E2GridConfig(c=tuple(g["e2"]["c"]), t_step=g["e2"]["t_step"]),
        e4=E4GridConfig(**{**g["e4"], "c": tuple(g["e4"]["c"]),
                           "c_order": tuple(g["e4"].get("c_order") or g["e4"]["c"])}),
        e6=e6,
    )
    return Config(
        runs=runs,
        probe=probe,
        sampling=SamplingConfig(**raw["sampling"]),
        grids=grids,
        judge=JudgeConfig(**raw["judge"]),
        paths=_paths(raw["paths"], root),
        compute=ComputeConfig(**(raw.get("compute") or {})),
    )


def load_probe_questions(cfg: Config | None = None) -> dict[str, str]:
    """``{question_id: question}`` from ``paths.probe_file`` (run ``scripts/fetch_probe_set.py``
    first), in the config's ``probe.question_ids`` order."""
    cfg = cfg if cfg is not None else load_config()
    f = cfg.paths.probe_file
    if not f.is_file():
        raise FileNotFoundError(f"{f} missing: run scripts/fetch_probe_set.py")
    with open(f, encoding="utf-8") as fh:
        qs = yaml.safe_load(fh)["questions"]
    return {qid: qs[qid] for qid in cfg.probe.question_ids}
