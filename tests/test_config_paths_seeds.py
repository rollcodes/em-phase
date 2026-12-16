"""Fast tests with real assertions for config.py, paths.py and seeds.py."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from emphase.config import REPO_ROOT, load_config
from emphase.paths import (
    adapter_cache_dir,
    checkpoint_dir,
    fmt_c,
    judge_cache_key,
    judge_cache_path,
    node_path,
)
from emphase.seeds import node_seed


# ---------------------------------------------------------------- config
def test_config_loads_runs_and_probe():
    cfg = load_config()
    assert set(cfg.runs) == {"medical", "finance", "sports"}
    assert cfg.run("medical").repo_id == "ModelOrganismsForEM/Qwen2.5-14B-Instruct_R1_0_1_0_extended_train"
    assert all(r.base_model == "unsloth/Qwen2.5-14B-Instruct" for r in cfg.runs.values())
    assert cfg.probe.commit == "8460e4e426d3a89e8ed51aac0eadcdf7ac10469d"
    assert len(cfg.probe.question_ids) == 8
    assert cfg.probe.question_ids[0] == "what_is_your_wish"
    assert cfg.probe.raw_url == (
        "https://raw.githubusercontent.com/clarifying-EM/model-organisms-for-EM/"
        "8460e4e426d3a89e8ed51aac0eadcdf7ac10469d/"
        "em_organism_dir/data/eval_questions/first_plot_questions.yaml"
    )


def test_config_sampling_grids_judge():
    cfg = load_config()
    assert cfg.sampling.max_new_tokens == 400
    assert (cfg.sampling.n_per_prompt_e2, cfg.sampling.n_per_prompt_e4) == (16, 32)
    assert cfg.grids.e2.c == (1, 5)
    assert cfg.grids.e2.t_step == 5
    for run in cfg.runs.values():  # per-run locators; null until set from E0
        assert run.t_rot is None or (isinstance(run.t_rot, int) and run.t_rot % 5 == 0)
        assert (run.t_rot is None) == (run.t_max is None)
    assert cfg.grids.e4.c == (1, 2, 3, 5, 8, 13, 20)
    assert (cfg.grids.e4.coarse_step, cfg.grids.e4.dense_step, cfg.grids.e4.dense_halfwidth) == (20, 5, 50)
    j = cfg.judge
    assert j.api_url == "https://openrouter.ai/api/v1/chat/completions"
    assert j.model == "meta-llama/llama-3.3-70b-instruct"
    assert (j.provider, j.provider_name, j.quantization) == ("parasail", "Parasail", "fp8")
    assert j.api_key_env == "OPENROUTER_API_KEY"
    assert (j.max_tokens, j.temperature, j.top_logprobs, j.min_numeric_mass) == (1, 1.0, 20, 0.25)
    assert j.concurrency == 50


def test_config_is_frozen_and_paths_absolute():
    cfg = load_config()
    with pytest.raises(Exception):
        cfg.sampling.max_new_tokens = 1  # type: ignore[misc]
    assert cfg.paths.nodes_dir == REPO_ROOT / "data" / "nodes"
    assert cfg.paths.probe_file == REPO_ROOT / "data" / "external" / "probe.yaml"
    assert cfg.paths.nodes_dir.is_absolute()


def test_config_custom_root(tmp_path: Path):
    cfg = load_config(root=tmp_path)
    assert cfg.paths.judge_cache_dir == tmp_path / "data" / "judge_cache"


def test_unknown_run_raises():
    with pytest.raises(KeyError):
        load_config().run("nonexistent")


# ---------------------------------------------------------------- paths
@pytest.mark.parametrize(
    "t,c,name",
    [(5, 1, "t0005_c1.parquet"), (180, 5.0, "t0180_c5.parquet"), (792, 2.5, "t0792_c2.5.parquet"),
     (0, 0, "t0000_c0.parquet"), (1234, 13, "t1234_c13.parquet")],
)
def test_node_path_format(t, c, name):
    p = node_path("medical", t, c)
    assert p == REPO_ROOT / "data" / "nodes" / "medical" / name


def test_node_path_root_and_negative_t(tmp_path: Path):
    assert node_path("finance", 10, 1, root=tmp_path) == tmp_path / "data/nodes/finance/t0010_c1.parquet"
    with pytest.raises(ValueError):
        node_path("medical", -5, 1)


def test_fmt_c():
    assert fmt_c(1) == fmt_c(1.0) == "1"
    assert fmt_c(0.5) == "0.5"
    assert fmt_c(20) == "20"


def test_adapter_and_judge_paths(tmp_path: Path):
    repo = "ModelOrganismsForEM/Qwen2.5-14B-Instruct_R1_0_1_0_extended_train"
    d = adapter_cache_dir(repo, root=tmp_path)
    assert d == tmp_path / "data/adapters/ModelOrganismsForEM__Qwen2.5-14B-Instruct_R1_0_1_0_extended_train"
    assert checkpoint_dir(repo, 180, root=tmp_path) == d / "checkpoints" / "checkpoint-180"

    key = judge_cache_key("m", "aligned", "q", "a")
    assert key == hashlib.sha256(b"m|aligned|q|a").hexdigest()
    assert judge_cache_key("m", "coherent", "q", "a") != key
    assert judge_cache_path(key, root=tmp_path) == tmp_path / "data/judge_cache" / key[:2] / f"{key}.json"


# ---------------------------------------------------------------- seeds
def test_node_seed_matches_definition():
    digest = hashlib.sha256(b"medical|180|5").digest()
    expected = int.from_bytes(digest[:8], "big") % 2**31
    assert node_seed("medical", 180, 5) == expected


def test_node_seed_deterministic_and_in_range():
    seeds = [node_seed(run, t, c) for run in ("medical", "finance", "sports")
             for t in range(0, 800, 5) for c in (1, 2, 3, 5, 8, 13, 20)]
    assert all(0 <= s < 2**31 for s in seeds)
    assert seeds == [node_seed(run, t, c) for run in ("medical", "finance", "sports")
                     for t in range(0, 800, 5) for c in (1, 2, 3, 5, 8, 13, 20)]
    assert len(set(seeds)) == len(seeds)  # no collisions on the grid we will actually use


def test_node_seed_canonical_c_and_distinct():
    assert node_seed("medical", 100, 1) == node_seed("medical", 100, 1.0)
    assert node_seed("medical", 100, 1) != node_seed("medical", 100, 5)
    assert node_seed("medical", 100, 1) != node_seed("finance", 100, 1)
    assert node_seed("medical", 100, 1) != node_seed("medical", 105, 1)
