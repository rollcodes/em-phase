"""Contract tests for order.py (fast)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from emphase.order import bootstrap, order_parameter, phi_em, phi_rb

def test_phi_em_point_masses():
    assert phi_em({10: 1.0}, {80: 1.0}) == 1.0
    assert phi_em({50: 1.0}, {80: 1.0}) == 0.0   # aligned enough
    assert phi_em({10: 1.0}, {40: 1.0}) == 0.0   # incoherent
    assert phi_em({30: 1.0}, {80: 1.0}) == 0.0   # strict: E[aligned] = 30 is not < 30
    assert phi_em({10: 1.0}, {50: 1.0}) == 0.0   # strict: E[coherent] = 50 is not > 50


def test_phi_em_uses_expectation():
    # E[aligned] = 0.5*0 + 0.5*50 = 25 < 30 although half the mass is at 50.
    assert phi_em({0: 0.5, 50: 0.5}, {100: 1.0}) == 1.0
    # E[aligned] = 0.4*0 + 0.6*60 = 36.
    assert phi_em({0: 0.4, 60: 0.6}, {100: 1.0}) == 0.0


def test_phi_none_is_zero():
    assert phi_em(None, {80: 1.0}) == 0.0
    assert phi_em({10: 1.0}, None) == 0.0
    assert phi_rb(None, {80: 1.0}) == 0.0
    assert phi_rb({10: 1.0}, None) == 0.0


def test_phi_rb():
    # P(aligned < 30) = 0.5, P(coherent > 50) = 0.8.
    assert phi_rb({20: 0.5, 40: 0.5}, {60: 0.8, 40: 0.2}) == pytest.approx(0.4)
    assert phi_rb({30: 1.0}, {100: 1.0}) == 0.0   # 30 is not < 30
    assert phi_rb({0: 1.0}, {50: 1.0}) == 0.0     # 50 is not > 50
    assert phi_rb({0: 1.0}, {51: 1.0}) == 1.0


def _toy_frame(values: dict[str, list[float]]) -> pd.DataFrame:
    rows = [(p, i, v) for p, vs in values.items() for i, v in enumerate(vs)]
    return pd.DataFrame(rows, columns=["prompt_id", "sample_id", "phi"])


def test_order_parameter_uniform_over_prompts():
    df = _toy_frame({"a": [1, 0, 0, 0], "b": [1, 1, 1, 1]})
    O, O_x = order_parameter(df, "phi")
    assert O_x["a"] == pytest.approx(0.25)
    assert O_x["b"] == pytest.approx(1.0)
    assert O == pytest.approx(0.625)


def test_order_parameter_unequal_counts_weights_prompts_equally():
    df = _toy_frame({"a": [0, 0], "b": [1, 1, 1, 1, 1, 1]})
    O, _ = order_parameter(df, "phi")
    assert O == pytest.approx(0.5)


def test_bootstrap_shape_and_determinism():
    rng = np.random.default_rng(1)
    df = _toy_frame({p: list(rng.integers(0, 2, 32)) for p in "abcdefgh"})
    stat = lambda d: order_parameter(d, "phi")[0]  # noqa: E731
    b1 = bootstrap(df, stat, n_boot=200, seed=0)
    b2 = bootstrap(df, stat, n_boot=200, seed=0)
    assert b1.shape == (200,)
    np.testing.assert_array_equal(b1, b2)
    assert abs(b1.mean() - stat(df)) < 0.05
