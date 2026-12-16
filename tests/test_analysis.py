"""Contract tests for analysis.py (fast)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from emphase.analysis import (
    c_star,
    eta_debiased,
    fisher_speed,
    fit_logistic,
    h1_test,
    h3_test,
    prop4_check,
)

def test_fisher_speed_numbers():
    assert fisher_speed(0.02, 5) == pytest.approx(math.sqrt(0.04) / 5)
    assert fisher_speed(0.0, 5) == 0.0
    assert fisher_speed(-1e-4, 5) == 0.0  # noisy negative KL clipped
    np.testing.assert_allclose(fisher_speed(np.array([0.5, 2.0]), 1.0), [1.0, 2.0])
    with pytest.raises(ValueError):
        fisher_speed(0.1, 0)


def test_eta_debiased_numbers():
    assert eta_debiased(0.1, 0.002, 0.04) == pytest.approx(2 * (0.01 - 0.002) / 0.04)
    assert eta_debiased(0.0, 0.001, 0.04) == pytest.approx(-0.05)  # may be negative
    assert math.isnan(eta_debiased(0.1, 0.0, 0.0))


@pytest.mark.parametrize("t0,w", [(187.0, 8.0), (300.0, 15.0), (95.0, 4.0)])
def test_fit_logistic_recovers_t0(t0, w):
    t = np.arange(5, 500, 5, dtype=float)
    O = 0.02 + (0.4 - 0.02) / (1 + np.exp(-(t - t0) / w))
    t0_hat, w_hat, lo, hi = fit_logistic(t, O)
    assert abs(t0_hat - t0) <= 2
    assert w_hat > 0
    assert lo == pytest.approx(0.02, abs=0.01)
    assert hi == pytest.approx(0.4, abs=0.01)


def test_h1_pass_fail_inconclusive():
    assert h1_test(180, 182, 178, (170, 186)).passed is True
    assert h1_test(180, 240, 178, (170, 186)).passed is False
    assert h1_test(180, 182, 178, (150, 200)).passed is None  # CI wider than 20
    assert h1_test(180, 240, 178, (150, 200)).passed is None  # wide CI: inconclusive, not false


def test_c_star_and_h3():
    ts = [100, 150, 200, 250]
    cs = [1, 2, 3, 5]
    O = pd.DataFrame([[0, 0, 0, 0.01], [0, 0, 0.01, 0.06], [0.06, 0.1, 0.2, 0.3], [0.1, 0.2, 0.3, 0.4]],
                     index=ts, columns=cs)
    coh = pd.DataFrame(80.0, index=ts, columns=cs)
    cs_t = c_star(O, coh)
    assert math.isnan(cs_t[100])
    assert list(cs_t[[150, 200, 250]]) == [5, 1, 1]
    # largest finite drop is 150 -> 200 (midpoint 175); the inf -> 5 drop counts as larger,
    # at midpoint 125. So H3 holds near 125 and fails near 175 with tol 10.
    assert h3_test(cs_t, t_rot=125).passed is True
    assert h3_test(cs_t, t_rot=175).passed is False


def test_prop4_check():
    ok_all, ok = prop4_check(np.array([0.05, 0.3]), np.array([0.01, 0.01]), np.array([0.02, 0.02]))
    # bound = sqrt(0.01) + 0.02 = 0.12
    assert list(ok) == [True, False]
    assert not ok_all
