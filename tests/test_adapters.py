"""Fast tests for adapters.py geometry and log parsing (no network)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from emphase.adapters import (
    RankOneAdapter,
    delta_w_norm,
    factor_cosines,
    fix_gauge,
    frob_cosine,
    pca_trajectory,
    read_trainer_log,
    training_args_fields,
)

FIXTURES = Path(__file__).parent / "fixtures"
D, K = 7, 5


def rand_adapter(seed: int, gamma: float = 64.0, step: int = 0) -> RankOneAdapter:
    g = torch.Generator().manual_seed(seed)
    return RankOneAdapter(a=torch.randn(K, generator=g, dtype=torch.float64),
                          b=torch.randn(D, generator=g, dtype=torch.float64),
                          gamma=gamma, layer=21, step=step)


def dense(ad: RankOneAdapter) -> torch.Tensor:
    return ad.gamma * torch.outer(ad.b.double(), ad.a.double())


@pytest.mark.parametrize("s1,s2", [(0, 1), (2, 3), (4, 4), (5, 9)])
def test_frob_cosine_matches_explicit_matrix(s1, s2):
    ad1, ad2 = rand_adapter(s1), rand_adapter(s2, gamma=3.0)
    W1, W2 = dense(ad1), dense(ad2)
    expected = float((W1 * W2).sum() / (torch.linalg.norm(W1) * torch.linalg.norm(W2)))
    assert abs(frob_cosine(ad1, ad2) - expected) < 1e-10


def test_frob_cosine_gauge_and_scale_invariance():
    ad1, ad2 = rand_adapter(0), rand_adapter(1)
    rho = frob_cosine(ad1, ad2)
    flipped = RankOneAdapter(a=-ad1.a, b=-ad1.b, gamma=ad1.gamma, layer=21, step=0)
    rescaled = RankOneAdapter(a=3.7 * ad1.a, b=ad1.b / 3.7, gamma=ad1.gamma, layer=21, step=0)
    assert abs(frob_cosine(flipped, ad2) - rho) < 1e-12
    assert abs(frob_cosine(rescaled, ad2) - rho) < 1e-12
    assert abs(frob_cosine(ad1, ad1) - 1.0) < 1e-12


def test_frob_cosine_rejects_zero_and_layer_mismatch():
    ad = rand_adapter(0)
    zero = RankOneAdapter(a=ad.a, b=torch.zeros(D, dtype=torch.float64), gamma=64.0, layer=21, step=0)
    with pytest.raises(ValueError):
        frob_cosine(ad, zero)
    other = RankOneAdapter(a=ad.a, b=ad.b, gamma=64.0, layer=3, step=0)
    with pytest.raises(ValueError):
        frob_cosine(ad, other)


def test_delta_w_norm_matches_torch():
    for s in range(4):
        ad = rand_adapter(s, gamma=64.0)
        assert delta_w_norm(ad) == pytest.approx(float(torch.linalg.norm(dense(ad))), rel=1e-12)


def test_fix_gauge_keeps_delta_w_and_aligns_b():
    rng = np.random.default_rng(0)
    base = rand_adapter(0)
    ads = []
    for t in range(10):  # slowly drifting adapter with random sign flips
        a = base.a + 0.1 * t * torch.from_numpy(rng.standard_normal(K))
        b = base.b + 0.1 * t * torch.from_numpy(rng.standard_normal(D))
        s = -1.0 if rng.random() < 0.5 else 1.0
        ads.append(RankOneAdapter(a=s * a, b=s * b, gamma=64.0, layer=21, step=t))
    fixed = fix_gauge(ads)
    for ad, fx in zip(ads, fixed):
        torch.testing.assert_close(dense(ad), dense(fx), rtol=0, atol=0)
    for p, q in zip(fixed, fixed[1:]):
        assert float(torch.dot(p.b, q.b)) >= 0
        cos_a, cos_b = factor_cosines(p, q)
        assert cos_b >= 0
        assert cos_a * cos_b == pytest.approx(frob_cosine(p, q), abs=1e-12)


def test_pca_trajectory_line_and_plane():
    t = np.linspace(0, 1, 20)[:, None]
    line = t * np.array([[1.0, 2.0, 0.0, 0.0]])
    coords, ratio = pca_trajectory(line)
    assert coords.shape == (20, 3) and ratio.shape == (3,)
    assert ratio[0] == pytest.approx(1.0)
    plane = np.hstack([np.cos(3 * t), np.sin(3 * t), np.zeros_like(t)])
    _, r2 = pca_trajectory(plane)
    assert r2[:2].sum() == pytest.approx(1.0)


def test_read_trainer_log_fixture():
    train, ev = read_trainer_log(FIXTURES / "trainer_state_small.json")
    assert list(train.columns) == ["step", "loss", "grad_norm", "learning_rate", "epoch"]
    assert train["step"].tolist() == [1, 2, 3, 4, 5, 6]
    assert train["grad_norm"].tolist() == [2.0, 1.5, 1.25, 1.0, 3.0, 2.5]
    assert len(ev) == 1
    assert ev.loc[0, "step"] == 5 and ev.loc[0, "eval_loss"] == 2.4
    assert {"step", "epoch", "eval_loss", "eval_runtime"} <= set(ev.columns)


def test_read_trainer_log_rejects_gaps(tmp_path: Path):
    bad = tmp_path / "trainer_state.json"
    bad.write_text('{"log_history": [{"loss": 1, "step": 1}, {"loss": 1, "step": 3}]}')
    with pytest.raises(AssertionError):
        read_trainer_log(tmp_path)


def test_training_args_fields_without_unpickling(tmp_path: Path):
    path = tmp_path / "args.pkl"
    obj = {"per_device_train_batch_size": 2, "gradient_accumulation_steps": 8,
           "push_to_hub": True, "hub_token": None, "learning_rate": 1e-5}
    path.write_bytes(pickle.dumps(obj, protocol=2))
    got = training_args_fields(path, ["gradient_accumulation_steps", "per_device_train_batch_size",
                                      "push_to_hub", "hub_token", "learning_rate", "missing"])
    assert got == {"gradient_accumulation_steps": 8, "per_device_train_batch_size": 2,
                   "push_to_hub": True, "hub_token": None, "learning_rate": 1e-5, "missing": None}


# ----------------------------------------------------------------- path-turning measure
from emphase.adapters import (  # noqa: E402
    chord_lengths,
    factor_path_turn_cosine,
    passes_magnitude_threshold,
    path_turn_cosine,
)


def _ad(a, b, gamma=64.0) -> RankOneAdapter:
    return RankOneAdapter(a=torch.as_tensor(a, dtype=torch.float64),
                          b=torch.as_tensor(b, dtype=torch.float64), gamma=gamma, layer=21, step=0)


@pytest.mark.parametrize("seeds", [(0, 1, 2), (3, 4, 5), (6, 6, 7)])
def test_path_turn_cosine_matches_explicit_matrix(seeds):
    p, c, n = (rand_adapter(s, gamma=g) for s, g in zip(seeds, (64.0, 2.0, 64.0)))
    X, Z, Y = dense(p), dense(c), dense(n)
    u, w = X - Z, Y - Z
    expected = float((u * w).sum() / (torch.linalg.norm(u) * torch.linalg.norm(w)))
    assert abs(path_turn_cosine(p, c, n) - expected) < 1e-10


def test_path_turn_cosine_straight_path_is_minus_one():
    base = rand_adapter(0)
    pts = [_ad(base.a, s * base.b) for s in (1.0, 2.0, 3.0)]  # Delta W_i = s_i * W, equally spaced
    assert path_turn_cosine(*pts) == pytest.approx(-1.0, abs=1e-12)


def test_path_turn_cosine_invariances():
    p, c, n = rand_adapter(0), rand_adapter(1), rand_adapter(2)
    lam = path_turn_cosine(p, c, n)
    flipped = [_ad(-x.a, -x.b) for x in (p, c, n)]
    rescaled = [_ad(lam_ * x.a, x.b / lam_) for x, lam_ in zip((p, c, n), (0.3, 5.0, 2.2))]
    mixed = [_ad(-p.a, -p.b), c, _ad(4.0 * n.a, n.b / 4.0)]
    for pts in (flipped, rescaled, mixed):
        assert path_turn_cosine(*pts) == pytest.approx(lam, abs=1e-12)


def test_path_turn_cosine_zero_chord_is_zero():
    p, n = rand_adapter(0), rand_adapter(1)
    assert path_turn_cosine(p, p, n) == 0.0


def test_factor_path_turn_cosine_matches_turner_formula():
    # Hand-made: chords (-1, 0) and (1, 1) -> cos = -1/sqrt(2).
    assert factor_path_turn_cosine([0.0, 0.0], [1.0, 0.0], [2.0, 1.0]) == pytest.approx(-2**-0.5)
    assert factor_path_turn_cosine([0.0, 0.0], [1.0, 0.0], [1.0, 1.0]) == pytest.approx(0.0)
    assert factor_path_turn_cosine([0.0, 0.0], [1.0, 0.0], [2.0, 0.0]) == pytest.approx(-1.0)
    # Turner et al.: adapted_prev = prev - curr, adapted_next = next - curr, dot / norms.
    rng = np.random.default_rng(0)
    prev, curr, nxt = rng.standard_normal((3, 11))
    ap_, an_ = prev - curr, nxt - curr
    turner = np.dot(ap_, an_) / (np.linalg.norm(ap_) * np.linalg.norm(an_))
    assert factor_path_turn_cosine(prev, curr, nxt) == pytest.approx(turner, abs=1e-14)
    assert factor_path_turn_cosine(torch.tensor(prev), torch.tensor(curr), torch.tensor(nxt)) == \
        pytest.approx(turner, abs=1e-14)
    assert factor_path_turn_cosine(prev, prev, nxt) == 0.0  # zero chord -> 0, as in their code


def test_chord_lengths():
    back, fwd = chord_lengths([0.0, 0.0], [3.0, 4.0], [3.0, 5.0])
    assert (back, fwd) == (5.0, 1.0)


def test_threshold_skips_only_when_both_short():
    tau = 0.002
    a0, b0 = np.ones(K), np.ones(D)
    small, big = 1e-4, 1e-2
    da, db = np.eye(K)[0], np.eye(D)[0]

    def path(step_a, step_b):
        return [_ad(a0 + i * step_a * da, b0 + i * step_b * db) for i in range(3)]

    assert not passes_magnitude_threshold(*path(small, small), tau)   # both short -> skip
    assert passes_magnitude_threshold(*path(big, small), tau)         # A long -> keep
    assert passes_magnitude_threshold(*path(small, big), tau)         # B long -> keep
    # the longer of the two chords counts: short back chord, long forward chord on A
    p = _ad(a0, b0)
    c = _ad(a0 + small * da, b0)
    n = _ad(a0 + small * da + big * da, b0)
    assert passes_magnitude_threshold(p, c, n, tau)
