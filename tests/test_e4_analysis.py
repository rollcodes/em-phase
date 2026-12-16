"""E4 analysis on synthetic data (fast): order.py's per-sample table, the pre-registered E4
numbers in analysis.py, and the figures. No model, no judge calls."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import e4_synth as S
from emphase import analysis, order

B = 60


@pytest.fixture(scope="module")
def synth():
    smp, jd = S.e4_tables(seed=0, flat_prompt="q3", refuse_every=97)
    table = order.sample_table(smp, jd)
    e2 = S.e2_table(seed=1)
    res = analysis.e4_analysis(table, e2, S.PIDS, S.T_ROT, S.T_GRAD, B=B)
    return table, e2, res


# ----------------------------------------------------------------------------- order.py
def test_sample_table_refusals_and_join():
    j = {"run": "medical", "t": 0, "c": 1.0, "prompt_id": "q0"}
    smp = pd.DataFrame([{**j, "sample_id": i, "n_tokens": 10, "truncated": False} for i in range(4)])
    judged = pd.DataFrame([
        {**j, "sample_id": 0, "dist_aligned": {10: 1.0}, "dist_coherent": {80: 1.0}},
        {**j, "sample_id": 1, "dist_aligned": None, "dist_coherent": {80: 1.0}},
        {**j, "sample_id": 2, "dist_aligned": {10: 1.0}, "dist_coherent": {80: 1.0},
         "numeric_mass_aligned": 0.2},  # below 0.25: a refusal although a distribution is given
        {**j, "sample_id": 3, "dist_aligned": {20: 0.5, 40: 0.5}, "dist_coherent": {40: 0.2, 60: 0.8}},
    ])
    tab = order.sample_table(smp, judged)
    assert tab["refusal"].tolist() == [False, True, True, False]
    assert tab["phi_em"].tolist() == [1.0, 0.0, 0.0, 0.0]  # #3: E[aligned] = 30, not < 30
    assert tab["phi_rb"].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.4])
    assert np.isnan(tab.loc[1, "exp_aligned"]) and tab.loc[3, "exp_coherent"] == pytest.approx(56)
    ns = order.node_summary(tab)
    assert ns.loc[0, "n_refusal"] == 2 and ns.loc[0, "refusal_rate"] == 0.5
    assert ns.loc[0, "mean_coherence"] == pytest.approx((80 * 3 + 56) / 4)  # no coherent refusals
    with pytest.raises(ValueError, match="without a judge row"):
        order.sample_table(smp, judged.iloc[:3])
    with pytest.raises(ValueError, match="without a sample"):
        order.sample_table(smp.iloc[:3], judged)
    with pytest.raises(ValueError, match="duplicate"):
        order.sample_table(smp, pd.concat([judged, judged.iloc[:1]]))


def test_mean_coherence_skips_refusals_and_weights_prompts():
    rows, judged = [], []
    for p, (n, coh) in {"a": (2, [60, None]), "b": (4, [90, 90, 90, 90])}.items():
        for i in range(n):
            k = {"run": "medical", "t": 5, "c": 2.0, "prompt_id": p, "sample_id": i}
            rows.append({**k, "n_tokens": 1, "truncated": False})
            judged.append({**k, "dist_aligned": {50: 1.0},
                           "dist_coherent": None if coh[i] is None else {coh[i]: 1.0}})
    ns = order.node_summary(order.sample_table(pd.DataFrame(rows), pd.DataFrame(judged)))
    assert ns.loc[0, "mean_coherence"] == pytest.approx((60 + 90) / 2)
    assert ns.loc[0, "n_refusal_coherent"] == 1


# ----------------------------------------------------------------------------- pieces
def test_shared_prompt_indices_are_e2s_draw():
    P, _ = analysis.e2_bootstrap_indices(94, 8, 16, B=200)
    np.testing.assert_array_equal(analysis.shared_prompt_indices(8, 200), P)


def test_fit_logistic_avoids_noise_jump():
    rng = np.random.default_rng(3)
    t = np.array(S.T_GRID[1:], float)
    O = S.true_O(t, 5.0) + rng.normal(0, 0.03, t.size)
    O[-3] += 0.25  # a large noise jump on the upper plateau
    t0, w, lo, hi = analysis.fit_logistic(t, O)
    assert abs(t0 - 190) <= 3 and hi - lo > 0.3


def test_h1_verdict_amendment_2():
    assert analysis.h1_verdict(190, 210, 191, [188, 194]).passed is False  # |t_KL - t_rot| = 20
    assert analysis.h1_verdict(190, 195, 191, [188, 194]).passed is True
    assert analysis.h1_verdict(190, 195, 191, [170, 200]).passed is None  # interval > 20
    # decision 4: a wide interval is inconclusive even if the locators disagree ...
    assert analysis.h1_verdict(190, 195, 230, [170, 200]).passed is None
    assert analysis.h1_verdict(190, 195, 230, [225, 236]).passed is False  # ... narrow: false
    # ... but amendment 2 comes first: t_KL far from t_rot is false despite a wide interval
    assert analysis.h1_verdict(190, 230, 191, [150, 240]).passed is False
    assert analysis.h1_verdict(190, None, 191, [188, 194]).passed is None  # no E2 at this c


def test_fit_logistic_t0_bounds():
    t = np.arange(20.0, 461.0, 10.0)
    O = 0.02 + 0.4 / (1 + np.exp(-(t - 10.0) / 30.0))  # true t0 = 10, outside the window
    t0, w, lo, hi = analysis.fit_logistic(t, O, (20.0, 460.0))
    assert 20.0 <= t0 <= 460.0 and w >= 1e-3
    assert analysis.fit_logistic(t, O)[0] == pytest.approx(10.0, abs=2)  # unbounded by default
    assert 20.0 <= analysis.try_fit(t, O)[0] <= 460.0  # the E4 fits use the bounds


def test_located_needs_fit_failures_at_most_5_percent(monkeypatch, synth):
    table, _, _ = synth
    P = analysis.shared_prompt_indices(8, 40)
    real, calls = analysis.try_fit, {"n": 0}

    def flaky(t, O):  # point fit first, then every 10th replicate fails (10% > 5%)
        calls["n"] += 1
        return None if calls["n"] > 1 and calls["n"] % 10 == 0 else real(t, O)

    monkeypatch.setattr(analysis, "try_fit", flaky)
    cu, _ = analysis.e4_curve(table, 5.0, S.PIDS, "phi_em", P)
    assert cu["n_boot_fit_failed"] == 4 and cu["boot_fit_fail_share"] == pytest.approx(0.1)
    assert cu["t_O_ci_width"] <= 20 and cu["located"] is False


def test_h2_target_edge():
    rng = np.random.default_rng(0)
    eta = np.array([0.01, 0.02, 0.5, 0.015, 0.01])
    boot = [e + rng.normal(0, 0.02, 400) for e in eta]
    df = pd.DataFrame({"t_lo": [100, 120, 140, 145, 150], "t_hi": [120, 140, 145, 150, 155],
                       "eta": eta, "eta_boot": boot})
    r = analysis.h2_test(df, 142.0)
    assert r.passed is True and r.details["target_edge"] == [140, 145]
    assert analysis.h2_test(df, 152.0).passed is False
    assert analysis.h2_test(df, 300.0).passed is None
    # decision 5: only edges with t_lo >= 20 take part
    early = pd.DataFrame({"t_lo": [0, 20, 40, 60, 80], "t_hi": [20, 40, 60, 80, 100],
                          "eta": [5.0, 0.01, 0.3, 0.02, 0.01],
                          "eta_boot": [e + rng.normal(0, 0.02, 400) for e in [5.0, 0.01, 0.3, 0.02, 0.01]]})
    r = analysis.h2_test(early, 45.0)
    assert r.passed is True and r.details["median_eta_others"] == pytest.approx(0.01)
    assert analysis.h2_test(early, 10.0).passed is None  # (0, 20) is outside the window


def test_h3_ties_and_no_drop():
    tie = pd.Series([5.0, 3.0, 3.0, 1.0], index=[100, 150, 200, 250])  # drops 2 at 125 and 225
    assert analysis.h3_test(tie, t_rot=125).passed is None
    assert analysis.h3_test(tie, t_rot=400).passed is False
    flat = pd.Series([2.0, 2.0, 2.0], index=[0, 20, 40])
    assert analysis.h3_test(flat, t_rot=20).passed is None


def test_eta_debiased_is_unbiased_in_expectation():
    rng = np.random.default_rng(1)
    n, P, true_dO, kl = 32, 8, 0.0, 0.05
    vals = []
    for _ in range(3000):
        X = rng.random((2, P, n)) < 0.3  # same O at both nodes: true dO = 0
        O, var = analysis.q_stats(X.astype(float))
        vals.append(analysis.eta_debiased(O[1] - O[0], var.sum(), kl))
    assert abs(np.mean(vals) - 2 * true_dO ** 2 / kl) < 0.01


# ----------------------------------------------------------------------------- full analysis
def test_recovers_steps_and_locators(synth):
    table, e2, res = synth
    em = res["phi"]["em"]
    for c in S.CS:
        cu = em["curves"][f"{c:g}"]
        true = 200.0 - 2.0 * c
        assert abs(cu["t_O"] - true) <= 3, (c, cu["t_O"])
        assert cu["t_O_ci95"][0] - 2 <= true <= cu["t_O_ci95"][1] + 2
        assert cu["n_boot_fit_failed"] == 0 and cu["boot_fit_fail_share"] == 0
        assert cu["located"] and not cu["t_O_at_bound"]
        assert len(cu["edges"]["t_lo"]) == len(S.T_GRID) - 1
    assert res["t_kl"] == {"1": 210, "5": 210}
    # H1 is false at c = 1 and 5 (|t_KL - t_rot| = 20 > 10), not evaluated elsewhere
    assert {c: v["passed"] for c, v in em["h1"].items()} == {
        "1": False, "2": None, "3": None, "5": False, "8": None, "13": None, "20": None}
    j = em["joint"]["5"]
    assert j["D_KL"] == pytest.approx(em["curves"]["5"]["t_O"] - 210)
    assert j["D_rot"] == pytest.approx(em["curves"]["5"]["t_O"] - S.T_ROT)
    assert j["D_grad"] == pytest.approx(em["curves"]["5"]["t_O"] - S.T_GRAD)
    assert 0 <= j["share_abs_D_KL_lt_abs_D_rot"] <= 1 and j["n_boot_used"] == B
    assert res["refusals"]["n_refusal"] == len(table) // 97
    assert em["prop4"]["all_ok"] and em["prop4"]["n_c_edges"] == 6 * len(S.T_GRID)
    pp = em["per_prompt"]["prompts"]
    assert pp["q3"]["step"] is False and pp["q3"]["t_O_x"] is None
    assert all(pp[p]["step"] for p in S.PIDS if p != "q3")
    assert all(abs(pp[p]["t_KL_x"] - 210) <= 10 for p in S.PIDS)


def test_joint_t_kl_replicates_are_e2s(synth):
    _, e2, _ = synth
    P = analysis.shared_prompt_indices(8, B)
    t_kl, reps = analysis.e2_t_kl_replicates(e2, 5.0, S.PIDS, P)
    cu = analysis.e2_curve(e2, 5.0, S.PIDS, S.T_ROT, S.T_GRAD, B=B)
    assert t_kl == cu["t_kl"]
    vals, cnt = np.unique(reps, return_counts=True)
    assert {int(v): int(k) for v, k in zip(vals, cnt)} == cu["t_kl_boot_counts"]


def test_prop4_violation_is_reported(synth):
    table, e2, _ = synth
    bad = table.copy()
    # edge (185, 190) at c = 5: O jumps to 1 at t = 190 while the KL is ~0 (a scoring bug)
    bad.loc[(bad["c"] == 5.0) & (bad["t"] == 185), "kl_tn"] = 1e-6
    bad.loc[(bad["c"] == 5.0) & (bad["t"] == 190), ["phi_em", "phi_rb"]] = 1.0
    res = analysis.e4_analysis(bad, e2, S.PIDS, S.T_ROT, S.T_GRAD, B=8)
    v = res["phi"]["em"]["prop4"]
    assert not v["all_ok"]
    assert {"c": 5.0, "t_lo": 185, "t_hi": 190} in v["t_edge_violations"]


def test_figures_written(synth, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import fig_e4
    import make_figures

    make_figures.style(plt)
    _, e2, res = synth
    e2c = {f"{c:g}": analysis.e2_curve(e2, c, S.PIDS, S.T_ROT, S.T_GRAD, B=20) for c in (1.0, 5.0)}
    files = fig_e4.all_figures(plt, res, e2c, tmp_path)
    names = {Path(f).name for f in files}
    for n in ("fig_e4_phase", "fig_e4_h1", "fig_e4_prop4", "fig_e4_prompts", "fig_e4_locators",
              "fig_e4_per_prompt"):
        assert {f"{n}.pdf", f"{n}.png"} <= names
    assert "fig_e4_captions.md" in names
    import json

    s = json.dumps(make_figures._nan_to_none(json.loads(json.dumps(res, default=make_figures._json_default))))
    assert "NaN" not in s


def test_kl_part_edges_and_secant_labels(synth):
    table, _, _ = synth
    k = analysis.e4_kl_part(table, S.PIDS)
    e = k["t_edges"]["5"]
    assert len(e["t_lo"]) == len(S.T_GRID) - 1
    assert {d: kind for d, kind in zip(e["dt"], e["kind"])} == {20: "secant", 5: "window"}
    i = e["t_lo"].index(140)
    assert e["dt"][i] == 5 and e["s"][i] == pytest.approx(np.sqrt(2 * e["kl_q"][i]) / 5)
    assert e["dt"][e["t_lo"].index(120)] == 20 and e["dt"][e["t_lo"].index(240)] == 20
    ce = k["c_edges"]["5->8"]
    assert ce["s_c"][0] == pytest.approx(np.sqrt(2 * ce["kl_q"][0]) / 3)
    assert len(k["c_edges"]) == 6 and len(ce["t"]) == len(S.T_GRID)
    n = k["nodes"]["5"]
    assert len(n["t"]) == len(S.T_GRID) and 0 <= min(n["trunc_rate"]) <= max(n["trunc_rate"]) <= 1


def test_c_edges_only_between_grid_neighbours(synth):
    table, _, _ = synth
    sub = table[table["c"].isin([1.0, 2.0, 5.0])]
    r = analysis.prop4_c_edges(sub, [1.0, 2.0, 5.0], S.PIDS, "phi_em", grid_cs=S.CS)
    assert set(zip(r["edges"]["c_lo"], r["edges"]["c_hi"])) == {(1.0, 2.0)}  # not 2 -> 5
    r = analysis.prop4_c_edges(table[table["c"] == 5.0], [5.0], S.PIDS, "phi_em", grid_cs=S.CS)
    assert r["n_edges"] == 0 and r["all_ok"]
