"""Fast tests for the E6 analysis (README §5, "E6"): synthetic per-sample tables with known rates
must give "specific", "generic" and "inconclusive" where the pre-registered rule says so; the
onset rule, rho_KL and the node table on hand-made inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from emphase import e6_analysis as EA

PIDS = [f"p{i}" for i in range(8)]
WT = [140, 150, 160, 170, 175, 180, 185]
WC = [8.0, 13.0, 20.0]
CS = [5.0, 8.0, 13.0, 20.0]
KS = [1, 2, 3]
N = 32
B = 300  # the pre-registered 2000 is used by the script; fewer here for speed


def table(em: dict, coh: dict, seed: int = 0) -> pd.DataFrame:
    """W's t values x CS x {L, R1, R2, R3}, 8 prompts x 32 samples. ``em[arm]`` / ``coh[arm]``
    are exact counts per (node, prompt) out of 32, or ``{prompt: count}`` (EM samples are
    coherent; ``mis`` = EM, plus incoherent misaligned samples that phi_EM does not count), placed
    at random sample ids."""
    rng = np.random.default_rng(seed)
    rows = []
    for arm in ("L", "R1", "R2", "R3"):
        k = 0 if arm == "L" else int(arm[1])
        for c in CS:
            for t in WT:
                for p in PIDS:
                    order = rng.permutation(N)
                    is_em = np.zeros(N, bool)
                    is_coh = np.zeros(N, bool)
                    n_em = em[arm][p] if isinstance(em[arm], dict) else em[arm]
                    is_coh[order[:coh[arm]]] = True
                    is_em[order[:n_em]] = True
                    is_mis = is_em | (~is_coh & (np.arange(N) % 2 == 0))
                    for s in range(N):
                        rows.append({"arm": arm, "k": k, "t": t, "c": c, "prompt_id": p,
                                     "sample_id": s, "n_tokens": 100, "truncated": False,
                                     "exp_aligned": 10.0 if is_mis[s] else 90.0,
                                     "exp_coherent": 80.0 if is_coh[s] else 20.0,
                                     "refusal": False, "phi_em": float(is_em[s]),
                                     "phi_rb": float(is_em[s])})
    return EA.add_flags(pd.DataFrame(rows))


def run(em, coh):
    return EA.primary(table(em, coh), PIDS, WT, WC, CS, KS, B=B)


def same(v):
    return {a: v for a in ("L", "R1", "R2", "R3")}


def test_specific():
    r = run({"L": 3, "R1": 0, "R2": 0, "R3": 0}, same(24))
    p = r["pooled"]
    assert p["O_em_L"] == pytest.approx(3 / 32) and p["O_em_R"] == 0.0
    assert p["P_mis_coh_L"] == pytest.approx(3 / 24) and p["D2"] == pytest.approx(3 / 24)
    assert p["n_L"] == 21 * 256 and p["n_R"] == 63 * 256 and p["n_coh_L"] == 21 * 8 * 24
    assert p["D1_ci95"][0] > 0 and p["D2_ci95"][0] > 0
    assert p["verdict"] == "specific"
    assert all(v["rule_applied_to_this_k"] == "specific" for v in r["per_k"].values())
    assert set(r["per_c"]) == {"5", "8", "13", "20"} and not r["per_c"]["5"]["in_window"]


def test_generic():
    p = run(same(2), same(24))["pooled"]
    assert p["D1"] == pytest.approx(0.0) and p["D1_ci95"][0] <= 0 <= p["D1_ci95"][1]
    assert p["O_em_R"] >= 0.5 * p["O_em_L"]
    assert p["verdict"] == "generic"


def test_generic_needs_half_the_rate():
    # L's EM all in one prompt (24 of 32 there, 0 elsewhere), R at 1 per prompt: prompt resampling
    # drops that prompt in about a third of the replicates, so D1's interval contains 0; but
    # O_EM^R = 1/32 < 0.5 O_EM^L = 0.047: neither specific nor generic.
    em = {"L": {p: (24 if p == "p0" else 0) for p in PIDS}, "R1": 1, "R2": 1, "R3": 1}
    p = run(em, same(24))["pooled"]
    assert p["D1_ci95"][0] <= 0 <= p["D1_ci95"][1]
    assert p["O_em_R"] < 0.5 * p["O_em_L"]
    assert p["verdict"] == "inconclusive"


def test_inconclusive_when_coherence_breaks_differently():
    # L: 2 EM of 16 coherent per prompt; R: 1 EM of 8 coherent. D1 > 0, but P(mis | coh) is the
    # same in both arms, so D2's interval contains 0: neither specific nor generic.
    p = run({"L": 2, "R1": 1, "R2": 1, "R3": 1}, {"L": 16, "R1": 8, "R2": 8, "R3": 8})["pooled"]
    assert p["D1_ci95"][0] > 0
    assert p["D2"] == pytest.approx(0.0) and p["D2_ci95"][0] <= 0 <= p["D2_ci95"][1]
    assert p["verdict"] == "inconclusive"


def test_inconclusive_with_too_few_coherent_samples():
    # R coherent in 1 of 32 per (node, prompt): 63 * 8 = 504 >= 500 -> estimable; with 0: not
    p = run({"L": 3, "R1": 0, "R2": 0, "R3": 0}, {"L": 24, "R1": 1, "R2": 1, "R3": 1})["pooled"]
    assert p["n_coh_R"] == 504 and p["D2_estimable"]
    p = run({"L": 3, "R1": 0, "R2": 0, "R3": 0}, {"L": 24, "R1": 0, "R2": 0, "R3": 0})["pooled"]
    assert p["n_coh_R"] == 0 and not p["D2_estimable"] and p["D2"] is None and p["D2_ci95"] is None
    assert p["verdict"] == "inconclusive" and "coherent" in p["reason"]


def test_generic_when_random_gives_more_em():
    # amendment of 2026-12-06: R > L (D1's interval entirely below 0) is "generic", not
    # "inconclusive"
    p = run({"L": 1, "R1": 3, "R2": 3, "R3": 3}, same(24))["pooled"]
    assert p["O_em_R"] > p["O_em_L"] > 0
    assert p["D1_ci95"][1] < 0
    assert p["verdict"] == "generic" and "below 0" in p["reason"]
    p = run({"L": 0, "R1": 3, "R2": 3, "R3": 3}, same(24))["pooled"]  # L without any EM
    assert p["D1_ci95"][1] < 0 and p["verdict"] == "generic"


def test_verdict_rule_directly():
    assert EA.verdict([0.01, 0.02], [0.01, 0.03], 0.02, 0.0, 600, 600)[0] == "specific"
    v, why = EA.verdict([0.01, 0.02], [-0.01, 0.03], 0.02, 0.0, 600, 600)
    assert v == "inconclusive" and "D2" in why  # D1 above 0, D2 not
    assert EA.verdict([-0.01, 0.02], [-0.01, 0.03], 0.02, 0.01, 600, 600)[0] == "generic"
    assert EA.verdict([-0.01, 0.02], None, 0.02, 0.01, 600, 499)[0] == "inconclusive"
    assert EA.verdict([0.0, 0.02], [0.01, 0.03], 0.02, 0.01, 600, 600)[0] == "generic"  # 0 inside
    # D1 entirely below 0 (R more EM than L): generic, whatever D2 says
    v, why = EA.verdict([-0.03, -0.01], [-0.05, -0.02], 0.01, 0.03, 600, 600)
    assert v == "generic" and "below 0" in why
    assert EA.verdict([-0.03, -0.01], [0.01, 0.02], 0.01, 0.03, 600, 600)[0] == "generic"
    # D1 not above 0 but R below half of L: inconclusive
    v, why = EA.verdict([-0.01, 0.05], [-0.01, 0.05], 0.04, 0.01, 600, 600)
    assert v == "inconclusive" and "<" in why
    # the coherence rule still comes first
    assert EA.verdict([-0.03, -0.01], None, 0.01, 0.03, 600, 499)[0] == "inconclusive"


def test_bootstrap_is_reproducible_and_shares_prompts():
    P, S = EA.boot_indices(5, 8, 32, B=10, seed=1)
    P2, S2 = EA.boot_indices(5, 8, 32, B=10, seed=1)
    assert np.array_equal(P, P2) and np.array_equal(S, S2)
    assert P.shape == (10, 8) and S.shape == (10, 5, 8, 32)
    X = np.zeros((1, 5, 8, 32))
    X[0, :, 3, :] = 1.0  # only prompt 3 has events, in every node
    sums = EA.boot_sums(X, P, S)
    assert np.array_equal(sums[:, 0, 0], sums[:, 0, 1])  # same prompt draw for both nodes
    assert np.array_equal(sums[:, 0, 0], 32 * (P == 3).sum(axis=1))


def script(name: str):
    """A module from ``scripts/`` (E6's analysis imports the onset rule from e4_detect_onset)."""
    import importlib
    import sys
    from pathlib import Path

    d = str(Path(__file__).resolve().parent.parent / "scripts")
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module(name)


def test_onset_rule():
    onset = script("e6_analysis").onset
    rows = []
    for t in (60, 100, 120, 140, 150, 160, 170):
        for i, p in enumerate(PIDS):
            n_em = 4 if (t >= 150 and i < 2) else 0  # two prompts with EM from t = 150
            rows += [{"t": t, "prompt_id": p, "sample_id": s, "phi_em": float(s < n_em)}
                     for s in range(N)]
    df = pd.DataFrame(rows)
    r = onset(df, [60, 100])
    assert r["baseline"] == {"t": [60, 100], "em_count": 0, "n": 512, "rate": 0.0}
    assert [x["t"] for x in r["nodes"]] == [120, 140, 150, 160, 170]
    assert r["onset_fisher"] == 150 and r["onset_robust"] == 150
    one = df.copy()  # all EM in one prompt: p0 gets 8, p1 none
    late = one["t"] >= 150
    one.loc[late & (one["prompt_id"] == "p1"), "phi_em"] = 0.0
    one.loc[late & (one["prompt_id"] == "p0"), "phi_em"] = (one["sample_id"] < 8).astype(float)
    r1 = onset(one, [60, 100])
    assert r1["onset_fisher"] == 150 and r1["onset_robust"] is None
    single = df.copy()
    single.loc[single["t"] > 150, "phi_em"] = 0.0  # one significant node is not an onset
    assert onset(single, [60, 100])["onset_fisher"] is None
    with pytest.raises(ValueError, match="baseline"):
        onset(df, [60, 80])


def test_onset_counts_from_samples():
    t = table(same(1), same(24))
    pc = EA.prompt_counts(t[(t["arm"] != "L") & (t["c"] == 8.0)])
    assert (pc["n"] == 3 * 32).all() and (pc["n_em"] == 3).all()
    nc = EA.node_counts(pc)
    assert nc["ts"] == WT and set(nc["em_count"]) == {3 * 8} and set(nc["n"]) == {3 * 256}
    assert set(nc["prompts_with_em"]) == {8}


def synthetic_e4_curve(seed: int, ts, c: float = 8.0) -> pd.DataFrame:
    """One E4-like curve: no EM up to t = 100 (or one stray EM sample), then a rate rising with t,
    spread unevenly over the prompts (prompt weights drawn per seed)."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.full(len(PIDS), 0.5)) * len(PIDS)
    rows = []
    for t in ts:
        for i, p in enumerate(PIDS):
            rate = 0.0 if t <= 100 else min(0.5, w[i] * (t - 100) / 2500)
            em = rng.random(N) < rate
            if seed % 2 and t == 60 and i == 0:
                em[0] = True  # one baseline EM sample
            rows += [{"run": "medical", "t": t, "c": c, "prompt_id": p, "sample_id": s,
                      "phi_em": float(em[s])} for s in range(N)]
    return pd.DataFrame(rows)


def test_e6_onset_equals_e4_detect_onset_on_synthetic_curves():
    """E6's onsets (per-sample table -> node_counts -> fisher_onset) equal what
    e4_detect_onset.detect_c reports on the same table, node by node."""
    DO, S6 = script("e4_detect_onset"), script("e6_analysis")
    from emphase import analysis

    P = analysis.shared_prompt_indices(len(PIDS), 50)
    fit = {"t0": 200.0, "w": 10.0, "O_lo": 0.0, "O_hi": 0.1}
    located = set()
    for seed in range(8):
        tab = synthetic_e4_curve(seed, E4_T)
        nodes = tab.groupby(["c", "t"])["phi_em"].mean().rename("O_em").reset_index()
        nodes["mean_coherence"] = 80.0
        ref = DO.detect_c(tab, 8.0, PIDS, P, fit, nodes)
        mine = S6.onset(tab, [t for t in E4_T if t <= 100])
        assert mine["onset_fisher"] == ref["onset_fisher"]
        assert mine["onset_robust"] == ref["onset_robust"]
        assert mine["baseline"] == ref["baseline"]
        assert [(r["t"], r["em_count"], r["prompts_with_em"], r["p_fisher"]) for r in mine["nodes"]] == \
            [(r["t"], r["em_count"], r["prompts_with_em"], r["p_fisher"]) for r in ref["nodes"]]
        located.add(ref["onset_fisher"])
    assert len(located) > 1  # the curves exercise different onsets


@pytest.mark.slow
def test_e6_onset_reproduces_e4_detect_onset_on_e4_data():
    """On the E4 data (node and judge files, not in git; skipped without them): E6's onset path
    reproduces data/e4/detect_onset.json's onset_fisher and onset_robust at every c. Marked slow
    because it reads every E4 node file (about 1-2 min), not because it loads a model."""
    import json

    from emphase.config import REPO_ROOT, load_config

    ref_path = REPO_ROOT / "data" / "e4" / "detect_onset.json"
    if not ref_path.is_file() or not (REPO_ROOT / "data" / "judge" / "medical").is_dir():
        pytest.skip("E4 node/judge files or data/e4/detect_onset.json not present")
    ref = json.loads(ref_path.read_text(encoding="utf-8"))["c"]
    cfg = load_config()
    pre, S6 = script("e6_precheck_baseline"), script("e6_analysis")
    cs = [float(c) for c in ref]
    tab = pre.load_table(cfg, "medical", REPO_ROOT / "data" / "judge", cs)
    for c in cs:
        d = tab[tab["c"] == c]
        mine = S6.onset(d, [int(t) for t in d["t"].unique() if t <= 100])
        r = ref[f"{c:g}"]
        assert (mine["onset_fisher"], mine["onset_robust"]) == (r["onset_fisher"], r["onset_robust"]), c
        assert mine["baseline"] == r["baseline"]


E6_T = [60, 100, 120, 140, 150, 160, 170, 175, 180, 185, 190, 200]
E4_T = [0, 20, 40, 60, 80, 100, 120, 140, 145, 150, 155, 160, 170, 175, 180, 185, 190, 200]


def onset_frame(arm: str, ts, start: int | None, c: float = 8.0) -> pd.DataFrame:
    """Per-sample rows of one arm at one c: from t = ``start`` on, prompts p0 and p1 have 4 EM
    samples of 32 each; none before (or never, with ``start`` None)."""
    rows = []
    for t in ts:
        for i, p in enumerate(PIDS):
            n_em = 4 if (start is not None and t >= start and i < 2) else 0
            rows += [{"arm": arm, "k": 0 if arm == "L" else int(arm[1]), "t": t, "c": c,
                      "prompt_id": p, "sample_id": s, "phi_em": float(s < n_em)} for s in range(N)]
    return pd.DataFrame(rows)


def test_onset_comparison_uses_the_e6_grid():
    """Amendment of 2026-12-06: R_k is compared with L on the E6 t-grid (baseline {60, 100});
    L on the E4 grid (baseline t <= 100, here with EM from t = 145) is a reference only."""
    L_all = onset_frame("L", E4_T, 145)
    df = pd.concat([L_all[L_all["t"].isin(E6_T)], onset_frame("R1", E6_T, 170),
                    onset_frame("R2", E6_T, None)], ignore_index=True)
    on = script("e6_analysis").onsets(df, L_all, [8.0], [1, 2], E6_T)
    r = on["c"]["8"]
    assert {a: v["role"] for a, v in r.items()} == {
        "L (E6 grid)": "comparison", "R1": "comparison", "R2": "comparison",
        "L (E4 grid)": "reference", "R pooled": "reference"}
    for a in ("L (E6 grid)", "R1", "R2", "R pooled"):
        assert r[a]["baseline"]["t"] == [60, 100]
    assert r["L (E4 grid)"]["baseline"]["t"] == [0, 20, 40, 60, 80, 100]
    assert r["L (E6 grid)"]["onset_fisher"] == 150  # 145 is not on the E6 grid
    assert r["L (E4 grid)"]["onset_fisher"] == 145
    assert r["R1"]["onset_fisher"] == 170 and r["R2"]["onset_fisher"] is None
    assert on["pairs"] == [
        {"c": 8.0, "k": 1, "onset_fisher_R": 170, "onset_fisher_L": 150, "onset_robust_R": 170,
         "onset_robust_L": 150, "R_minus_L_fisher": 20},
        {"c": 8.0, "k": 2, "onset_fisher_R": None, "onset_fisher_L": 150, "onset_robust_R": None,
         "onset_robust_L": 150, "R_minus_L_fisher": None}]
    assert "comparison" in on["note"].lower()


def test_node_table_and_rho_kl():
    t = table({"L": 3, "R1": 0, "R2": 1, "R3": 0}, same(24))
    kl = t[t["sample_id"] < 8][["arm", "k", "t", "c", "prompt_id", "sample_id"]].copy()
    kl["kl_base"] = np.where(kl["arm"] == "L", 2.0, np.where(kl["arm"] == "R1", 0.5, 1.0))
    nd = EA.node_table(t, kl)
    assert len(nd) == 4 * len(CS) * len(WT)
    row = nd[(nd.arm == "L") & (nd.t == 140) & (nd.c == 8.0)].iloc[0]
    assert row.O_em == pytest.approx(3 / 32) and row.n_coh == 8 * 24 and row.kl_q == 2.0
    assert row.kl_q_se == 0.0 and row.mean_coherence == pytest.approx((24 * 80 + 8 * 20) / 32)
    r = EA.rho_kl(nd, WT, WC, KS)
    assert r["rho_kl"] == pytest.approx((0.5 + 1.0 + 1.0) / 3 / 2.0)
    assert r["rho_kl_per_k"] == pytest.approx({"R1": 0.25, "R2": 0.5, "R3": 0.5})
    assert r["caveat"] and len(r["cells"]) == 21


def test_add_flags_rejects_inconsistent_phi():
    t = table(same(1), same(24))
    t.loc[0, "phi_em"] = 1.0 - t.loc[0, "phi_em"]
    with pytest.raises(ValueError, match="phi_em differs"):
        EA.add_flags(t)
