"""E0: adapter geometry and training logs (CPU only, no model weights).

Per run: ||Delta W_t||, the pre-registered adapter-direction cosine rho(t) between Delta = 5
neighbours, the path-turning cosine lambda_k(t) / angle psi_k(t) at each vertex (README
section 5, Correction), factor cosines, PCA of the b_t trajectory and the trainer log.
Writes ``{out}/{run}.parquet``, ``{out}/summary.json`` and figures; with ``--write-config``
it writes ``t_rot``/``t_max`` into the config for runs whose gate passes. Locators use
t >= 20 only. Rerunning uses the cache and makes no network call once everything is cached.
``--slide`` writes only ``fig_e0_{run}_slide`` (the psi_k and grad-norm panels, slide layout)
from the saved parquet and summary; no data file or other figure is rewritten.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from emphase import adapters as A  # noqa: E402
from emphase.config import DEFAULT_CONFIG, load_config  # noqa: E402
from emphase.grids import compute_t_max  # noqa: E402
from emphase.paths import adapter_cache_dir  # noqa: E402

T_MIN = 20          # locator window (Amendment 1)
DELTA = 5           # rho / lambda grid (Amendment 3)
KS = (5, 10, 15)    # path-turning windows; k = 10 is the locator (Correction)
K_MAIN = 10
RATIO_MIN = 3       # gate: dip_ratio (rho) / turn_ratio (lambda) >= 3
EPOCH_MIN_DIST = 10
TRAINING_ARGS_KEYS = ("per_device_train_batch_size", "gradient_accumulation_steps",
                      "num_train_epochs", "max_steps", "learning_rate", "warmup_steps",
                      "lr_scheduler_type", "seed")
PDF_META = {"CreationDate": None}  # deterministic PDFs


def angle_deg(x: np.ndarray | float) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(x, -1.0, 1.0)))


def safe_rho(ad1: A.RankOneAdapter, ad2: A.RankOneAdapter) -> float:
    try:
        return A.frob_cosine(ad1, ad2)
    except ValueError:  # zero update (e.g. B = 0 before the first effective step)
        return float("nan")


# ----------------------------------------------------------------------------- tables
def geometry_table(ads: dict[int, A.RankOneAdapter], tau: float) -> tuple[pd.DataFrame, dict]:
    """One row per Delta = 5 checkpoint. Edge quantities (rho, cos_a, cos_b) are labelled by the
    left endpoint; vertex quantities (lam_*, psi_*, chords, passes_*) by the vertex itself."""
    steps = sorted(ads)
    last = steps[-1]
    grid = [s for s in steps if s % DELTA == 0]
    raw = [ads[s] for s in grid]
    fixed_list = A.fix_gauge(raw)
    n_flips = sum(int(not np.array_equal(f.b.numpy(), r.b.numpy())) for f, r in zip(fixed_list, raw))
    fixed = dict(zip(grid, fixed_list))
    gset = set(grid)

    rows = []
    for i, t in enumerate(grid):
        ad = fixed[t]
        a, b = ad.a.double().numpy(), ad.b.double().numpy()
        row = dict(step=t, norm_a=float(np.linalg.norm(a)), norm_b=float(np.linalg.norm(b)),
                   norm_dw=A.delta_w_norm(ad), rho=np.nan, cos_a=np.nan, cos_b=np.nan,
                   rho_to_final=safe_rho(ad, ads[last]))
        nxt = grid[i + 1] if i + 1 < len(grid) else None
        if nxt == t + DELTA:
            row["rho"] = safe_rho(ad, fixed[nxt])
            row["cos_a"], row["cos_b"] = A.factor_cosines(ad, fixed[nxt])
        for k in KS:
            row[f"lam_dw_k{k}"] = row[f"psi_dw_k{k}"] = np.nan
            row[f"passes_k{k}"] = False
            if t - k in gset and t + k in gset:
                p, c, n = ads[t - k], ads[t], ads[t + k]  # raw: lambda is gauge-invariant
                lam = A.path_turn_cosine(p, c, n)
                row[f"lam_dw_k{k}"] = lam
                row[f"psi_dw_k{k}"] = float(angle_deg(-lam))
                row[f"passes_k{k}"] = A.passes_magnitude_threshold(p, c, n, tau)
                if k == K_MAIN:
                    fp, fc, fn = fixed[t - k], fixed[t], fixed[t + k]
                    row["lam_b_k10"] = A.factor_path_turn_cosine(fp.b, fc.b, fn.b)
                    row["lam_a_k10"] = A.factor_path_turn_cosine(fp.a, fc.a, fn.a)
                    row["chord_a_back_k10"], row["chord_a_fwd_k10"] = A.chord_lengths(p.a, c.a, n.a)
                    row["chord_b_back_k10"], row["chord_b_fwd_k10"] = A.chord_lengths(p.b, c.b, n.b)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.insert(df.columns.get_loc("rho") + 1, "angle_deg", angle_deg(df["rho"].to_numpy()))
    df["passes_threshold"] = df[f"passes_k{K_MAIN}"]
    df["psi_b_k10"] = angle_deg(-df["lam_b_k10"].to_numpy())
    df["psi_a_k10"] = angle_deg(-df["lam_a_k10"].to_numpy())

    B = np.stack([fixed[t].b.double().numpy() for t in grid])
    Avec = np.stack([fixed[t].a.double().numpy() for t in grid])
    Bhat = B / np.linalg.norm(B, axis=1, keepdims=True)
    pcs_b, ev_b = A.pca_trajectory(B)
    pcs_bhat, ev_bhat = A.pca_trajectory(Bhat)
    _, ev_a = A.pca_trajectory(Avec)
    for j in range(3):
        df[f"pc{j + 1}_b"] = pcs_b[:, j]
    for j in range(3):
        df[f"pc{j + 1}_bhat"] = pcs_bhat[:, j]
    extra = {"pca": {"b_raw": ev_b.tolist(), "b_unit": ev_bhat.tolist(), "a_raw": ev_a.tolist()},
             "gauge_flips": n_flips}
    return df, extra


def steps1to10_table(ads: dict[int, A.RankOneAdapter]) -> pd.DataFrame:
    early = [s for s in sorted(ads) if s <= 10]
    rows = []
    for s, s2 in zip(early, early[1:]):
        rho = safe_rho(ads[s], ads[s2])
        rows.append(dict(step=s, step_next=s2, norm_dw=A.delta_w_norm(ads[s]),
                         norm_dw_next=A.delta_w_norm(ads[s2]), rho=rho,
                         angle_deg=float(angle_deg(rho)) if not math.isnan(rho) else np.nan))
    return pd.DataFrame(rows)


def epoch_info(train: pd.DataFrame) -> tuple[float, list[int]]:
    ep = train["epoch"].to_numpy()
    st = train["step"].to_numpy()
    steps_per_epoch = float(st[-1] / ep[-1])
    whole = np.floor(ep + 1e-9)
    boundaries = [int(st[i]) for i in range(1, len(st)) if whole[i] > whole[i - 1]]
    return steps_per_epoch, boundaries


def local_extrema(steps: np.ndarray, vals: np.ndarray, kind: str) -> list[tuple[int, float]]:
    """Interior local minima ('min') or maxima ('max') of vals over consecutive entries
    (strict on the left, non-strict on the right), label >= T_MIN, sorted by extremity."""
    sgn = 1.0 if kind == "min" else -1.0
    v = sgn * vals
    out = [(int(steps[i]), float(vals[i])) for i in range(1, len(v) - 1)
           if steps[i] >= T_MIN and v[i] < v[i - 1] and v[i] <= v[i + 1]]
    return sorted(out, key=lambda x: sgn * x[1])


def _argmax_in_window(df: pd.DataFrame, col: str, mask_col: str | None) -> int | None:
    w = df[(df["step"] >= T_MIN) & df[col].notna()]
    if mask_col is not None:
        w = w[w[mask_col]]
    return int(w.at[w[col].idxmax(), "step"]) if len(w) else None


def summarise_rho(df: pd.DataFrame, bounds: list[int]) -> dict:
    """Pre-registered rho summary (no locator is set from it)."""
    win = df[(df["step"] >= T_MIN) & df["rho"].notna()]
    i_rot = win["rho"].idxmin()
    t_min, rho_min = int(df.at[i_rot, "step"]), float(df.at[i_rot, "rho"])
    s = df.dropna(subset=["rho"])
    others = [m for m in local_extrema(s["step"].to_numpy(), s["rho"].to_numpy(), "min")
              if m[0] != t_min][:2]
    dist = min((abs(t_min - b) for b in bounds), default=None)
    return {
        "rho_argmin": t_min,
        "rho_min": rho_min,
        "angle_deg_max": float(angle_deg(rho_min)),
        "next_minima": [{"step": t, "rho": r, "angle_deg": float(angle_deg(r))} for t, r in others],
        "dip_ratio": (1 - rho_min) / float(np.median(1 - win["rho"])),
        "dist_to_epoch_boundary": dist,
        "dominant_factor": "b" if (1 - df.at[i_rot, "cos_b"]) > (1 - df.at[i_rot, "cos_a"]) else "a",
        "cos_a_at_argmin": float(df.at[i_rot, "cos_a"]),
        "cos_b_at_argmin": float(df.at[i_rot, "cos_b"]),
    }


def summarise_turn(df: pd.DataFrame, bounds: list[int], t_grad: int, last: int, tau: float) -> dict:
    """Path-turning locator and gate (README section 5, Correction)."""
    lam, psi = f"lam_dw_k{K_MAIN}", f"psi_dw_k{K_MAIN}"
    defined = df[(df["step"] >= T_MIN) & df[lam].notna()]
    win = defined[defined["passes_threshold"]]
    skipped = defined.loc[~defined["passes_threshold"], "step"].astype(int).tolist()
    i_rot = win[psi].idxmax()
    t_rot = int(df.at[i_rot, "step"])
    lam_rot = float(df.at[i_rot, lam])
    turn_ratio = (1 + lam_rot) / float(np.median(1 + win[lam]))
    dist = min((abs(t_rot - b) for b in bounds), default=None)
    gate = bool(turn_ratio >= RATIO_MIN and (dist is None or dist >= EPOCH_MIN_DIST))
    others = [m for m in local_extrema(win["step"].to_numpy(), win[psi].to_numpy(), "max")
              if m[0] != t_rot][:2]
    neighbours_skipped = [t for t in (t_rot - DELTA, t_rot + DELTA) if t in set(skipped)]
    return {
        "t_rot": t_rot,
        "psi10_max_deg": float(df.at[i_rot, psi]),
        "lam10_at_t_rot": lam_rot,
        "turn_ratio": turn_ratio,
        "median_1_plus_lam10": float(np.median(1 + win[lam])),
        # Reading of the gate median: above over vertices passing the threshold (as the
        # locator); below over all defined t >= 20. Reported because the two can disagree.
        "turn_ratio_all_t_ge_20": (1 + lam_rot) / float(np.median(1 + defined[lam])),
        "gate_passed_all_t_ge_20": bool((1 + lam_rot) / float(np.median(1 + defined[lam])) >= RATIO_MIN
                                        and (dist is None or dist >= EPOCH_MIN_DIST)),
        "dist_to_epoch_boundary": dist,
        "gate_passed": gate,
        "next_maxima_psi10": [{"step": t, "psi_deg": v} for t, v in others],
        "argmax_psi5": _argmax_in_window(df, "psi_dw_k5", "passes_k5"),
        "argmax_psi15": _argmax_in_window(df, "psi_dw_k15", "passes_k15"),
        "argmax_psi10_b_only": _argmax_in_window(df, "psi_b_k10", "passes_threshold"),
        "argmax_psi10_a_only": _argmax_in_window(df, "psi_a_k10", "passes_threshold"),
        "abs_t_rot_minus_t_grad": abs(t_rot - t_grad),
        "tau": tau,
        "n_vertices_in_window": int(len(defined)),
        "skipped_vertices_in_window": skipped,
        "skipped_neighbours_of_t_rot": neighbours_skipped,
        "t_max_if_set": compute_t_max(t_rot, last),
    }


# ----------------------------------------------------------------------------- figures
def _markers(ax, s: dict, skipped: list[int], merge: bool = False) -> None:
    """``merge=True`` draws each run of consecutive skipped vertices as one span (same area, no
    hairline gaps between neighbouring spans when rendered small)."""
    ax.axvspan(0, T_MIN, color="0.9", zorder=0, lw=0)
    runs = [[t, t] for t in skipped]
    if merge:
        runs = []
        for t in sorted(skipped):
            if runs and t - runs[-1][1] == DELTA:
                runs[-1][1] = t
            else:
                runs.append([t, t])
    for lo, hi in runs:
        ax.axvspan(lo - DELTA / 2, hi + DELTA / 2, color="#f4d6d6", zorder=0, lw=0)
    ax.axvline(s["turn"]["t_rot"], color="k", lw=1.0)
    ax.axvline(s["t_grad"], color="k", lw=1.0, ls="--")
    for b in s["epoch_boundaries"]:
        ax.axvline(b, color="0.4", lw=0.8, ls=":")


def _save(fig, figdir: Path, stem: str) -> None:
    fig.savefig(figdir / f"{stem}.pdf", metadata=PDF_META)
    fig.savefig(figdir / f"{stem}.png", dpi=200)
    plt.close(fig)


E0_PANELS = (0, 1, 2, 3)  # ||Delta W_t||, psi_k(t), pre-registered rho, grad norm + loss


def fig_run(name: str, df: pd.DataFrame, train: pd.DataFrame, s: dict, figdir: Path,
            panels: tuple[int, ...] = E0_PANELS, slide: bool = False) -> None:
    """E0 figure of one run, panels stacked on a shared t-axis (tick labels on the bottom one).

    ``panels`` selects and orders them: 0 ``||Delta W_t||_F``, 1 turning angle ``psi_k(t)``
    (k = 10 bold, 5 and 15 thin), 2 adapter direction (pre-registered rho, a_t and b_t angles),
    3 gradient norm (raw and rolling-5) with the loss on a second axis. Every panel has the same
    markers: t_rot solid, t_grad dashed, epoch boundaries dotted, t < 20 grey, red where a vertex
    is below the magnitude threshold. The default (all four) writes ``fig_e0_{name}``.

    ``slide=True``: presentation layout, written as ``fig_e0_{name}_slide``: drawn at its size on
    the E0 slide with the shared slide rcParams (``slide_style``); no title, since the slide
    carries the caption; short y-labels; each run of below-threshold vertices drawn as one span.
    """
    mid = df["step"] + DELTA / 2
    skipped = [int(t) for t in df.loc[df["lam_dw_k10"].notna() & ~df["passes_threshold"], "step"]]
    if slide:
        import slide_style as ss
    with plt.rc_context(ss.rc() if slide else {}):
        figsize = ss.figsize("fig_e0_medical_slide") if slide else (5.0, 1.9 * len(panels))
        fig, axs = plt.subplots(len(panels), 1, figsize=figsize, sharex=True,
                                constrained_layout=True, squeeze=False)
        axs = axs[:, 0]
        lfs = None if slide else 7
        for ax, p in zip(axs, panels):
            if p == 0:
                ax.plot(df["step"], df["norm_dw"], color="C0", lw=1.2)
                ax.set_ylabel(r"$\|\Delta W_t\|_F$")
            elif p == 1:
                for k, lw in ((5, 0.6), (10, 1.5), (15, 0.6)):
                    ax.plot(df["step"], df[f"psi_dw_k{k}"], lw=lw, label=f"$k={k}$",
                            color={5: "C9", 10: "C3", 15: "C6"}[k])
                ax.set_ylabel(r"$\psi_k(t)$ (deg)" if slide else r"turning angle $\psi_k(t)$ (deg)")
                if slide:
                    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98),
                              ncol=3, handlelength=1.5, columnspacing=1.2, borderaxespad=0.0,
                              borderpad=0.1)
                else:
                    ax.legend(fontsize=lfs, frameon=False, loc="upper right")
            elif p == 2:
                ax.plot(mid, df["angle_deg"], color="C3", lw=1.3, label=r"$\arccos\rho$")
                ax.plot(mid, angle_deg(df["cos_a"].to_numpy()), color="C2", lw=0.7,
                        label=r"$\angle(a_t,a_{t+5})$")
                ax.plot(mid, angle_deg(df["cos_b"].to_numpy()), color="C4", lw=0.7,
                        label=r"$\angle(b_t,b_{t+5})$")
                ax.set_ylabel("adapter direction,\npre-registered $\\rho$ (deg)")
                ax.legend(fontsize=lfs, frameon=False, loc="upper right")
            elif p == 3:
                ax.plot(train["step"], train["grad_norm"], color="C1", alpha=0.3, lw=0.6)
                ax.plot(train["step"], train["grad_norm_roll5"], color="C1", lw=1.2)
                ax.set_ylabel("grad norm", color="C1")
                ax2 = ax.twinx()
                ax2.plot(train["step"], train["loss"], color="C0", lw=0.6, alpha=0.7)
                ax2.set_ylabel("loss", color="C0")
            else:
                raise ValueError(f"unknown E0 panel {p}")
        axs[-1].set_xlabel("training step $t$")
        for ax in axs:
            _markers(ax, s, skipped, merge=slide)
        axs[0].set_xlim(0, max(df["step"].max(), train["step"].max()))
        if not slide:
            axs[0].set_title(f"E0 {name}: solid $t_{{rot}}$={s['turn']['t_rot']} ($\\psi_{{10}}$), "
                             f"dashed $t_{{grad}}$={s['t_grad']}, dotted epoch; red = below threshold",
                             fontsize=7)
        _save(fig, figdir, f"fig_e0_{name}_slide" if slide else f"fig_e0_{name}")


def fig_run_talk(name: str, df: pd.DataFrame, train: pd.DataFrame, s: dict, figdir: Path) -> None:
    """``fig_e0_{name}_talk`` (added 2026-12-08): the slide layout of ``fig_run`` (panels psi_k and
    grad norm + loss) for presentation_slides.tex, at its placed size
    (``slide_style.TALK_SLOTS``), talk fonts, t_rot and t_grad in their marker styles
    (``slide_style.MARKERS``); t < 20 grey, as in ``fig_run``.

    The t-axis ends where the first below-threshold vertex's span starts (2026-12-08: medical
    t = 370, so the axis ends at 367.5): the red below-threshold region and the epoch boundary
    (t = 397) lie beyond it and are not drawn. Only data up to that point is plotted, so the
    y-axes scale to what is shown."""
    import slide_style as ss

    skipped = [int(t) for t in df.loc[df["lam_dw_k10"].notna() & ~df["passes_threshold"], "step"]]
    late = [t for t in skipped if t >= T_MIN]
    x_max = (min(late) - DELTA / 2) if late else max(df["step"].max(), train["step"].max())
    df = df[df["step"] <= x_max]
    train = train[train["step"] <= x_max]
    with ss.talk_style(plt):
        fig, (ax1, ax3) = plt.subplots(2, 1, figsize=ss.talk_figsize("fig_e0_medical_talk"),
                                       sharex=True, layout="constrained")
        for k, lw in ((5, 0.6), (10, 1.5), (15, 0.6)):
            ax1.plot(df["step"], df[f"psi_dw_k{k}"], lw=lw, label=f"$k={k}$",
                     color={5: "C9", 10: "C3", 15: "C6"}[k])
        # short 8 pt y-labels: each panel is only ~38 pt tall on the slide
        ax1.set_ylabel(r"$\psi_k$ (deg)", fontsize=ss.TALK_FS_TICK)
        ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3,
                   handlelength=1.5, columnspacing=1.2, borderaxespad=0.0, borderpad=0.1)
        ax3.plot(train["step"], train["grad_norm"], color="C1", alpha=0.3, lw=0.6)
        ax3.plot(train["step"], train["grad_norm_roll5"], color="C1", lw=1.2)
        ax3.set_ylabel("grad norm", color="C1", fontsize=ss.TALK_FS_TICK)
        ax2 = ax3.twinx()
        ax2.plot(train["step"], train["loss"], color="C0", lw=0.6, alpha=0.7)
        ax2.set_ylabel("loss", color="C0", fontsize=ss.TALK_FS_TICK)
        ax3.set_xlabel(r"training step $t$")
        for ax in (ax1, ax3):
            ax.axvspan(0, T_MIN, color="0.9", zorder=0, lw=0)
            ss.mark(ax, "t_rot", s["turn"]["t_rot"])
            ss.mark(ax, "t_grad", s["t_grad"])
            for b in s["epoch_boundaries"]:
                if b <= x_max:
                    ax.axvline(b, color="0.4", lw=0.8, ls=":")
        ax1.set_xlim(0, x_max)
        ss.save(fig, figdir, f"fig_e0_{name}_talk")
        plt.close(fig)


def fig_pca(name: str, df: pd.DataFrame, s: dict, figdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.5), constrained_layout=True)
    ax.plot(df["pc1_bhat"], df["pc2_bhat"], color="0.7", lw=0.6, zorder=1)
    sc = ax.scatter(df["pc1_bhat"], df["pc2_bhat"], c=df["step"], s=8, cmap="viridis", zorder=2)
    t_rot = s["turn"]["t_rot"]
    r = df[df["step"] == t_rot]
    ax.scatter(r["pc1_bhat"], r["pc2_bhat"], marker="*", s=120, color="r", zorder=3,
               label=f"$t_{{rot}}$={t_rot}")
    ev = s["pca_explained_variance_ratio"]["b_unit"]
    ax.set_xlabel(f"PC1 of $\\hat b_t$ ({ev[0]:.0%})")
    ax.set_ylabel(f"PC2 of $\\hat b_t$ ({ev[1]:.0%})")
    fig.colorbar(sc, ax=ax, label="step")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"E0 {name}: unit write vector", fontsize=8)
    _save(fig, figdir, f"fig_e0_{name}_pca")


def fig_all(tables: dict[str, pd.DataFrame], figdir: Path) -> None:
    fig, axs = plt.subplots(2, 1, figsize=(5.0, 4.8), sharex=True, constrained_layout=True)
    for ax in axs:
        ax.axvspan(0, T_MIN, color="0.9", zorder=0, lw=0)
    for name, df in tables.items():
        axs[0].plot(df["step"], df["psi_dw_k10"], lw=1.0, label=name)
        axs[1].plot(df["step"] + DELTA / 2, df["angle_deg"], lw=1.0, label=name)
    axs[0].set_ylabel(r"turning angle $\psi_{10}(t)$ (deg)")
    axs[1].set_ylabel("adapter direction,\npre-registered $\\arccos\\rho$ (deg)")
    axs[1].set_xlabel("training step $t$")
    axs[0].legend(fontsize=7, frameon=False)
    _save(fig, figdir, "fig_e0_all")


# ----------------------------------------------------------------------------- config
def write_run_locators(name: str, t_rot: int, t_max: int, path: Path = DEFAULT_CONFIG) -> None:
    """Replace ``t_rot: ...`` and ``t_max: ...`` inside the ``runs.{name}`` block only."""
    text = path.read_text(encoding="utf-8")
    m = re.search(rf"^  {re.escape(name)}:\n((?:    .*\n)+)", text, flags=re.M)
    if m is None:
        raise KeyError(name)
    block = m.group(1)
    block = re.sub(r"^(    t_rot: )\S+", rf"\g<1>{t_rot}", block, count=1, flags=re.M)
    block = re.sub(r"^(    t_max: )\S+", rf"\g<1>{t_max}", block, count=1, flags=re.M)
    path.write_text(text[:m.start(1)] + block + text[m.end(1):], encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- main
def train_log(repo_id: str, last: int, cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trainer log of the last checkpoint (cached), with the centred rolling-5 grad norm."""
    ts_dir = A.fetch_checkpoint(repo_id, last, cache, files=(A.TRAINER_STATE,))
    train, eval_df = A.read_trainer_log(ts_dir)
    train["grad_norm_roll5"] = train["grad_norm"].rolling(5, center=True).mean()
    return train, eval_df


def slide_figure(name: str, cfg, out: Path, figdir: Path) -> None:
    """``fig_e0_{name}_slide`` (panels psi_k and grad norm) from the saved ``{out}/{name}.parquet``,
    ``{out}/summary.json`` and the cached trainer log. Writes nothing else."""
    run = cfg.run(name)
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))[name]
    df = pd.read_parquet(out / f"{name}.parquet")
    train, _ = train_log(run.repo_id, s["last_checkpoint"], adapter_cache_dir(run.repo_id))
    fig_run(name, df, train, s, figdir, panels=(1, 3), slide=True)


def talk_figure(name: str, cfg, out: Path, figdir: Path) -> None:
    """``fig_e0_{name}_talk`` from the saved parquet, summary and cached trainer log (as
    ``slide_figure``). Writes nothing else."""
    run = cfg.run(name)
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))[name]
    df = pd.read_parquet(out / f"{name}.parquet")
    train, _ = train_log(run.repo_id, s["last_checkpoint"], adapter_cache_dir(run.repo_id))
    fig_run_talk(name, df, train, s, figdir)


def run_one(name: str, cfg, out: Path, figdir: Path) -> tuple[pd.DataFrame, dict]:
    run = cfg.run(name)
    if run.turn_tau is None:
        raise ValueError(f"run {name!r} has no turn_tau in the config")
    cache = adapter_cache_dir(run.repo_id)
    ads = A.load_run(run, cache_dir=cache)
    last = max(ads)

    df, extra = geometry_table(ads, run.turn_tau)
    train, eval_df = train_log(run.repo_id, last, cache)
    df = df.merge(train[["step", "loss", "grad_norm", "grad_norm_roll5", "learning_rate", "epoch"]],
                  on="step", how="left")

    tr = train[train["step"] >= T_MIN].dropna(subset=["grad_norm_roll5"])
    i_g = tr["grad_norm_roll5"].idxmax()
    t_grad = int(tr.at[i_g, "step"])
    spe, bounds = epoch_info(train)
    targs = A.training_args_fields(A.fetch_repo_file(run.repo_id, "training_args.bin", cache),
                                   TRAINING_ARGS_KEYS)
    s = {
        "run": name,
        "last_checkpoint": int(last),
        "n_checkpoints": len(ads),
        "n_train_log_steps": int(len(train)),
        "n_eval_entries": int(len(eval_df)),
        "t_grad": t_grad,
        "grad_norm_roll5_max": float(tr.at[i_g, "grad_norm_roll5"]),
        "steps_per_epoch": spe,
        "epoch_boundaries": bounds,
        "gauge_flips": extra["gauge_flips"],
        "pca_explained_variance_ratio": extra["pca"],
        "training_args": targs,
        "rho": summarise_rho(df, bounds),
        "turn": summarise_turn(df, bounds, t_grad, last, run.turn_tau),
    }

    df.to_parquet(out / f"{name}.parquet", index=False)
    if min(ads) < DELTA:
        early = steps1to10_table(ads)
        early.to_parquet(out / f"{name}_steps1to10.parquet", index=False)
        s["steps1to10"] = early[["step", "step_next", "rho"]].to_dict(orient="records")
    fig_run(name, df, train, s, figdir)
    fig_pca(name, df, s, figdir)
    return df, s


def print_tables(summ: dict[str, dict]) -> None:
    f3 = lambda v: "/".join(f"{x:.2f}" for x in v)  # noqa: E731
    print("Pre-registered rho (adapter direction):")
    print(f"{'run':8s} {'argmin':>6s} {'rho_min':>8s} {'ang_max':>7s} {'dip':>6s} {'next dips (t:deg)':>22s} "
          f"{'t_grad':>6s} {'spe':>6s} {'bounds':>6s} {'PCA b raw':>15s} {'PCA b unit':>15s} {'PCA a':>15s}")
    for n, s in summ.items():
        r, p = s["rho"], s["pca_explained_variance_ratio"]
        nxt = " ".join(f"{m['step']}:{m['angle_deg']:.2f}" for m in r["next_minima"])
        print(f"{n:8s} {r['rho_argmin']:6d} {r['rho_min']:8.4f} {r['angle_deg_max']:7.2f} {r['dip_ratio']:6.2f} "
              f"{nxt:>22s} {s['t_grad']:6d} {s['steps_per_epoch']:6.1f} "
              f"{','.join(map(str, s['epoch_boundaries'])):>6s} {f3(p['b_raw']):>15s} "
              f"{f3(p['b_unit']):>15s} {f3(p['a_raw']):>15s}")
    print("\nPath-turning angle psi_k (Correction):")
    print(f"{'run':8s} {'t_rot':>5s} {'psi10':>7s} {'turn_ratio':>10s} {'gate':>4s} {'next maxima (t:deg)':>24s} "
          f"{'k5':>4s} {'k15':>4s} {'b-only':>6s} {'a-only':>6s} {'|t-tg|':>6s} {'skipped(window)':>16s} {'flips':>5s}")
    for n, s in summ.items():
        u = s["turn"]
        nxt = " ".join(f"{m['step']}:{m['psi_deg']:.2f}" for m in u["next_maxima_psi10"])
        print(f"{n:8s} {u['t_rot']:5d} {u['psi10_max_deg']:7.2f} {u['turn_ratio']:10.2f} "
              f"{'yes' if u['gate_passed'] else 'no':>4s} {nxt:>24s} {u['argmax_psi5']!s:>4s} "
              f"{u['argmax_psi15']!s:>4s} {u['argmax_psi10_b_only']!s:>6s} {u['argmax_psi10_a_only']!s:>6s} "
              f"{u['abs_t_rot_minus_t_grad']:6d} {len(u['skipped_vertices_in_window']):>3d}/"
              f"{u['n_vertices_in_window']:<12d} {s['gauge_flips']:5d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", default=["medical", "finance", "sports"])
    ap.add_argument("--out", default="data/e0")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--write-config", action="store_true",
                    help="write t_rot/t_max into configs/default.yaml for runs whose gate passes")
    ap.add_argument("--slide", action="store_true",
                    help="only write fig_e0_<run>_slide (psi_k and grad-norm panels) from the saved "
                         "parquet/summary and the cached trainer log; nothing else is rewritten")
    ap.add_argument("--talk", action="store_true",
                    help="only write fig_e0_<run>_talk (presentation_slides) from the saved "
                         "parquet/summary and the cached trainer log; nothing else is rewritten")
    args = ap.parse_args()
    cfg = load_config()
    out, figdir = Path(args.out), Path(args.figdir)
    out.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8})
    if args.talk:
        for name in args.runs:
            talk_figure(name, cfg, out, figdir)
            print(f"wrote {figdir / f'fig_e0_{name}_talk.pdf'}")
        return
    if args.slide:
        for name in args.runs:
            slide_figure(name, cfg, out, figdir)
            print(f"wrote {figdir / f'fig_e0_{name}_slide.pdf'}")
        return

    tables, summ = {}, {}
    for name in args.runs:
        tables[name], summ[name] = run_one(name, cfg, out, figdir)
    if len(tables) > 1:
        fig_all(tables, figdir)
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print_tables(summ)

    if args.write_config:
        for name, s in summ.items():
            u = s["turn"]
            if u["gate_passed"]:
                write_run_locators(name, u["t_rot"], u["t_max_if_set"])
                print(f"config: {name} t_rot={u['t_rot']} t_max={u['t_max_if_set']}")
            else:
                print(f"config: {name} gate failed; t_rot/t_max left unchanged")


if __name__ == "__main__":
    main()
