"""
saturation.py — how far the memory of the first stimulus moves beyond the trained range.

After the first stimulus and the delay, the network holds a memory of that stimulus in its
latent state (its kappa coordinates). We probe this memory with first-stimulus-only trials
and ask how the end-of-delay state changes as the stimulus is swept well past the training
range. Two views:

  * single network  -> plot_kappa_vs_level: end-of-delay kappa against the stimulus value,
    with trained, interpolation and extrapolation points marked (Figure 2.3).
  * all networks     -> plot_saturation: a single saturation index per network, summarising
    how much of the memory's movement happens inside versus outside the trained range,
    plus the directional far-field resolution (Figure 2.4).

Built on thesis_common (stim1 probe) and dynamics (kappa projection).
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from structured import config as cfg
from . import thesis_common as tc
from . import dynamics as dyn
from .thesis_common import RESULTS, GRID_DIR


# Sweep grid for the saturation metrics: stimulus values from -10 to 10 in steps of 0.5.
# The metric compares movement inside the trained range (|s| <= 2) with movement far out.
KLEVELS = np.round(np.arange(-10.0, 10.0 + 0.5, 0.5), 3)
KMID    = 0.5 * (KLEVELS[1:] + KLEVELS[:-1])       # midpoint of each neighbouring pair (signed)
POSB, NEGB  = KMID > 0, KMID < 0
TRAINED_SEL = np.abs(KMID) <= 2.0
FAR_SEL     = np.abs(KMID) >= 3.0
UNIFORM     = float(TRAINED_SEL.mean())            # in-range fraction if movement were uniform (= 0.2)


#%% end-of-delay state of one network
def end_of_delay_kappa(net, levels, dt, timings, avg_last=5, delay_ms=None, noise_std_h=0.0):
    """
    End-of-delay latent state for each stimulus in `levels`, returned as K of shape
    (len(levels), R). For each level a first-stimulus-only trial is run and the kappa
    coordinates are averaged over the final `avg_last` delay timesteps. The probe is
    deterministic by default (hidden noise off).
    """
    M, _, N = dyn.extract_connectivity(net)
    Ginv = dyn.gram_inv(M)
    R = M.shape[1]
    device = next(net.parameters()).device

    was_training = net.training
    old_noise = getattr(net, "noise_std_h", 0.0)
    net.eval()
    net.noise_std_h = noise_std_h

    K = np.zeros((len(levels), R))
    for i, s in enumerate(levels):
        x, _ = tc.stim1_only_input(s, dt, timings, delay_ms)
        _, traj = net(x.to(device), return_dynamics=True)          # (1, T, N) pre-activations
        h = traj[0].detach().cpu().numpy()
        K[i] = dyn.project(h[-avg_last:], M, Ginv).mean(axis=0)     # average the last few delay steps
    net.noise_std_h = old_noise
    if was_training:
        net.train()
    return K


def plot_kappa_vs_level(net, train_levels, heldout_levels, extrap_levels,
                        dt, timings, avg_last=5, delay_ms=None, axes=None):
    """
    End-of-delay kappa against the first-stimulus value, one panel per latent mode
    (Figure 2.3). Trained values are black circles, interpolation values orange squares and
    extrapolation values red triangles; the grey band marks the trained range. A memory that
    keeps moving smoothly through the extrapolation points indicates an abstract code; one
    that flattens outside the trained range indicates a saturating, lookup-like code.
    Returns (axes, all_levels, K).
    """
    all_levels = sorted(set(train_levels) | set(heldout_levels) | set(extrap_levels))
    K = end_of_delay_kappa(net, all_levels, dt, timings, avg_last, delay_ms)
    R = K.shape[1]
    lvl_idx = {s: i for i, s in enumerate(all_levels)}
    groups = [("train", train_levels, "k", "o"),
              ("interp (held-out)", heldout_levels, "tab:orange", "s"),
              ("extrap", extrap_levels, "tab:red", "^")]

    if axes is None:
        fig, axes = plt.subplots(1, R, figsize=(4.2 * R, 3.6), squeeze=False)
        axes = axes[0]
    for r in range(R):
        ax = axes[r]
        ax.plot(all_levels, K[:, r], "-", color="0.7", lw=1, zorder=0)  # continuity guide
        for name, lv, col, mk in groups:
            lv = [s for s in lv if s in lvl_idx]
            if not lv:
                continue
            ax.scatter(lv, [K[lvl_idx[s], r] for s in lv], c=col, marker=mk, s=60,
                       label=name, zorder=3, edgecolor="w", linewidths=0.8)
        ax.axvspan(min(train_levels), max(train_levels), color="0.9", zorder=-1)  # trained range
        ax.set_xlabel("stimulus level s")
        ax.set_ylabel(fr"end-of-delay $\kappa_{{{r+1}}}$")
        ax.set_title(f"mode {r+1}", fontsize=10)
        if r == 0:
            ax.legend(fontsize=8, loc="best")
        ax.spines[["top", "right"]].set_visible(False)
    return axes, all_levels, K


#%% saturation metrics across all networks
def consecutive_kappa_distance(net, dt, timings):
    """
    Distance the end-of-delay state moves between neighbouring stimulus values along KLEVELS:
    ||K[i+1] - K[i]|| for each step. Large steps far from the trained range mean the memory
    keeps resolving stimulus values out there; steps that shrink to zero mean it saturates.
    """
    K = end_of_delay_kappa(net, list(KLEVELS), dt, timings)     # (L, R)
    return np.linalg.norm(np.diff(K, axis=0), axis=1)          # (L-1,)


def kappa_metrics(d):
    """
    Summarise one network's step profile `d` (from consecutive_kappa_distance):
      sat_ratio_pos / sat_ratio_neg : far-field step size (|s| >= 3) relative to in-range,
                                      per stimulus sign (1 keeps resolving, 0 saturates).
      interior_frac                 : fraction of all movement that happens inside the
                                      trained range (0.2 if uniform, 1 if fully saturated).
    """
    tr = d[TRAINED_SEL].mean()
    sat_pos = d[POSB & FAR_SEL].mean() / tr
    sat_neg = d[NEGB & FAR_SEL].mean() / tr
    interior = d[TRAINED_SEL].sum() / (d.sum() + 1e-12)
    return sat_pos, sat_neg, interior


def compute_saturation_metrics(met, dt, timings, verbose=True):
    """
    Fill sat_ratio_pos / sat_ratio_neg / interior_frac into the metrics table `met` by
    computing the step profile for every network listed in grid_results.csv. Returns `met`.
    """
    gr = pd.read_csv(os.path.join(GRID_DIR, "grid_results.csv"))
    sp, sn, ifr = {}, {}, {}
    for k, (_, r) in enumerate(gr.iterrows(), 1):
        net, *_ = tc.load_net(tc.ckpt_path(r.nl, int(r["rank"]), int(r.seed)))
        a, b, c = kappa_metrics(consecutive_kappa_distance(net, dt, timings))
        key = (r.nl, int(r["rank"]), int(r.seed)); sp[key], sn[key], ifr[key] = a, b, c
        if verbose and (k % 25 == 0 or k == len(gr)):
            print(f"  ...kappa {k}/{len(gr)}")
    keys = list(zip(met.nl, met["rank"], met.seed))
    met["sat_ratio_pos"] = [sp[q] for q in keys]
    met["sat_ratio_neg"] = [sn[q] for q in keys]
    met["interior_frac"] = [ifr[q] for q in keys]
    return met


def plot_saturation(met, save=True):
    """
    Saturation across all learned networks (Figure 2.4). Left: far-field resolution on the
    positive against the negative side, per network. Right: the saturation index (fraction of
    movement kept in-range) for tanh versus softplus, with the uniform (0.2) and fully
    saturated (1.0) references marked. `met` must carry sat_ratio_pos/neg, interior_frac and
    a boolean `learned` column. Saves fig_kappa_saturation.{pdf,png}.
    """
    NL_LABEL = {"tanh": "tanh", "softplus": "softplus"}
    colors   = {"tanh": "tab:blue", "softplus": "tab:orange"}
    os.makedirs(os.path.join(RESULTS, "figures", "overview"), exist_ok=True)
    with plt.rc_context({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12,
                         "legend.fontsize": 10, "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "figure.dpi": 120, "savefig.bbox": "tight"}):
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.0))

        # (a) directional far-field resolution: positive vs negative side
        axs = ax[0]
        for nl, g in met[met.learned].groupby("nl"):
            axs.scatter(g["sat_ratio_pos"], g["sat_ratio_neg"], s=42, alpha=0.75,
                        color=colors.get(nl, "gray"), edgecolor="w", linewidths=0.6,
                        label=f"{NL_LABEL.get(nl, nl)} (n={len(g)})")
        CAP = 3.0; lim = [-0.05, CAP]
        axs.plot(lim, lim, "0.6", lw=1, zorder=0)
        axs.axhline(1, color="0.8", ls=":", lw=1); axs.axvline(1, color="0.8", ls=":", lw=1)
        axs.set_xlim(lim); axs.set_ylim(lim); axs.set_aspect("equal", adjustable="box")
        _L = met[met.learned]
        n_off = int(((_L.sat_ratio_pos > CAP) | (_L.sat_ratio_neg > CAP)).sum())
        axs.set_xlabel("far-field resolution, positive side")
        axs.set_ylabel("far-field resolution, negative side")
        axs.set_title(fr"directional $\kappa$ resolution ($|s|\geq3$)   [{n_off} softplus off-axis]")
        axs.legend(loc="upper right", frameon=False)
        axs.spines[["top", "right"]].set_visible(False)

        # (b) saturation index: one scalar per network, tanh vs softplus
        axL = ax[1]; rng = np.random.default_rng(0)
        for xi, nl in enumerate(["tanh", "softplus"]):
            v = met[(met.nl == nl) & met.learned]["interior_frac"].values
            axL.scatter(xi + rng.uniform(-0.09, 0.09, len(v)), v, s=32, alpha=0.6,
                        color=colors[nl], edgecolor="w", linewidths=0.4, zorder=3, label=f"{nl} (n={len(v)})")
            med, mu, sdv = np.median(v), v.mean(), v.std()
            axL.hlines(med, xi - 0.22, xi + 0.22, color="k", lw=2.4, zorder=4)
            _cand = np.linspace(0.14, 0.90, 39)
            _by = float(_cand[int(np.argmax([min(np.abs(cy - v)) for cy in _cand]))])
            axL.text(xi, _by, f"median {med:.2f}\nmean {mu:.2f} $\\pm$ {sdv:.2f}", va="center", ha="center",
                     fontsize=8, color=colors[nl],
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=colors[nl], alpha=0.9), zorder=6)
        axL.axhline(UNIFORM, color="0.5", ls="--", lw=1)
        axL.text(1.5, UNIFORM + 0.02, "uniform (no saturation)", fontsize=8, color="0.4", ha="right")
        axL.axhline(1.0, color="0.7", ls=":", lw=1)
        axL.text(1.5, 0.985, "fully saturated", fontsize=8, color="0.5", ha="right", va="top")
        axL.set_xticks([0, 1]); axL.set_xticklabels(["tanh", "softplus"]); axL.set_xlim(-0.5, 1.5)
        axL.set_ylim(0, 1.05); axL.set_ylabel(r"$\kappa$-saturation index")
        axL.set_title(r"fraction of $\kappa$-movement kept in-range")
        axL.spines[["top", "right"]].set_visible(False)

        for a, lab in [(axs, "(a)"), (axL, "(b)")]:
            a.text(-0.10, 1.12, lab, transform=a.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(RESULTS, "figures", "overview", f"fig_kappa_saturation.{ext}"), dpi=200)
    print("saved: figures/overview/fig_kappa_saturation.{pdf,png}")
    return fig
