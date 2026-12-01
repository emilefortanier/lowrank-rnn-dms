"""
shape_extrapolation.py — how sameness and difference-resolution hold up far from training.

Even a network that keeps the right sign of the decision far outside the trained range may
lose precision: it may still call a repeated stimulus "same", yet no longer resolve small
differences between large stimuli. This module measures both.

  * per-network confusion maps -> plot_confusion_examples: same/different accuracy for every
    (x1, x2) pair swept far out, at the long delay in the noisy regime (Figure 2.8).
  * population behaviour         -> collect_sameness_resolution + plot_sameness_resolution:
    the fraction of networks still detecting sameness as |x| grows, and the smallest
    resolvable difference w(m) as a function of stimulus magnitude m (Figure 2.9).

Built on thesis_common (trial builders, loaders).
"""
import os

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from structured import config as cfg
from . import thesis_common as tc
from .thesis_common import RESULTS, GRID_DIR


#%% per-pair accuracy (confusion maps)
@torch.no_grad()
def pairwise_accuracy(net, levels, dt, timings, n_trials_per_pair=20,
                      noise_std_h=None, noise_std_x=0.0, device=None, seed=0):
    """
    Same/different accuracy for every ordered (x1, x2) pair from `levels`, averaged over
    `n_trials_per_pair` trials (hidden noise makes a single trial unreliable). Labels use
    exact match: same iff x1 == x2. Pass `noise_std_h` to score the noisy operating regime.
    Returns (accuracy_matrix, levels).
    """
    device = next(net.parameters()).device if device is None else device
    levels = list(levels)
    L = len(levels)
    was_training = net.training
    old_noise = getattr(net, "noise_std_h", 0.0)
    net.eval()
    if noise_std_h is not None:
        net.noise_std_h = noise_std_h
    g = torch.Generator().manual_seed(seed)

    mat = np.zeros((L, L))
    for i, s1 in enumerate(levels):
        for j, s2 in enumerate(levels):
            x1, ep = tc.full_trial_input(s1, s2, dt, timings)       # (1, T, 1) clean input
            x = x1.repeat(n_trials_per_pair, 1, 1)                   # (B, T, 1)
            if noise_std_x:
                x = x + noise_std_x * torch.randn(x.shape, generator=g)
            out = net(x.to(device))                                 # (B, T, 1)
            d0, d1 = ep["decision"]
            dec = out[:, d0:d1, 0].mean(dim=1)                      # (B,) signed readout
            correct = (dec > 0) == (s1 == s2)                       # readout > 0 means "same"
            mat[i, j] = correct.float().mean().item()
    net.noise_std_h = old_noise
    if was_training:
        net.train()
    return mat, levels


def _sign_branch(s1, s2):
    if s1 < 0 and s2 < 0:
        return "both-neg"
    if s1 > 0 and s2 > 0:
        return "both-pos"
    return "crosses-zero"


def plot_pairwise_accuracy(net, levels, dt, timings, n_trials_per_pair=20,
                           noise_std_h=None, noise_std_x=0.0, annotate=None, ax=None,
                           device=None, seed=0, colorbar=True):
    """
    Heatmap of pairwise accuracy: x1 (rows) against x2 (columns), colour = accuracy in [0, 1],
    with the diagonal (the matching pairs) outlined in red. Also prints accuracy grouped by
    |x1 - x2| and by sign branch. Returns (ax, matrix, levels, summaries).
    """
    mat, levels = pairwise_accuracy(net, levels, dt, timings, n_trials_per_pair,
                                    noise_std_h, noise_std_x, device, seed)
    L = len(levels)
    if annotate is None:
        annotate = L <= 12

    if ax is None:
        fig, ax = plt.subplots(figsize=(0.55 * L + 2.5, 0.55 * L + 2.5))
    im = ax.imshow(mat, origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(L)); ax.set_xticklabels([f"{s:g}" for s in levels], rotation=90)
    ax.set_yticks(range(L)); ax.set_yticklabels([f"{s:g}" for s in levels])
    ax.set_xlabel("s2"); ax.set_ylabel("s1")
    ax.set_title("pairwise accuracy (diagonal = 'same' trials)")
    for k in range(L):                                              # outline the diagonal
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, edgecolor="red", lw=1.5))
    if annotate:
        for i in range(L):
            for j in range(L):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        color="white" if mat[i, j] < 0.5 else "black", fontsize=7)
    if colorbar:
        plt.colorbar(im, ax=ax, shrink=0.8, label="accuracy")

    by_gap = {}
    for i, s1 in enumerate(levels):
        for j, s2 in enumerate(levels):
            by_gap.setdefault(round(abs(s1 - s2), 6), []).append(mat[i, j])
    gap_summary = {gap: float(np.mean(v)) for gap, v in sorted(by_gap.items())}

    by_branch = {"both-neg": [], "crosses-zero": [], "both-pos": []}
    for i, s1 in enumerate(levels):
        for j, s2 in enumerate(levels):
            by_branch[_sign_branch(s1, s2)].append(mat[i, j])
    branch_summary = {b: (float(np.mean(v)) if v else float("nan")) for b, v in by_branch.items()}

    print("accuracy by |s1 - s2|:")
    for gap, a in gap_summary.items():
        print(f"  gap {gap:>5g}: {a:.3f}")
    print("accuracy by sign branch:")
    for b, a in branch_summary.items():
        print(f"  {b:<13}: {a:.3f}")

    return ax, mat, levels, {"by_gap": gap_summary, "by_branch": branch_summary}


def plot_confusion_examples(net_lr, net_fr, dt, timings, lv_to=-20.0, step=-0.5,
                            n_trials_per_pair=30, save=True):
    """
    Side-by-side same/different accuracy maps for one low-rank and one full-rank network
    (Figure 2.8), swept over all pairs from 0 to `lv_to` at the long delay in the noisy
    regime. The matching diagonal stays correct at any magnitude; the band of distinct pairs
    wrongly called "same" widens with magnitude. Saves fig_confusion_examples.{pdf,png}.
    """
    LV = np.round(np.arange(0.0, lv_to + step, step), 2)

    def _thin(ax, lv):                                             # thin dense labels to every 5
        keep = [k for k, s in enumerate(lv) if float(s) % 5 == 0]
        ax.set_xticks(keep); ax.set_xticklabels([f"{lv[k]:g}" for k in keep], rotation=0)
        ax.set_yticks(keep); ax.set_yticklabels([f"{lv[k]:g}" for k in keep])
        ax.set_xlabel(r"$x_2$"); ax.set_ylabel(r"$x_1$")

    with plt.rc_context({"font.size": 11, "figure.dpi": 120, "savefig.bbox": "tight"}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
        ax0, m0, lv, _ = plot_pairwise_accuracy(net_lr, LV, dt, timings, n_trials_per_pair=n_trials_per_pair,
                                                noise_std_h=cfg.noise_std_h, seed=0, ax=axes[0], colorbar=False)
        _thin(ax0, lv); ax0.set_title("(a) low-rank (rank 3, seed 1)", fontsize=11)
        ax1, m1, lv, _ = plot_pairwise_accuracy(net_fr, LV, dt, timings, n_trials_per_pair=n_trials_per_pair,
                                                noise_std_h=cfg.noise_std_h, seed=0, ax=axes[1], colorbar=False)
        _thin(ax1, lv); ax1.set_title("(b) full-rank (seed 21)", fontsize=11)
        cb = fig.colorbar(axes[1].images[0], ax=list(axes), shrink=0.85, fraction=0.046, pad=0.04)
        cb.set_label("accuracy")
        fig.suptitle("Same/different accuracy (2000 ms, noisy) -- softplus, negative extrapolating side",
                     y=0.98, fontsize=12)
        outdir = os.path.join(RESULTS, "figures", "single_net"); os.makedirs(outdir, exist_ok=True)
        if save:
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(outdir, f"fig_confusion_examples.{ext}"), dpi=200)
    print(f"diagonal (same) acc:  low-rank={np.diag(m0).mean():.3f}  full-rank={np.diag(m1).mean():.3f}")
    print("saved: figures/single_net/fig_confusion_examples.{pdf,png}")
    return fig, m0, m1


#%% sameness and resolution across the population
SAME_X = np.round(np.concatenate([np.arange(0.5, 2.01, 0.5), np.arange(3, 101, 2.0)]), 2)
MS     = np.array([10, 20, 40, 60, 80, 120, 160, 200])


@torch.no_grad()
def sameness_readout(net, mags, sign, dt, timings):
    """Decision readout for repeated-stimulus pairs (x, x) at each magnitude in `mags`; z > 0 means 'same'."""
    b, ep0 = [], None
    for mv in mags:
        xi, ep0 = tc.full_trial_input(float(sign * mv), float(sign * mv), dt, timings); b.append(xi[0])
    out = net(torch.stack(b)); d0, d1 = ep0["decision"]
    return out[:, d0:d1, 0].mean(1).cpu().numpy()


@torch.no_grad()
def resolution_width(net, x1, dt, timings):
    """
    Smallest difference the network still resolves at first stimulus x1: hold x1 fixed, sweep
    the second stimulus x2 = x1 + a, and find the offset at which the readout flips from "same"
    to "different" on each side; return the mean of the two. NaN if (x1, x1) is not called "same".
    """
    half = 0.35 * abs(x1) + 4.0                        # offset sweep widens with magnitude
    A = np.linspace(-half, half, 161); i0 = 80         # A[i0] = 0 is the (x1, x1) matching pair
    b, ep0 = [], None
    for a in A:
        xi, ep0 = tc.full_trial_input(float(x1), float(x1 + a), dt, timings); b.append(xi[0])
    out = net(torch.stack(b)); d0, d1 = ep0["decision"]
    z = out[:, d0:d1, 0].mean(1).cpu().numpy()
    if z[i0] <= 0:
        return np.nan
    up = np.where(z[i0:] < 0)[0]; dn = np.where(z[:i0 + 1][::-1] < 0)[0]   # first flip to "different" each side
    w_pos = A[i0 + up[0]] if len(up) else half
    w_neg = -A[i0 - dn[0]] if len(dn) else half
    return 0.5 * (w_pos + w_neg)


def collect_sameness_resolution(dt, timings, verbose=True):
    """
    Run the population analysis for Figure 2.9. Over the softplus extrapolators (low-rank
    rank 2 and 3, and full-rank), collect the sameness readout across magnitudes, and for the
    full-rank networks that keep sameness to |x| = 100, the resolution width w(m).
    Returns (groups, Wres, frac).
    """
    met = pd.read_csv(os.path.join(RESULTS, "thesis_metrics.csv"))
    fm  = pd.read_csv(os.path.join(RESULTS, "fullrank_metrics.csv"))

    groups = {}
    for rank in (2, 3):
        sel = met[(met.nl == "softplus") & (met["rank"] == rank) & (met.train_ea >= 0.8)
                  & (met[["pos_extrap_ea", "neg_extrap_ea"]].max(axis=1) > 0.8)]
        zs = []
        for _, r in sel.iterrows():
            sgn = -1 if r.neg_extrap_ea >= r.pos_extrap_ea else 1
            net, *_ = tc.load_net(tc.ckpt_path("softplus", rank, int(r.seed)))
            zs.append(sameness_readout(net, SAME_X, sgn, dt, timings))
        groups[f"low-rank r{rank}"] = np.array(zs)

    fs = fm[fm.nl == "softplus"].copy(); fs["best"] = fs[["fr_pos_extrap", "fr_neg_extrap"]].max(axis=1)
    sel = fs[(fs.fr_train_new >= 0.8) & (fs.best > 0.8)]
    fr_same, Wres = [], []
    for _, r in sel.iterrows():
        sgn = -1 if r.fr_neg_extrap >= r.fr_pos_extrap else 1
        net, _c = tc.load_fullrank("softplus", int(r.seed), 0.001)
        z = sameness_readout(net, SAME_X, sgn, dt, timings); fr_same.append(z)
        if z[-1] > 0:
            Wres.append([resolution_width(net, sgn * m, dt, timings) for m in MS])
    fr_same = np.array(fr_same); Wres = np.array(Wres); frac = Wres / MS
    groups["full-rank"] = fr_same
    if verbose:
        print(f"full-rank: {len(fr_same)} extrapolators, {len(Wres)} keep sameness to x=100 | "
              f"relative resolution w/m median={np.nanmedian(frac):.3f}  (trained-edge 0.25)")
    return groups, Wres, frac


def plot_sameness_resolution(groups, Wres, frac, save=True):
    """
    Three panels (Figure 2.9): (a) fraction of networks still detecting sameness as |x| grows,
    (b) the resolvable difference w(m) against stimulus magnitude m, and (c) the relative
    resolution w(m)/m. Saves fig_sameness_resolution.{pdf,png}.
    """
    CRES = "tab:green"
    COL = {"full-rank": "tab:green", "low-rank r2": "tab:orange", "low-rank r3": "tab:red"}
    with plt.rc_context({"font.size": 11, "axes.labelsize": 12, "figure.dpi": 120, "savefig.bbox": "tight"}):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        for k, v in groups.items():
            ax[0].plot(SAME_X, (v > 0).mean(0), lw=2, color=COL[k], label=f"{k} (n={len(v)})")
        ax[0].axhline(1, color="0.7", ls=":", lw=1); ax[0].set_ylim(-0.03, 1.05)
        ax[0].set_xlabel(r"same-pair value $|x|$"); ax[0].set_ylabel(r'fraction detecting "same" ($z>0$)')
        ax[0].set_title("(a) sameness detection rate"); ax[0].legend(fontsize=8)
        for row in Wres: ax[1].loglog(MS, row, "-", color=CRES, lw=0.7, alpha=0.3)
        ax[1].loglog(MS, np.nanmedian(Wres, 0), "o-", color=CRES, lw=2.4, label=f"median (n={len(Wres)})")
        ax[1].loglog(MS, 0.12 * MS, "k--", lw=1, alpha=0.7, label=r"proportional ($\propto m$)")
        ax[1].set_xlabel(r"stimulus magnitude $m$"); ax[1].set_ylabel(r"resolvable difference $w(m)$")
        ax[1].set_title("(b) resolution"); ax[1].legend(fontsize=8)
        for row in frac: ax[2].semilogx(MS, row, "-", color=CRES, lw=0.7, alpha=0.3)
        ax[2].semilogx(MS, np.nanmedian(frac, 0), "o-", color=CRES, lw=2.4, label="median")
        ax[2].axhline(0.25, color="k", ls="--", lw=1, label=r"trained edge ($0.5/2$ at $|x|=2$)")
        ax[2].set_ylim(0, 0.32); ax[2].set_xlabel(r"stimulus magnitude $m$")
        ax[2].set_ylabel(r"relative resolution $w(m)/m$"); ax[2].set_title("(c) relative resolution")
        ax[2].legend(fontsize=8)
        for a in ax: a.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Sameness detection and difference resolution on the extrapolating side (full-rank softplus)", y=1.02)
        fig.tight_layout()
        os.makedirs(os.path.join(RESULTS, "figures", "overview"), exist_ok=True)
        if save:
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(RESULTS, "figures", "overview", f"fig_sameness_resolution.{ext}"), dpi=200)
    print("saved: figures/overview/fig_sameness_resolution.{pdf,png}")
    return fig
