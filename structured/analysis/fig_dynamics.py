"""
fig_dynamics.py — example solutions of rank-2 networks, shown in the latent plane.

These figures show how a network solves the task, by following its latent trajectory over
the reduced flow field epoch by epoch. The flow field is the velocity of the latent state
for the fixed input of each epoch; its fixed points (stable points, saddles, spirals) and
the readout decision boundary organise where the state goes.

  * one matching trial      -> plot_example_solution (Figure 2.2)
  * a same vs. different pair -> plot_same_vs_different (Figure 2.6)
  * decision-time endpoints   -> plot_pair_endpoints_figure (Figure 2.7)

Built on dynamics_plots (flow field, readout boundary, endpoint scatter), dynamics (fixed
points) and thesis_common (trial trajectories).
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle
from matplotlib.collections import QuadMesh

from . import dynamics as dyn
from . import dynamics_plots as dp
from . import thesis_common as tc
from .thesis_common import RESULTS


#%% the 5-epoch latent trajectory over the flow field
def plot_trial_epochs(net, s1, s2, dt, timings, plane=(0, 1),
                      xlim=(-3, 3), ylim=(-3, 3), res=32, grid_points=5,
                      noise_std_h=0.0, axes=None):
    """
    One panel per trial epoch (fixation, stim1, delay, stim2, decision): the reduced flow
    field for that epoch's input, with the latent trajectory of the current epoch drawn solid
    and the path so far dashed. Fixed points are computed once per distinct input drive.
    Returns (axes, kappa).
    """
    kappa, ep, drives = tc.trial_kappa_trajectory(net, s1, s2, dt, timings, noise_std_h)
    order = ["fixation", "stim1", "delay", "stim2", "decision"]
    spans = {"fixation": (0, ep["fix_d"]), "stim1": ep["stim1"], "delay": ep["delay"],
             "stim2": ep["stim2"], "decision": ep["decision"]}
    i, j = plane

    uniq_fps = {}
    fps_by_epoch = {}
    for name in order:
        key = np.round(drives[name], 6).tobytes()
        if key not in uniq_fps:
            uniq_fps[key] = dyn.find_fixed_points(net, I=drives[name], grid_points=grid_points)
        fps_by_epoch[name] = uniq_fps[key]

    if axes is None:
        fig, axes = plt.subplots(1, len(order), figsize=(4.0 * len(order), 4.0), squeeze=False)
        axes = axes[0]
    for ax, name in zip(axes, order):
        dp.plot_field(net, plane=plane, I=drives[name], xlim=xlim, ylim=ylim, res=res,
                      ax=ax, fps=fps_by_epoch[name], add_fixed_points=True,
                      title=f"{name}  (s1={s1}, s2={s2})")
        a, b = spans[name]
        ax.plot(kappa[:b, i], kappa[:b, j], color="red", ls="--", lw=1.5, alpha=0.5, zorder=4)  # prior
        ax.plot(kappa[a:b, i], kappa[a:b, j], color="red", lw=3, zorder=5)                       # current
        ax.scatter(kappa[a, i], kappa[a, j], c="red", s=40, marker="o", zorder=6)
        ax.scatter(kappa[b - 1, i], kappa[b - 1, j], c="yellow", edgecolor="k", s=70, marker="*", zorder=6)
    return axes, kappa


#%% Figure 2.2 — one matching trial of an example network
def plot_example_solution(net, nl, seed, dt, timings, level=1.5, view=(-1.2, 1.2),
                          res=40, save=True):
    """
    Figure 2.2: a rank-2 network on a matching trial (x1 = x2 = `level`), across the five
    epochs, with the decision panel shaded into the "same" and "different" half-planes and a
    full legend in the sixth slot. Saves fig_example_rank2_trial.{pdf,png}.
    """
    order = ["fixation", "stim1", "delay", "stim2", "decision"]
    val = tc.trial_decision(net, level, level, dt, timings)
    print(f"{nl} rank-2 seed {seed} | matching trial x1=x2={level} | "
          f"readout = {val:+.3f} -> {'SAME' if val > 0 else 'DIFFERENT'} (truth SAME)")

    fig, axg = plt.subplots(2, 3, figsize=(12.5, 8))
    axf = axg.ravel()
    plot_trial_epochs(net, level, level, dt, timings, plane=(0, 1),
                      xlim=view, ylim=view, res=res, grid_points=5, axes=axf[:5])
    for k, nm in enumerate(order):
        axf[k].set_title(nm, fontsize=11)
    dp.plot_readout_boundary(net, axf[4], xlim=view, ylim=view,
                             shade_alpha=0.4, region_labels=True, label=False)

    ax6 = axf[5]; ax6.axis("off")
    mp  = next(c for c in axf[0].collections if isinstance(c, QuadMesh))
    cax = ax6.inset_axes([0.12, 0.08, 0.76, 0.05])
    cb  = fig.colorbar(mp, cax=cax, orientation="horizontal"); cb.set_label(r"flow speed $\|\dot\kappa\|$", fontsize=9)
    handles = [
        Line2D([0], [0], color="magenta", lw=2.5, label="decision boundary (readout = 0)"),
        Patch(facecolor="tab:green", alpha=0.4, label="same  (output > 0)"),
        Patch(facecolor="tab:blue",  alpha=0.4, label="different  (output < 0)"),
        Line2D([0], [0], color="red", lw=3, label=r"$\kappa$ trajectory (current epoch)"),
        Line2D([0], [0], color="red", lw=1.5, ls="--", alpha=0.6, label="prior epochs"),
        Line2D([0], [0], marker="*", color="yellow", mec="k", lw=0, ms=12, label="trial end"),
        Line2D([0], [0], marker="o", mfc="white", mec="k", lw=0, ms=9, label="stable fixed point"),
        Line2D([0], [0], marker="*", mfc="black", mec="k", lw=0, ms=15, label="fixed point (spiral source)"),
        Line2D([0], [0], marker="o", mfc="0.5",   mec="k", lw=0, ms=9, label="saddle"),
    ]
    ax6.legend(handles=handles, loc="upper center", fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.95))

    fig.suptitle(f"Example rank-2 solution ({nl} s{seed}) — SAME trial (s = {level})", y=0.995, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    if save:
        os.makedirs(os.path.join(RESULTS, "figures", "overview"), exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(RESULTS, "figures", "overview", f"fig_example_rank2_trial.{ext}"),
                        dpi=200, bbox_inches="tight")
    print("saved: figures/overview/fig_example_rank2_trial.{pdf,png}")
    return fig


#%% Figure 2.6 — a same trial and a different trial side by side
def plot_same_vs_different(net, nl, rank, seed, dt, timings, xa=-2.0, xb2=-1.5,
                           delay=2000, res=40, save=True):
    """
    Figure 2.6: a same trial (x1 = x2 = xa) and a different trial (x1 = xa, x2 = xb2) that
    share their fixation, first-stimulus and delay epochs, then split from the second stimulus
    on. Top row: the shared epochs; bottom row: the two second stimuli and the decision, with
    the readout boundary. Saves fig_same_vs_diff_{nl}_r{rank}_s{seed}.png.
    """
    C_SAME, C_DIFF = "crimson", "darkviolet"
    tmg = dict(timings); tmg["delay_duration_max"] = delay        # fixed delay

    k_same, ep, dr_same = tc.trial_kappa_trajectory(net, xa, xa,  dt, tmg)
    k_diff, _,  dr_diff = tc.trial_kappa_trajectory(net, xa, xb2, dt, tmg)
    i, j = 0, 1
    s2b, s2e = ep["stim2"]; d0, d1 = ep["decision"]

    fp0   = dyn.find_fixed_points(net, I=dr_same["fixation"], grid_points=5)   # I = 0
    fp_sa = dyn.find_fixed_points(net, I=dr_same["stim2"],    grid_points=5)   # I = xa
    fp_di = dyn.find_fixed_points(net, I=dr_diff["stim2"],    grid_points=5)   # I = xb2

    _allk = np.vstack([k_same, k_diff])
    def _lim(v, f=0.15):
        lo, hi = float(v.min()), float(v.max()); m = (hi - lo) * f + 0.05; return (lo - m, hi + m)
    VX, VY = _lim(_allk[:, i]), _lim(_allk[:, j])

    for tag, s2, k in [("same", xa, k_same), ("different", xb2, k_diff)]:
        z = tc.trial_decision(net, xa, s2, dt, tmg)
        print(f"{tag:<9} (x1={xa}, x2={s2}): z={z:+.3f} -> {'SAME' if z>0 else 'DIFFERENT'}")

    def _seg(ax, k, a, b, color, prior=None):
        if prior:
            ax.plot(k[:a, i], k[:a, j], color=prior, ls="--", lw=2.0, alpha=0.8, zorder=4)
        ax.plot(k[a:b, i], k[a:b, j], color=color, lw=3, zorder=5)
        ax.scatter(k[a, i],   k[a, j],   c="red",    s=38, marker="o", zorder=6)
        ax.scatter(k[b-1, i], k[b-1, j], c="yellow", edgecolor="k", s=72, marker="*", zorder=6)

    with plt.rc_context({"font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "figure.dpi": 120, "savefig.bbox": "tight"}):
        fig, ax = plt.subplots(2, 3, figsize=(13.5, 8.6)); A = ax.ravel(); NEU = "white"
        dp.plot_field(net, I=dr_same["fixation"], xlim=VX, ylim=VY, res=res, ax=A[0], fps=fp0,  title=None); _seg(A[0], k_same, 0, ep["fix_d"], NEU)
        dp.plot_field(net, I=dr_same["stim2"],    xlim=VX, ylim=VY, res=res, ax=A[1], fps=fp_sa, title=None); _seg(A[1], k_same, ep["stim1"][0], ep["stim1"][1], NEU, prior="white")
        dp.plot_field(net, I=dr_same["fixation"], xlim=VX, ylim=VY, res=res, ax=A[2], fps=fp0,  title=None); _seg(A[2], k_same, ep["delay"][0], ep["delay"][1], NEU, prior="white")
        dp.plot_field(net, I=dr_same["stim2"], xlim=VX, ylim=VY, res=res, ax=A[3], fps=fp_sa, title=None); _seg(A[3], k_same, s2b, s2e, C_SAME, prior="white")
        dp.plot_field(net, I=dr_diff["stim2"], xlim=VX, ylim=VY, res=res, ax=A[4], fps=fp_di, title=None); _seg(A[4], k_diff, s2b, s2e, C_DIFF, prior="white")
        dp.plot_field(net, I=dr_same["decision"], xlim=VX, ylim=VY, res=res, ax=A[5], fps=fp0, title=None)
        dp.plot_readout_boundary(net, A[5], xlim=VX, ylim=VY, label=False, shade_alpha=0.5)
        A[5].plot(k_same[:d0, i], k_same[:d0, j], color="white", ls="--", lw=2.0, alpha=0.8, zorder=7)
        A[5].plot(k_diff[:d0, i], k_diff[:d0, j], color="white", ls="--", lw=2.0, alpha=0.8, zorder=7)
        _seg(A[5], k_same, d0, d1, C_SAME); _seg(A[5], k_diff, d0, d1, C_DIFF)

        for a in A:
            a.set_xlim(*VX); a.set_ylim(*VY); a.set_title("")
            for _t in list(a.texts):
                if _t.get_text().strip().isdigit(): _t.remove()     # drop saddle-index labels
        for a in (A[3], A[4], A[5]): a.set_xlabel(r"$\kappa_1$")
        for a in (A[0], A[3]):       a.set_ylabel(r"$\kappa_2$")
        for a, lab in zip(A, "abcdef"):
            a.text(-0.08, 1.04, f"({lab})", transform=a.transAxes, fontsize=13, fontweight="bold", va="bottom")

        handles = [
            Line2D([0],[0], color=C_SAME, lw=3, label="same trial"),
            Line2D([0],[0], color=C_DIFF, lw=3, label="different trial"),
            Line2D([0],[0], color="0.5", ls="--", lw=2.0, label="prior epochs"),
            Line2D([0],[0], marker="o", color="red", lw=0, ms=7, label="start"),
            Line2D([0],[0], marker="*", color="yellow", mec="k", lw=0, ms=12, label="trial end"),
            Line2D([0],[0], marker="o", mfc="white", mec="k", lw=0, ms=9, label="stable fixed point"),
            Line2D([0],[0], marker="*", mfc="white", mec="k", lw=0, ms=14, label="spiral fixed point"),
            Line2D([0],[0], marker="o", mfc="0.5", mec="k", lw=0, ms=9, label="saddle"),
            Line2D([0],[0], color="magenta", lw=2.5, label="decision boundary"),
            Patch(facecolor="tab:green", alpha=0.3, label="same side"),
            Patch(facecolor="tab:blue",  alpha=0.3, label="different side"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=[0, 0.06, 1, 1])
        save_path = os.path.join(RESULTS, "figures", "single_net", f"fig_same_vs_diff_{nl}_r{rank}_s{seed}.png")
        if save:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=300)
    print("saved:", os.path.relpath(save_path, RESULTS) if save else "(not saved)")
    return fig


#%% Figure 2.7 — decision-time endpoints grouped by stimulus difference
def plot_pair_endpoints_figure(net, levels, nl, rank, seed, dt, timings, save=True):
    """
    Figure 2.7: the decision-time latent state for every (x1, x2) pair, over the stimulus-free
    flow field and readout boundary, with the pairs that share the same |x1 - x2| circled and
    labelled. Also writes a table of the mean readout per difference cluster. Saves
    fig_pair_endpoints_{nl}_r{rank}_s{seed}.{pdf,png} and tab_pair_readout_{nl}_s{seed}.tex.
    """
    with plt.rc_context({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12, "legend.fontsize": 9,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "figure.dpi": 120, "savefig.bbox": "tight"}):
        fig, ax = plt.subplots(figsize=(6.2, 5.6))
        _, pts = dp.plot_pair_endpoints(net, levels, dt, timings, ax=ax)
        for _t in list(ax.texts):
            if _t.get_text().strip().isdigit(): _t.remove()     # drop saddle-index labels
        _grp = {}
        for (_a, _b), _xy in pts.items():
            _grp.setdefault(round(abs(_a - _b), 3), []).append(_xy)
        for _ds, _P in _grp.items():
            _P = np.array(_P); _c = _P.mean(0); _r = float(np.linalg.norm(_P - _c, axis=1).max()) + 0.12
            ax.add_patch(Circle(_c, _r, fill=False, ec="red", lw=2.4, zorder=4))
            ax.text(_c[0], _c[1] + _r + 0.06, fr"$\Delta x = {_ds:g}$", color="red",
                    fontsize=12, fontweight="bold", ha="center", va="bottom", zorder=6)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"$\kappa_1$"); ax.set_ylabel(r"$\kappa_2$")
        ax.set_title(f"Decision-time endpoints — {nl} rank {rank} (seed {seed})")
        fig.tight_layout()
        if save:
            os.makedirs(os.path.join(RESULTS, "figures", "single_net"), exist_ok=True)
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(RESULTS, "figures", "single_net",
                                         f"fig_pair_endpoints_{nl}_r{rank}_s{seed}.{ext}"), dpi=300)
    print(f"saved: figures/single_net/fig_pair_endpoints_{nl}_r{rank}_s{seed}.{{pdf,png}}  ({len(pts)} pairs)")

    _zr = {}
    for _s1 in levels:
        for _s2 in levels:
            _zr.setdefault(round(abs(_s1 - _s2), 3), []).append(tc.trial_decision(net, _s1, _s2, dt, timings))
    readout_tab = pd.DataFrame([
        {r"$\Delta x$": f"{_ds:g}", "n pairs": len(_v),
         "mean readout z": f"{np.mean(_v):+.3f} $\\pm$ {np.std(_v):.3f}",
         "decision": "same" if np.mean(_v) > 0 else "different"}
        for _ds, _v in sorted(_zr.items())]).set_index(r"$\Delta x$")
    print("\nMean decision-window readout z per Delta x cluster:\n")
    print(readout_tab.to_string())
    if save:
        _tex = readout_tab.to_latex(escape=False, column_format="lccc",
            caption=(f"Mean decision-window readout $z$ per difference cluster $\\Delta x=|x_1-x_2|$ "
                     f"({nl} rank {rank}, seed {seed}); $z>0 \\Rightarrow$ `same'. Averaged over the pairs "
                     f"in each cluster (mean $\\pm$ s.d.)."),
            label="tab:pair_readout")
        os.makedirs(os.path.join(RESULTS, "tables"), exist_ok=True)
        with open(os.path.join(RESULTS, "tables", f"tab_pair_readout_{nl}_s{seed}.tex"), "w") as f: f.write(_tex)
        print(f"\nsaved: tables/tab_pair_readout_{nl}_s{seed}.tex")
    return fig, readout_tab
