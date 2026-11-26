"""
Thesis figure/analysis helpers (rank-3 PCA track).

These are the bodies of the big notebook cells, moved out of the .ipynb so each
notebook cell becomes a short call. Keeping the heavy code here (imported once)
instead of inline keeps PyCharm's notebook editor light -- the per-cell static
analysis / JCEF rendering that was causing scroll lag has almost nothing to chew on.

Paths (RESULTS, GRID_DIR) are resolved relative to this file, so the functions work
regardless of the notebook's working directory. dt / timings come from config.

Public API:
    load_net(path)                       -> (net, ck, nl, rank, seed)
    eval_accuracy(net, levels, ...)      -> float
    trial_pca_figure(nl, rank, seed, ...)        rank-3 same-vs-different trial (top-2 PCA)
    pair_endpoints_pca_figure(nl, rank, seed, ...) decision-time endpoints (top-2 PCA)
    eta2_signed_abs_table(select, ...)   -> DataFrame  (signed vs abs x stim2 vs decision)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import torch

from structured import config as cfg
from structured import data as data
from shared import losses as losses
from shared.models import LowRankRNN, ContinuousRNN
import structured.analysis.dynamics as dyn
import structured.analysis.dynamics_plots as dp
import structured.analysis.structured_analysis as sa

# --- paths (relative to this file: structured/analysis/thesis_figs.py) -------
_HERE       = os.path.dirname(os.path.abspath(__file__))        # structured/analysis
_STRUCTURED = os.path.dirname(_HERE)                             # structured
RESULTS  = os.path.join(_STRUCTURED, "results")
GRID_DIR = os.path.join(_STRUCTURED, "trained models", "grid_closing")
FIGS     = os.path.join(RESULTS, "figures", "single_net")   # per-seed figures from this module
TABLES   = os.path.join(RESULTS, "tables")                  # .tex / .csv table outputs

_FRLR = {"tanh": "5e-05", "softplus": "0.001"}                  # fullrank-lr tag in checkpoint names

# train + interpolation (in-range) + extrapolation magnitudes out to |s|=6, for the broader-range eta^2.
# Applied with each net's own sign (neg/pos) via `levels_mags=` -> only the extrapolating side is used.
FULL_RANGE_MAGS = (sorted(set(abs(x) for x in cfg.stimulus_levels) |
                          set(abs(x) for x in cfg.heldout_levels))
                   + [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])


# =====================================================================
# loaders / scorers
# =====================================================================
def load_net(path):
    """Load a low-rank checkpoint -> (net, ck, nl, rank, seed). eval() mode, cpu."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    input_size, hidden_size = sd["W_in"].shape[0], sd["W_in"].shape[1]
    rank = sd["m"].shape[1]
    nl   = ck.get("nonlinearity", "tanh")
    net = LowRankRNN(input_size, hidden_size, 1, rank, alpha=cfg.alpha, nonlinearity=nl)
    net.load_state_dict(sd); net.eval()
    return net, ck, nl, rank, ck.get("seed", None)


def ckpt_path(nl, rank, seed):
    return os.path.join(GRID_DIR, f"{nl}_r{rank}_frlr{_FRLR[nl]}_lr3_s{seed}.pt")


@torch.no_grad()
def eval_accuracy(net, levels, dt=None, timings=None, same_fraction=0.5, batch_size=1500,
                  seed=123, noise_std_x=0.0, delay="random"):
    """Per-trial DMS accuracy (mean readout over decision window -> sign -> one vote/trial)."""
    dt = cfg.dT if dt is None else dt
    tmg = dict(cfg.timings if timings is None else timings)
    if delay == "max":
        tmg["delay_duration_min"] = tmg["delay_duration_max"]
    gg = torch.Generator(device="cpu"); gg.manual_seed(seed)
    net.eval()
    x, y, mask, _, _ = data.sample_batch_dms_structured(
        batch_size=batch_size, levels=list(levels), dt=dt, **tmg,
        same_fraction=same_fraction, generator=gg, device="cpu", noise_std_x=noise_std_x)
    out = net(x)
    return losses.accuracy_dms(out, y, mask).item()


# =====================================================================
# Figure 1 -- same-vs-different trial in a shared top-2 PCA frame (rank 3)
# =====================================================================
def trial_pca_figure(nl="softplus", rank=3, seed=1, xa=-1.5, xb2=-2.0, delay=2000,
                     basis_levels=None, save=True, show=True):
    """(a)-(c) shared fixation/stim1/delay, (d)-(e) stim2 same|different, (f) decision."""
    dt = cfg.dT
    C_SAME, C_DIFF, C_SHARED = "crimson", "darkviolet", "black"
    save_path = os.path.join(FIGS, f"fig_same_vs_diff_pca_{nl}_r{rank}_s{seed}.png")

    net, ck, nl, rk, _ = load_net(ckpt_path(nl, rank, seed))
    tmg = dict(cfg.timings); tmg["delay_duration_max"] = delay
    levels_basis = list(ck.get("train_levels")) if basis_levels is None else list(basis_levels)

    _pca = dp.latent_pca(net, levels_basis, dt, tmg, mode="pairs", epoch="all", k=2)
    pcs, mean, vr, M = _pca["pcs"], _pca["mean"], _pca["var_ratio"], _pca["M"]
    print(f"rank {rk} ({nl}) seed {seed} | PCA frame from {len(levels_basis)} levels | "
          f"top-2 PCs explain {100*(vr[0]+vr[1]):.0f}% of variance (PC1 {100*vr[0]:.0f}%, PC2 {100*vr[1]:.0f}%)")

    dev = next(net.parameters()).device
    def _traj(s1, s2):
        x, ep = sa.full_trial_input(s1, s2, dt, tmg)
        with torch.no_grad():
            o, tr = net(x.to(dev), return_dynamics=True)
        Z = (tr[0].cpu().numpy() - mean) @ pcs
        z = float(o[0, ep["decision"][0]:ep["decision"][1], 0].mean())
        return Z, ep, z

    Z_same, ep, z_same = _traj(xa, xa)
    Z_diff, _,  z_diff = _traj(xa, xb2)
    s2b, s2e = ep["stim2"]; d0, d1 = ep["decision"]

    _, _, dr_same = sa.trial_kappa_trajectory(net, xa, xa,  dt, tmg)
    _, _, dr_diff = sa.trial_kappa_trajectory(net, xa, xb2, dt, tmg)

    def _fps_xy(I):
        fps = dyn.find_fixed_points(net, I=I, grid_points=4)
        return [(((M @ fp.kappa - mean) @ pcs), fp) for fp in fps]
    fp0   = _fps_xy(dr_same["fixation"])
    fp_sa = _fps_xy(dr_same["stim2"])
    fp_di = _fps_xy(dr_diff["stim2"])

    _allZ = np.vstack([Z_same, Z_diff])
    def _lim(v, f=0.15):
        lo, hi = float(v.min()), float(v.max()); m = (hi - lo) * f + 0.05; return (lo - m, hi + m)
    VX, VY = _lim(_allZ[:, 0]), _lim(_allZ[:, 1])

    for tag, s2, z in [("same", xa, z_same), ("different", xb2, z_diff)]:
        print(f"{tag:<9} (x1={xa}, x2={s2}): z={z:+.3f} -> {'SAME' if z>0 else 'DIFFERENT'}")

    _kbase = getattr(dp, "_kind_base", lambda s: str(s).split("-")[0].split()[0])
    def _fp_scatter(ax, fp_xy):
        for z, fp in fp_xy:
            face = {"stable": "white", "source": "black"}.get(_kbase(fp.kind), "0.6")
            ax.scatter(z[0], z[1], marker="*" if fp.spiral else "o", s=150, facecolor=face,
                       edgecolor="k", linewidths=1.2, zorder=5, alpha=0.95)
    def _seg(ax, Z, a, b, color, prior=False):
        if prior:
            ax.plot(Z[:a, 0], Z[:a, 1], color="0.6", ls="--", lw=2.0, alpha=0.9, zorder=3)
        ax.plot(Z[a:b, 0], Z[a:b, 1], color=color, lw=3, zorder=5)
        ax.scatter(Z[a, 0],   Z[a, 1],   c="red",  s=38, marker="o", zorder=6)
        ax.scatter(Z[b-1, 0], Z[b-1, 1], c="gold", edgecolor="k", s=140, marker="*", zorder=7)

    with plt.rc_context({"font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "figure.dpi": 120, "savefig.bbox": "tight"}):
        fig, ax = plt.subplots(2, 3, figsize=(13.5, 8.6)); A = ax.ravel()
        panels = [
            (A[0], Z_same, (0, ep["fix_d"]), C_SHARED, False, fp0,   "fixation"),
            (A[1], Z_same, ep["stim1"],      C_SHARED, True,  fp_sa, "stim1"),
            (A[2], Z_same, ep["delay"],      C_SHARED, True,  fp0,   "delay"),
            (A[3], Z_same, (s2b, s2e),       C_SAME,   True,  fp_sa, "stim2 (same)"),
            (A[4], Z_diff, (s2b, s2e),       C_DIFF,   True,  fp_di, "stim2 (different)"),
        ]
        for a, Z, (p, q), col, pr, fps, ttl in panels:
            _fp_scatter(a, fps); _seg(a, Z, p, q, col, prior=pr); a.set_title(ttl, fontsize=10)
        A[5].set_xlim(*VX); A[5].set_ylim(*VY)
        dp.plot_readout_boundary_pca(net, A[5], pcs, mean, xlim=VX, ylim=VY, shade=True)
        A[5].plot(Z_same[:d0, 0], Z_same[:d0, 1], color="0.6", ls="--", lw=2.0, alpha=0.9, zorder=3)
        A[5].plot(Z_diff[:d0, 0], Z_diff[:d0, 1], color="0.6", ls="--", lw=2.0, alpha=0.9, zorder=3)
        _fp_scatter(A[5], fp0); _seg(A[5], Z_same, d0, d1, C_SAME); _seg(A[5], Z_diff, d0, d1, C_DIFF)
        A[5].set_title("decision", fontsize=10)

        for a in A:
            a.set_xlim(*VX); a.set_ylim(*VY)
            a.spines[["top", "right"]].set_visible(False)
        for a in (A[3], A[4], A[5]): a.set_xlabel(f"PC1 ({100*vr[0]:.0f}%)")
        for a in (A[0], A[3]):       a.set_ylabel(f"PC2 ({100*vr[1]:.0f}%)")
        for a, lab in zip(A, "abcdef"):
            a.text(-0.08, 1.06, f"({lab})", transform=a.transAxes, fontsize=13, fontweight="bold", va="bottom")

        handles = [
            Line2D([0],[0], color=C_SAME, lw=3, label="same trial"),
            Line2D([0],[0], color=C_DIFF, lw=3, label="different trial"),
            Line2D([0],[0], color=C_SHARED, lw=3, label="shared path"),
            Line2D([0],[0], color="0.6", ls="--", lw=2.0, label="prior epochs"),
            Line2D([0],[0], marker="o", color="red", lw=0, ms=7, label="start"),
            Line2D([0],[0], marker="*", color="gold", mec="k", lw=0, ms=12, label="trial end"),
            Line2D([0],[0], marker="o", mfc="white", mec="k", lw=0, ms=9, label="stable fixed point"),
            Line2D([0],[0], marker="*", mfc="white", mec="k", lw=0, ms=14, label="spiral fixed point"),
            Line2D([0],[0], marker="o", mfc="0.5", mec="k", lw=0, ms=9, label="saddle"),
            Line2D([0],[0], color="magenta", lw=2.5, label="decision boundary"),
            Patch(facecolor="tab:green", alpha=0.3, label="same side"),
            Patch(facecolor="tab:blue",  alpha=0.3, label="different side"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(f"Same vs different trial (top-2 PCA) — {nl} rank {rank} (seed {seed})", y=1.00)
        fig.tight_layout(rect=[0, 0.06, 1, 0.98])
        if save:
            os.makedirs(FIGS, exist_ok=True); fig.savefig(save_path, dpi=300)
        if show:
            plt.show()
    if save:
        print("saved:", save_path)
    return fig


# =====================================================================
# Figure 2 -- decision-time endpoints of all (s1,s2) pairs (top-2 PCA)
# =====================================================================
def pair_endpoints_pca_figure(nl="softplus", rank=3, seed=1, ep_levels=None, save=True, show=True):
    dt, timings = cfg.dT, cfg.timings
    if ep_levels is None:
        ep_levels = [-0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0]
    net, _, nl, rank, _ = load_net(ckpt_path(nl, rank, seed))
    dev = next(net.parameters()).device

    _epca = dp.latent_pca(net, ep_levels, dt, timings, mode="pairs", epoch="all", k=2)
    Ppcs, Pmean, Pvr = _epca["pcs"], _epca["mean"], _epca["var_ratio"]

    @torch.no_grad()
    def _endpoint_xy(s1, s2):
        x, ep = sa.full_trial_input(s1, s2, dt, timings)
        _, tr = net(x.to(dev), return_dynamics=True)
        d0, d1 = ep["decision"]
        h_dec = tr[0, d0:d1].cpu().numpy().mean(0)
        return (h_dec - Pmean) @ Ppcs

    pts = {(s1, s2): _endpoint_xy(s1, s2) for s1 in ep_levels for s2 in ep_levels}
    P   = np.array(list(pts.values()))
    D   = np.array([round(abs(a - b), 3) for (a, b) in pts])

    with plt.rc_context({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12, "legend.fontsize": 9,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "figure.dpi": 120, "savefig.bbox": "tight"}):
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        padx = (P[:,0].max() - P[:,0].min()) * 0.05 + 5
        pady = (P[:,1].max() - P[:,1].min()) * 0.12 + 5
        VX = (P[:,0].min() - padx, P[:,0].max() + padx); VY = (P[:,1].min() - pady, P[:,1].max() + pady)
        ax.set_xlim(*VX); ax.set_ylim(*VY)
        dp.plot_readout_boundary_pca(net, ax, Ppcs, Pmean, xlim=VX, ylim=VY, shade=True)
        sc = ax.scatter(P[:,0], P[:,1], c=D, cmap="viridis", s=85, edgecolor="w", linewidths=0.5, zorder=5)
        m0 = D == 0
        ax.scatter(P[m0,0], P[m0,1], facecolor="none", edgecolor="k", s=150, linewidths=1.6, zorder=6,
                   label=r"matching ($\Delta x=0$)")
        plt.colorbar(sc, ax=ax, label=r"$\Delta x = |x_1 - x_2|$")
        ax.set_xlabel(f"PC1 ({100*Pvr[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({100*Pvr[1]:.0f}%)")
        ax.set_title(f"Decision-time endpoints (top-2 PCA) — {nl} rank {rank} (seed {seed})")
        ax.legend(loc="best", framealpha=0.9)
        ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout()
        if save:
            os.makedirs(FIGS, exist_ok=True)
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(FIGS, f"fig_pair_endpoints_pca_{nl}_r{rank}_s{seed}.{ext}"), dpi=300)
        if show:
            plt.show()
    print(f"saved: figures/single_net/fig_pair_endpoints_pca_{nl}_r{rank}_s{seed}.{{pdf,png}}  ({len(pts)} pairs, "
          f"top-2 PCs {100*(Pvr[0]+Pvr[1]):.0f}%)")

    _zr = {}
    for _s1 in ep_levels:
        for _s2 in ep_levels:
            _zr.setdefault(round(abs(_s1 - _s2), 3), []).append(sa.trial_decision(net, _s1, _s2, dt, timings))
    readout_tab = pd.DataFrame([
        {r"$\Delta x$": f"{_ds:g}", "n pairs": len(_v),
         "mean readout z": f"{np.mean(_v):+.3f} $\\pm$ {np.std(_v):.3f}",
         "decision": "same" if np.mean(_v) > 0 else "different"}
        for _ds, _v in sorted(_zr.items())]).set_index(r"$\Delta x$")
    print("\nMean decision-window readout z per Delta x cluster:\n")
    print(readout_tab.to_string())
    return fig, readout_tab


# =====================================================================
# Table -- eta^2 of the latent state: signed vs abs  x  stim2 vs decision
# =====================================================================
def _eta2(states, group):
    grand = states.mean(0)
    ss_total  = ((states - grand) ** 2).sum()
    ss_within = sum(((states[group == v] - states[group == v].mean(0)) ** 2).sum()
                    for v in np.unique(group))
    return 1.0 - ss_within / ss_total


_ETA_REN = {"eta2_abs_stim2":    r"$\eta^2_{|d|}$ (stim2)",
            "eta2_signed_stim2": r"$\eta^2_{x_1-x_2}$ (stim2)",
            "eta2_abs_dec":      r"$\eta^2_{|d|}$ (dec)",
            "eta2_signed_dec":   r"$\eta^2_{x_1-x_2}$ (dec)"}
_ID_REN = {"rank": "Rank", "seed": "Seed", "side": "Side"}


def _eta2_tex(tab, id_cols, path, caption, label, summary_path=None):
    """Write a thesis-style booktabs LaTeX table of the 4 eta^2 columns (2 dp, Overleaf-ready)."""
    eta_cols = list(_ETA_REN)
    disp = tab[id_cols + eta_cols].copy()
    for c in eta_cols:
        disp[c] = disp[c].map(lambda v: f"{v:.2f}")
    disp = disp.rename(columns={**_ID_REN, **_ETA_REN})
    colfmt = "".join("r" if c in ("Rank", "Seed") else "l" if c == "Side" else "c" for c in disp.columns)
    with open(path, "w") as f:
        f.write(disp.to_latex(index=False, escape=False, column_format=colfmt,
                              caption=caption, label=label))
    if summary_path is not None:      # compact one-row median summary (for main-text use)
        ndom = int((tab["eta2_signed_dec"] - tab["eta2_abs_dec"] > 0.3).sum())
        srow = pd.DataFrame([{"$N$ nets": len(tab),
                              **{_ETA_REN[c]: f"{tab[c].median():.2f}" for c in eta_cols},
                              "signed-dominant": f"{ndom}/{len(tab)}"}])
        with open(summary_path, "w") as f:
            f.write(srow.to_latex(index=False, escape=False,
                caption=(r"Medians across nets of the per-network values in Table~\ref{" + label + r"}; "
                         r"`signed-dominant' = $\eta^2_{x_1-x_2}-\eta^2_{|d|}>0.3$ at decision."),
                label=label + "_summary"))


def eta2_scenarios(net, levels):
    """4 eta^2 of the latent state over non-matching pairs: {signed, abs} x {stim2, decision}."""
    dt, timings = cfg.dT, cfg.timings
    es2, dec, dsgn = [], [], []
    for s1 in levels:
        for s2 in levels:
            if s1 == s2:
                continue
            k, ep, _ = sa.trial_kappa_trajectory(net, float(s1), float(s2), dt, timings)
            es2.append(k[ep["stim2"][1] - 1])
            d0, d1 = ep["decision"]; dec.append(k[d0:d1].mean(0))
            dsgn.append(round(s1 - s2, 3))
    es2 = np.array(es2); dec = np.array(dec); dsgn = np.array(dsgn); dabs = np.abs(dsgn)
    return dict(n_pairs=len(dsgn),
                eta2_abs_stim2=_eta2(es2, dabs),  eta2_signed_stim2=_eta2(es2, dsgn),
                eta2_abs_dec=_eta2(dec, dabs),    eta2_signed_dec=_eta2(dec, dsgn))


def eta2_signed_abs_table(select="auto", manual=((2, 33), (3, 1), (3, 43)),
                          thr_train=0.8, thr_extrap=0.8, levels_mags=None, save=True, tag=""):
    """Softplus-extrapolator table of the 4 eta^2 scenarios. Returns the DataFrame.
    levels_mags: None -> trained levels on each net's extrap side; a magnitude list (e.g.
    tf.FULL_RANGE_MAGS) -> those |s| on the extrap side. tag -> filename/label suffix."""
    _mt = pd.read_csv(os.path.join(RESULTS, "thesis_metrics.csv"))
    _sp = _mt[_mt.nl == "softplus"].copy()
    _sp["best_extrap"] = _sp[["pos_extrap_ea", "neg_extrap_ea"]].max(axis=1)   # eval_accuracy extrap (§3b)

    if select == "auto":
        _sel = _sp[(_sp.train_ea >= thr_train) & (_sp.best_extrap >= thr_extrap)]
        sel_nets = sorted((int(r["rank"]), int(r.seed)) for _, r in _sel.iterrows())
    else:
        sel_nets = [(int(rk), int(sd)) for rk, sd in manual]
    print(f"selected {len(sel_nets)} softplus nets: {sel_nets}")

    _train = sorted(cfg.structured_train_levels())
    rows = []
    for rk, sd in sel_nets:
        net_i, _, _, _, _ = load_net(ckpt_path("softplus", rk, sd))
        r = _sp[(_sp["rank"] == rk) & (_sp.seed == sd)].iloc[0]
        side = "neg" if r.neg_extrap_ea >= r.pos_extrap_ea else "pos"   # extrapolating side (eval_accuracy)
        if levels_mags is None:
            levels = np.array([s for s in _train if (s < 0 if side == "neg" else s > 0)])
        else:
            sgn = -1.0 if side == "neg" else 1.0
            levels = np.array(sorted(sgn * np.array(levels_mags, dtype=float)))
        sc = eta2_scenarios(net_i, levels)
        rows.append(dict(rank=rk, seed=sd, side=side, train_acc=round(float(r.train_ea), 3),
                         best_extrap=round(float(r.best_extrap), 3), **sc))
        print(f"  r{rk} s{sd:<3} ({side}, {sc['n_pairs']} pairs): "
              f"abs[stim2={sc['eta2_abs_stim2']:.2f} dec={sc['eta2_abs_dec']:.2f}]  "
              f"signed[stim2={sc['eta2_signed_stim2']:.2f} dec={sc['eta2_signed_dec']:.2f}]")

    tab = pd.DataFrame(rows)[["rank", "seed", "side", "train_acc", "best_extrap", "n_pairs",
                              "eta2_abs_stim2", "eta2_signed_stim2", "eta2_abs_dec", "eta2_signed_dec"]]
    tab = tab.sort_values(["rank", "seed"]).reset_index(drop=True)
    print("\neta^2 of latent state  (non-matching pairs; signed d = s1-s2, abs = |s1-s2|):\n")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if save:
        _sfx = f"_{tag}" if tag else ""
        _L = len(levels_mags) if levels_mags is not None else len([s for s in _train if s < 0])
        _np = _L * (_L - 1)
        if levels_mags is None:
            _levcap = rf"the trained levels on each network's extrapolating side ($n={_np}$)"
        else:
            _mg = sorted(abs(float(x)) for x in levels_mags)
            _levcap = (rf"levels with $|s|$ from {_mg[0]:g} to {_mg[-1]:g} "
                       rf"on each network's extrapolating side ($n={_np}$)")
        os.makedirs(TABLES, exist_ok=True)
        tab.to_csv(os.path.join(TABLES, f"eta2_signed_abs_softplus{_sfx}.csv"), index=False)
        _eta2_tex(tab, ["rank", "seed", "side"],
                  os.path.join(TABLES, f"eta2_signed_abs_softplus{_sfx}.tex"),
                  caption=(r"Latent-state $\eta^2$ for the low-rank softplus extrapolators (rank 2 and 3): "
                           r"fraction of state variance (full $\kappa$) explained by the signed difference "
                           r"$x_1-x_2$ versus the absolute $|x_1-x_2|$, read at the end of stim-2 and at the "
                           r"decision-window mean. Non-matching pairs over " + _levcap + "."),
                  label=f"tab:eta2_signed_abs{_sfx}")
        print(f"\nsaved: results/tables/eta2_signed_abs_softplus{_sfx}.csv + .tex")
    return tab


# =====================================================================
# Full-rank variant of the signed-vs-abs eta^2 table
#   State is the 256-D pre-activation h (no low-rank kappa). Raw-256-D eta^2 is
#   biased upward with few pairs, so we reduce h to its top-k PCs (the full-rank
#   analog of kappa) before eta^2. k=None -> raw 256-D (inflated, for contrast).
# =====================================================================
_FR_DIR = os.path.join(GRID_DIR, "_fullrank_seeds")


def load_fullrank(nl, seed, lr=0.001):
    """Load a full-rank teacher -> (net, ck) as a ContinuousRNN in eval() mode, cpu."""
    path = os.path.join(_FR_DIR, f"fr_{nl}_frlr{lr:g}_s{seed}.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    N  = sd["W_rec"].shape[0]
    net = ContinuousRNN(1, N, 1, alpha=cfg.alpha, nonlinearity=ck.get("nonlinearity", nl))
    net.load_state_dict(sd); net.eval()
    return net, ck


def _pca_scores(states, k):
    """Center states (n,D) and return (top-k PC scores (n,k'), var_captured)."""
    X = states - states.mean(0)
    if k is None or k >= min(X.shape):
        return X, 1.0
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :k] * S[:k], float((S[:k] ** 2).sum() / (S ** 2).sum())


def fullrank_eta2_scenarios(net, levels, k=3):
    """4 eta^2 of the full-rank state h over non-matching pairs, on the top-k PCs of h.
    {signed, abs} x {stim2, decision}. k=None -> raw 256-D. Also returns var_captured."""
    dt, timings = cfg.dT, cfg.timings
    dev = next(net.parameters()).device
    es2, dec, dsgn = [], [], []
    for s1 in levels:
        for s2 in levels:
            if s1 == s2:
                continue
            x, ep = sa.full_trial_input(s1, s2, dt, timings)
            with torch.no_grad():
                _, tr = net(x.to(dev), return_dynamics=True)
            h = tr[0].cpu().numpy()                             # (T, N) pre-activations
            es2.append(h[ep["stim2"][1] - 1])                  # end-of-stim2 state
            d0, d1 = ep["decision"]; dec.append(h[d0:d1].mean(0))   # decision-window-mean state
            dsgn.append(round(s1 - s2, 3))
    es2 = np.array(es2); dec = np.array(dec); dsgn = np.array(dsgn); dabs = np.abs(dsgn)
    Xe, vre = _pca_scores(es2, k)                              # project each timepoint to its top-k PCs
    Xd, vrd = _pca_scores(dec, k)
    return dict(n_pairs=len(dsgn), var_captured=round((vre + vrd) / 2, 3),
                eta2_abs_stim2=_eta2(Xe, dabs),  eta2_signed_stim2=_eta2(Xe, dsgn),
                eta2_abs_dec=_eta2(Xd, dabs),    eta2_signed_dec=_eta2(Xd, dsgn))


def eta2_signed_abs_table_fullrank(nl="softplus", select="auto", thr_train=0.8, thr_extrap=0.8,
                                   manual=None, levels_mags=None, side="auto", k=3, lr=None,
                                   save=True, tag=""):
    """Full-rank table of the 4 eta^2 scenarios (top-k PCs of the 256-D state h).
    nl: "softplus" | "tanh".
    select: "auto" (extrapolators: best fr-extrap > thr_extrap) | "learned" (fr_train >= thr_train,
            regardless of extrapolation -- use for tanh, which never extrapolates) | "manual".
    side:   "auto" (each net's extrapolating side) | "both" (all trained levels, both signs --
            natural when there is no extrapolating side) | "neg" | "pos".
    Returns the DataFrame."""
    lr = (0.001 if nl == "softplus" else 5e-05) if lr is None else lr
    fm = pd.read_csv(os.path.join(RESULTS, "fullrank_metrics.csv"))
    fs = fm[fm.nl == nl].copy()
    fs["best_extrap"] = fs[["fr_pos_extrap", "fr_neg_extrap"]].max(axis=1)
    if select == "auto":
        seeds = sorted(int(s) for s in fs[(fs.fr_train_new >= thr_train) & (fs.best_extrap > thr_extrap)].seed)
    elif select == "learned":
        seeds = sorted(int(s) for s in fs[fs.fr_train_new >= thr_train].seed)
    else:
        seeds = [int(s) for s in manual]
    print(f"selected {len(seeds)} full-rank {nl} nets: {seeds}")

    _train = sorted(cfg.structured_train_levels())
    rows = []
    for sd in seeds:
        net_i, _ = load_fullrank(nl, sd, lr)
        r = fs[fs.seed == sd].iloc[0]
        net_side = ("neg" if r.fr_neg_extrap >= r.fr_pos_extrap else "pos") if side == "auto" else side
        if net_side == "both":                                 # all trained levels, both signs
            mags = np.array(levels_mags, dtype=float) if levels_mags is not None else None
            levels = (np.array(sorted(np.concatenate([-mags, mags]))) if mags is not None
                      else np.array(sorted(_train)))
        elif levels_mags is None:
            levels = np.array([s for s in _train if (s < 0 if net_side == "neg" else s > 0)])
        else:
            sgn = -1.0 if net_side == "neg" else 1.0
            levels = np.array(sorted(sgn * np.array(levels_mags, dtype=float)))
        sc = fullrank_eta2_scenarios(net_i, levels, k=k)
        rows.append(dict(seed=sd, side=net_side, train_acc=round(float(r.fr_train_new), 3),
                         best_extrap=round(float(r.best_extrap), 3), **sc))
        print(f"  s{sd:<3} ({net_side}, {sc['n_pairs']} pairs, top-{k} var {100*sc['var_captured']:.0f}%): "
              f"abs[stim2={sc['eta2_abs_stim2']:.2f} dec={sc['eta2_abs_dec']:.2f}]  "
              f"signed[stim2={sc['eta2_signed_stim2']:.2f} dec={sc['eta2_signed_dec']:.2f}]")

    tab = pd.DataFrame(rows)[["seed", "side", "train_acc", "best_extrap", "n_pairs", "var_captured",
                              "eta2_abs_stim2", "eta2_signed_stim2", "eta2_abs_dec", "eta2_signed_dec"]]
    tab = tab.sort_values("seed").reset_index(drop=True)
    _klab = "full-256D" if k is None else f"top-{k} PCs of h"
    print(f"\nFULL-RANK {nl} eta^2 ({_klab}; non-matching pairs; signed d = s1-s2, abs = |s1-s2|):\n")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if save:
        _sfx = f"_{tag}" if tag else ""
        _np = int(tab["n_pairs"].iloc[0])
        _state = ("the full 256-dimensional state $h$" if k is None else
                  rf"the top-{k} principal components of the 256-dimensional state $h$ "
                  rf"(capturing $\gtrsim 97\%$ of the across-pair variance)")
        _where = {"both": "both signs", "auto": "each network's extrapolating side",
                  "neg": "the negative side", "pos": "the positive side"}[side]
        if levels_mags is None:
            _levcap = rf"the trained levels ({_where}; $n={_np}$)"
        else:
            _mg = sorted(abs(float(x)) for x in levels_mags)
            _levcap = rf"levels with $|s|$ from {_mg[0]:g} to {_mg[-1]:g} ({_where}; $n={_np}$)"
        _seldesc = {"auto": "that extrapolate", "learned": "that learn the task"}.get(select, "")
        _ref = (rf" (cf.\ Table~\ref{{tab:eta2_signed_abs{_sfx}}} for the low-rank students)"
                if nl == "softplus" else "")
        os.makedirs(TABLES, exist_ok=True)
        tab.to_csv(os.path.join(TABLES, f"eta2_signed_abs_fullrank{_sfx}.csv"), index=False)
        _eta2_tex(tab, ["seed", "side"],
                  os.path.join(TABLES, f"eta2_signed_abs_fullrank{_sfx}.tex"),
                  caption=(rf"Latent-state $\eta^2$ for the {nl} full-rank teachers {_seldesc}, computed on "
                           + _state + _ref + r"; non-matching pairs over " + _levcap + "."),
                  label=f"tab:eta2_signed_abs_fullrank{_sfx}",
                  summary_path=os.path.join(TABLES, f"eta2_signed_abs_fullrank{_sfx}_summary.tex"))
        print(f"\nsaved: results/tables/eta2_signed_abs_fullrank{_sfx}.csv + .tex (+ _summary.tex)")
    return tab
