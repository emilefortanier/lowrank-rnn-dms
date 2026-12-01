"""
subtraction.py — does the latent state encode the signed difference x1 - x2?

A network that implements an abstract same/different rule should drive its state by the
*signed* difference x1 - x2 (which is zero exactly when the stimuli match), rather than by
the absolute difference |x1 - x2|. We quantify this with eta^2, the fraction of the
across-pair variance of the state that is explained by a grouping variable: once by the
signed difference and once by the absolute difference, read both at the end of the second
stimulus and as the mean over the decision window.

Two tables:
  * low-rank networks, in their latent (kappa) coordinates          -> eta2_signed_abs_table
  * full-rank networks, in the top principal components of the state -> eta2_signed_abs_table_fullrank

Built on thesis_common (loaders, trial builders) and dynamics (kappa projection).
"""
import os

import numpy as np
import pandas as pd
import torch

from structured import config as cfg
from . import thesis_common as tc
from .thesis_common import RESULTS, TABLES, GRID_DIR


# Train + interpolation + extrapolation magnitudes out to |s| = 6, for the broader-range
# eta^2 table. Applied with each network's own extrapolating sign.
FULL_RANGE_MAGS = (sorted(set(abs(x) for x in cfg.stimulus_levels) |
                          set(abs(x) for x in cfg.heldout_levels))
                   + [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])


#%% eta^2 of a set of states under a grouping variable
def _eta2(states, group):
    """
    Fraction of the variance of `states` (n, D) explained by `group` (n,):
    1 - (within-group variance / total variance). 0 means the grouping explains nothing,
    1 means the group label determines the state.
    """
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
    """Write the four eta^2 columns as a booktabs LaTeX table (two decimals, Overleaf-ready)."""
    eta_cols = list(_ETA_REN)
    disp = tab[id_cols + eta_cols].copy()
    for c in eta_cols:
        disp[c] = disp[c].map(lambda v: f"{v:.2f}")
    disp = disp.rename(columns={**_ID_REN, **_ETA_REN})
    colfmt = "".join("r" if c in ("Rank", "Seed") else "l" if c == "Side" else "c" for c in disp.columns)
    with open(path, "w") as f:
        f.write(disp.to_latex(index=False, escape=False, column_format=colfmt,
                              caption=caption, label=label))
    if summary_path is not None:      # compact one-row median summary for the main text
        ndom = int((tab["eta2_signed_dec"] - tab["eta2_abs_dec"] > 0.3).sum())
        srow = pd.DataFrame([{"$N$ nets": len(tab),
                              **{_ETA_REN[c]: f"{tab[c].median():.2f}" for c in eta_cols},
                              "signed-dominant": f"{ndom}/{len(tab)}"}])
        with open(summary_path, "w") as f:
            f.write(srow.to_latex(index=False, escape=False,
                caption=(r"Medians across nets of the per-network values in Table~\ref{" + label + r"}; "
                         r"`signed-dominant' = $\eta^2_{x_1-x_2}-\eta^2_{|d|}>0.3$ at decision."),
                label=label + "_summary"))


#%% low-rank networks: eta^2 in latent (kappa) coordinates
def eta2_scenarios(net, levels):
    """
    The four eta^2 values for one low-rank network, over all non-matching (s1, s2) pairs
    from `levels`: signed vs. absolute difference, at end-of-stim2 and at the decision.
    """
    dt, timings = cfg.dT, cfg.timings
    es2, dec, dsgn = [], [], []
    for s1 in levels:
        for s2 in levels:
            if s1 == s2:
                continue
            k, ep, _ = tc.trial_kappa_trajectory(net, float(s1), float(s2), dt, timings)
            es2.append(k[ep["stim2"][1] - 1])
            d0, d1 = ep["decision"]; dec.append(k[d0:d1].mean(0))
            dsgn.append(round(s1 - s2, 3))
    es2 = np.array(es2); dec = np.array(dec); dsgn = np.array(dsgn); dabs = np.abs(dsgn)
    return dict(n_pairs=len(dsgn),
                eta2_abs_stim2=_eta2(es2, dabs),  eta2_signed_stim2=_eta2(es2, dsgn),
                eta2_abs_dec=_eta2(dec, dabs),    eta2_signed_dec=_eta2(dec, dsgn))


def eta2_signed_abs_table(select="auto", manual=((2, 33), (3, 1), (3, 43)),
                          thr_train=0.8, thr_extrap=0.8, levels_mags=None, save=True, tag=""):
    """
    Build the low-rank softplus eta^2 table (Table 2.4) and return it as a DataFrame.
    `select="auto"` picks the networks that both learned the task and extrapolate; `"manual"`
    uses the (rank, seed) pairs in `manual`. `levels_mags=None` uses each network's trained
    levels on its extrapolating side; a list of magnitudes uses those |s| instead.
    """
    _mt = pd.read_csv(os.path.join(RESULTS, "thesis_metrics.csv"))
    _sp = _mt[_mt.nl == "softplus"].copy()
    _sp["best_extrap"] = _sp[["pos_extrap_ea", "neg_extrap_ea"]].max(axis=1)

    if select == "auto":
        _sel = _sp[(_sp.train_ea >= thr_train) & (_sp.best_extrap >= thr_extrap)]
        sel_nets = sorted((int(r["rank"]), int(r.seed)) for _, r in _sel.iterrows())
    else:
        sel_nets = [(int(rk), int(sd)) for rk, sd in manual]
    print(f"selected {len(sel_nets)} softplus nets: {sel_nets}")

    _train = sorted(cfg.structured_train_levels())
    rows = []
    for rk, sd in sel_nets:
        net_i, _, _, _, _ = tc.load_net(tc.ckpt_path("softplus", rk, sd))
        r = _sp[(_sp["rank"] == rk) & (_sp.seed == sd)].iloc[0]
        side = "neg" if r.neg_extrap_ea >= r.pos_extrap_ea else "pos"   # extrapolating side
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


#%% full-rank networks: eta^2 in the top principal components of the 256-D state
def _pca_scores(states, k):
    """
    Centre `states` (n, D) and return (top-k PC scores (n, k'), fraction of variance kept).
    Reducing to a few PCs is the full-rank analogue of the low-rank kappa, and avoids the
    upward bias of eta^2 in a high-dimensional space with few pairs. k=None keeps all of it.
    """
    X = states - states.mean(0)
    if k is None or k >= min(X.shape):
        return X, 1.0
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :k] * S[:k], float((S[:k] ** 2).sum() / (S ** 2).sum())


def fullrank_eta2_scenarios(net, levels, k=3):
    """
    The four eta^2 values for one full-rank network, on the top-k principal components of
    its 256-dimensional state, over all non-matching (s1, s2) pairs. k=None uses the raw
    state. Also returns the fraction of across-pair variance the PCs capture.
    """
    dt, timings = cfg.dT, cfg.timings
    dev = next(net.parameters()).device
    es2, dec, dsgn = [], [], []
    for s1 in levels:
        for s2 in levels:
            if s1 == s2:
                continue
            x, ep = tc.full_trial_input(s1, s2, dt, timings)
            with torch.no_grad():
                _, tr = net(x.to(dev), return_dynamics=True)
            h = tr[0].cpu().numpy()                             # (T, N) pre-activations
            es2.append(h[ep["stim2"][1] - 1])                  # end-of-stim2 state
            d0, d1 = ep["decision"]; dec.append(h[d0:d1].mean(0))   # decision-window-mean state
            dsgn.append(round(s1 - s2, 3))
    es2 = np.array(es2); dec = np.array(dec); dsgn = np.array(dsgn); dabs = np.abs(dsgn)
    Xe, vre = _pca_scores(es2, k)
    Xd, vrd = _pca_scores(dec, k)
    return dict(n_pairs=len(dsgn), var_captured=round((vre + vrd) / 2, 3),
                eta2_abs_stim2=_eta2(Xe, dabs),  eta2_signed_stim2=_eta2(Xe, dsgn),
                eta2_abs_dec=_eta2(Xd, dabs),    eta2_signed_dec=_eta2(Xd, dsgn))


def eta2_signed_abs_table_fullrank(nl="softplus", select="auto", thr_train=0.8, thr_extrap=0.8,
                                   manual=None, levels_mags=None, side="auto", k=3, lr=None,
                                   save=True, tag=""):
    """
    Build the full-rank eta^2 table (Table 2.5) and return it as a DataFrame.
    `select="auto"` picks the networks that extrapolate; `"learned"` picks all that learned
    the task (used for tanh, which never extrapolates). `side` selects which stimulus sign
    the pairs are drawn from; `k` is the number of PCs of the state to keep.
    """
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
        net_i, _ = tc.load_fullrank(nl, sd, lr)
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
        _ref = (rf" (cf.\ Table~\ref{{tab:eta2_signed_abs{_sfx}}} for the low-rank networks)"
                if nl == "softplus" else "")
        os.makedirs(TABLES, exist_ok=True)
        tab.to_csv(os.path.join(TABLES, f"eta2_signed_abs_fullrank{_sfx}.csv"), index=False)
        _eta2_tex(tab, ["seed", "side"],
                  os.path.join(TABLES, f"eta2_signed_abs_fullrank{_sfx}.tex"),
                  caption=(rf"Latent-state $\eta^2$ for the {nl} full-rank networks {_seldesc}, computed on "
                           + _state + _ref + r"; non-matching pairs over " + _levcap + "."),
                  label=f"tab:eta2_signed_abs_fullrank{_sfx}",
                  summary_path=os.path.join(TABLES, f"eta2_signed_abs_fullrank{_sfx}_summary.tex"))
        print(f"\nsaved: results/tables/eta2_signed_abs_fullrank{_sfx}.csv + .tex (+ _summary.tex)")
    return tab
