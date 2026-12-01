"""
performance.py — task performance across all networks.

How well do the networks solve the task on the three stimulus sets: the trained levels, the
held-out in-range levels (interpolation), and the out-of-range levels (extrapolation)?

  * accuracy tables       -> fullrank_accuracy_table, lowrank_accuracy_table (Tables 2.1, 2.2)
  * train vs interpolation -> plot_accuracy_overview (Figure 2.1)
  * extrapolation          -> extrapolation_overview (Table 2.3 + Figure 2.5)

Accuracy is the per-trial same/different score: one vote per trial from the sign of the mean
readout over the decision window, with a variable delay (as in training). The per-network
scores are cached in thesis_metrics.csv (low-rank) and fullrank_metrics.csv (full-rank);
the build_* helpers regenerate them.

Built on thesis_common (loaders, eval_accuracy).
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from structured import config as cfg
from . import thesis_common as tc
from .thesis_common import RESULTS, GRID_DIR

TRAIN  = sorted(cfg.structured_train_levels())
INTERP = sorted(cfg.heldout_levels)
EXTRAP = sorted(cfg.extrapolation_levels)
CACHE    = os.path.join(RESULTS, "thesis_metrics.csv")     # low-rank per-network metrics
FR_CACHE = os.path.join(RESULTS, "fullrank_metrics.csv")   # full-rank per-network metrics
FIGDIR   = os.path.join(RESULTS, "figures", "overview")

NL_LABEL = {"tanh": "tanh", "softplus": "softplus"}
COLORS   = {"tanh": "tab:blue", "softplus": "tab:orange"}


#%% per-network accuracy caches
def build_fullrank_metrics(dt=None, timings=None, rebuild=False):
    """
    Full-rank networks: training and interpolation accuracy per network, cached in
    fullrank_metrics.csv. Returns the DataFrame. Set rebuild=True to recompute.
    """
    dt = cfg.dT if dt is None else dt
    timings = cfg.timings if timings is None else timings
    if not rebuild and os.path.exists(FR_CACHE):
        fr = pd.read_csv(FR_CACHE)
        print(f"loaded full-rank cache ({len(fr)} rows)")
        return fr
    frs = pd.read_csv(os.path.join(GRID_DIR, "fullrank_summary.csv"))
    rows = []
    for k, (_, r) in enumerate(frs.iterrows(), 1):
        net, _ = tc.load_fullrank(r.nl, int(r.seed), r.lr_fullrank)
        rows.append(dict(nl=r.nl, seed=int(r.seed), lr_fullrank=r.lr_fullrank,
                         fr_train_new=tc.eval_accuracy(net, TRAIN,  dt, timings, delay="random"),
                         fr_val_new  =tc.eval_accuracy(net, INTERP, dt, timings, delay="random")))
        if k % 25 == 0 or k == len(frs): print(f"  ...full-rank {k}/{len(frs)}")
    fr = pd.DataFrame(rows); fr.to_csv(FR_CACHE, index=False)
    print("full-rank cache ->", os.path.basename(FR_CACHE))
    return fr


def build_lowrank_metrics(dt=None, timings=None, rebuild=False):
    """
    Low-rank networks: training, interpolation and extrapolation accuracy per network, cached
    in thesis_metrics.csv. Returns the DataFrame. Set rebuild=True to recompute.
    """
    dt = cfg.dT if dt is None else dt
    timings = cfg.timings if timings is None else timings
    if os.path.exists(CACHE):
        met = pd.read_csv(CACHE)
    else:
        _gr0 = pd.read_csv(os.path.join(GRID_DIR, "grid_results.csv"))
        met = _gr0[["nl", "rank", "seed", "train_acc", "interp_acc", "extrap_acc"]].copy()
    if rebuild or not {"train_ea", "interp_ea", "extrap_ea"}.issubset(met.columns):
        gr = pd.read_csv(os.path.join(GRID_DIR, "grid_results.csv"))
        tr, ip, ex = {}, {}, {}
        for k, (_, r) in enumerate(gr.iterrows(), 1):
            net, *_ = tc.load_net(tc.ckpt_path(r.nl, int(r["rank"]), int(r.seed)))
            key = (r.nl, int(r["rank"]), int(r.seed))
            tr[key] = tc.eval_accuracy(net, TRAIN,  dt, timings, delay="random")
            ip[key] = tc.eval_accuracy(net, INTERP, dt, timings, delay="random")
            ex[key] = tc.eval_accuracy(net, EXTRAP, dt, timings, delay="random")
            if k % 25 == 0 or k == len(gr): print(f"  ...eval {k}/{len(gr)}")
        key = list(zip(met.nl, met["rank"], met.seed))
        met["train_ea"]  = [tr[q] for q in key]
        met["interp_ea"] = [ip[q] for q in key]
        met["extrap_ea"] = [ex[q] for q in key]
        met.to_csv(CACHE, index=False)
        print("cache updated with train_ea / interp_ea / extrap_ea")
    else:
        print("noise-free accuracies already cached")
    return met


#%% accuracy tables (Tables 2.1, 2.2)
def fullrank_accuracy_table(fr, save=True):
    """Table 2.1: full-rank training and interpolation accuracy per nonlinearity (mean ± s.d.)."""
    rows = []
    for nl, g in fr.groupby("nl"):
        rows.append({"Nonlinearity": NL_LABEL.get(nl, nl), "n": len(g),
            "Train accuracy":         f"{g.fr_train_new.mean():.3f} $\\pm$ {g.fr_train_new.std():.3f}",
            "Interpolation accuracy": f"{g.fr_val_new.mean():.3f} $\\pm$ {g.fr_val_new.std():.3f}",
            "Learned": f"{int((g.fr_train_new >= 0.8).sum())}/{len(g)}"})
    summary = pd.DataFrame(rows).set_index("Nonlinearity"); summary.index.name = None
    print("\nFull-rank networks — summary (mean $\\pm$ s.d.):\n"); print(summary.to_string())
    if save:
        latex = summary.to_latex(escape=False, column_format="lcccc",
            caption=("Full-rank networks (per-trial DMS accuracy). Training and interpolation "
                     "(held-out, in-range) accuracy per nonlinearity; \\emph{Learned} counts seeds reaching "
                     "$\\geq 0.8$ training accuracy."),
            label="tab:fullrank")
        os.makedirs(os.path.join(RESULTS, "tables"), exist_ok=True)
        with open(os.path.join(RESULTS, "tables", "tab_fullrank.tex"), "w") as f: f.write(latex)
        print("\nsaved: tables/tab_fullrank.tex")
    return summary


def lowrank_accuracy_table(met, learned_only=False, save=True):
    """
    Table 2.2: low-rank accuracy by nonlinearity and rank (mean ± s.d.), on the training,
    interpolation and extrapolation sets. `learned_only` averages over the learned networks
    only (used for the reference table); the main table averages over all seeds.
    """
    met = met.copy(); met["learned_ea"] = met["train_ea"] >= 0.8

    def _ms(v):
        return f"{v.mean():.3f} $\\pm$ {v.std():.3f}"

    rows = []
    for nl in ["softplus", "tanh"]:
        for rk in [2, 3]:
            g  = met[(met.nl == nl) & (met["rank"] == rk)]
            gg = g[g.learned_ea] if learned_only else g
            rows.append({"Nonlinearity": NL_LABEL.get(nl, nl), "Rank": rk,
                "n": len(g), "Learned": f"{int(g.learned_ea.sum())}/{len(g)}",
                "Train": _ms(gg.train_ea), "Interpolation": _ms(gg.interp_ea),
                "Extrapolation": _ms(gg.extrap_ea)})
    t = pd.DataFrame(rows).set_index(["Nonlinearity", "Rank"]); t.index.names = [None, "Rank"]
    print(("\nLow-rank accuracy — learned nets only:\n" if learned_only
           else "\nLow-rank accuracy — all seeds:\n")); print(t.to_string())
    if save and not learned_only:
        latex = t.to_latex(escape=False, column_format="llccccc", multirow=True,
            caption=("Low-rank network accuracy by nonlinearity and rank (per-trial DMS accuracy), "
                     "averaged over all seeds (mean $\\pm$ s.d.). \\emph{Learned} counts seeds reaching "
                     "$\\geq 0.8$ training accuracy. softplus learns rarely (low average despite a few "
                     "strong solutions); tanh learns reliably but does not extrapolate."),
            label="tab:lowrank")
        os.makedirs(os.path.join(RESULTS, "tables"), exist_ok=True)
        with open(os.path.join(RESULTS, "tables", "tab_lowrank.tex"), "w") as f: f.write(latex)
        print("\nsaved: tables/tab_lowrank.tex")
    return t


#%% train vs interpolation scatter (Figure 2.1)
def plot_accuracy_overview(fr, met, save=True):
    """
    Figure 2.1: training against interpolation accuracy for every network, coloured by
    nonlinearity. Three panels: full-rank, rank 2, rank 3. The diagonal marks equal accuracy
    and the dashed lines the 0.8 learned-threshold. Saves fig_accuracy_overview.{pdf,png}.
    """
    os.makedirs(FIGDIR, exist_ok=True)
    panels = [
        ("Full-rank",        fr.assign(x=fr.fr_train_new, y=fr.fr_val_new)),
        ("Low-rank (rank 2)", met[met["rank"] == 2].assign(x=lambda d: d.train_ea, y=lambda d: d.interp_ea)),
        ("Low-rank (rank 3)", met[met["rank"] == 3].assign(x=lambda d: d.train_ea, y=lambda d: d.interp_ea)),
    ]
    allvals = np.concatenate([p[1][["x", "y"]].values.ravel() for p in panels])
    lims = [np.floor(allvals.min() * 20) / 20 - 0.02, 1.02]
    with plt.rc_context({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
                         "legend.fontsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "figure.dpi": 120, "savefig.bbox": "tight"}):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharex=True, sharey=True)
        for k, (ax, (title, df)) in enumerate(zip(axes, panels)):
            for nl, g in df.groupby("nl"):
                ax.scatter(g["x"], g["y"], s=42, alpha=0.8, color=COLORS.get(nl, "gray"),
                           edgecolor="w", linewidths=0.6, label=f"{NL_LABEL.get(nl, nl)} (n={len(g)})")
            ax.plot(lims, lims, color="0.5", lw=1, zorder=0)
            ax.axhline(0.8, color="0.8", lw=1, ls="--", zorder=0)
            ax.axvline(0.8, color="0.8", lw=1, ls="--", zorder=0)
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("Training accuracy"); ax.set_title(title)
            ax.text(-0.02, 1.07, f"({'abc'[k]})", transform=ax.transAxes, fontsize=14,
                    fontweight="bold", va="top", ha="right")
            ax.legend(loc="lower right", frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Interpolation accuracy")
        fig.tight_layout()
        if save:
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(FIGDIR, f"fig_accuracy_overview.{ext}"), dpi=300)
    print("saved: figures/overview/fig_accuracy_overview.{pdf,png}")
    return fig


#%% extrapolation: positive vs negative side (Table 2.3 + Figure 2.5)
def extrapolation_overview(save=True):
    """
    Table 2.3 and Figure 2.5: positive against negative extrapolation accuracy for every
    network that learned the task, by nonlinearity, for full-rank, rank 2 and rank 3. Reads
    the per-network caches (which must already carry the pos/neg extrapolation columns).
    Returns (table, figure). Saves tab_extrapolation.tex and fig_extrapolation_overview.{pdf,png}.
    """
    pm = r"$\pm$"
    fr  = pd.read_csv(FR_CACHE)
    met = pd.read_csv(CACHE)
    assert {"fr_pos_extrap", "fr_neg_extrap"}.issubset(fr.columns),  "full-rank pos/neg extrap not cached"
    assert {"pos_extrap_ea", "neg_extrap_ea"}.issubset(met.columns), "low-rank pos/neg extrap not cached"

    panels = [
        ("Full-rank",         fr.assign(x=fr.fr_pos_extrap, y=fr.fr_neg_extrap, learned=fr.fr_train_new >= 0.8)),
        ("Low-rank (rank 2)", met[met["rank"] == 2].assign(x=lambda d: d.pos_extrap_ea, y=lambda d: d.neg_extrap_ea, learned=lambda d: d.train_ea >= 0.8)),
        ("Low-rank (rank 3)", met[met["rank"] == 3].assign(x=lambda d: d.pos_extrap_ea, y=lambda d: d.neg_extrap_ea, learned=lambda d: d.train_ea >= 0.8)),
    ]
    lims = [0.1, 1.02]

    rows = []
    for title, df in panels:
        for nl in ["softplus", "tanh"]:
            g = df[df.nl == nl]
            if not len(g):
                continue
            gl = g[g.learned]
            rows.append({"Model": title, "Nonlinearity": NL_LABEL.get(nl, nl),
                         "Learned": f"{int(g.learned.sum())}/{len(g)}",
                         "Positive": f"{gl.x.mean():.3f} {pm} {gl.x.std():.3f}",
                         "Negative": f"{gl.y.mean():.3f} {pm} {gl.y.std():.3f}",
                         "either$>$0.8": f"{int((np.maximum(gl.x, gl.y) > 0.8).sum())}/{len(gl)}"})
    extrap_tab = pd.DataFrame(rows).set_index(["Model", "Nonlinearity"])
    print("Extrapolation accuracy — mean " + pm + " s.d. over learned nets (positive / negative side):\n")
    print(extrap_tab.to_string())

    if save:
        latex = extrap_tab.to_latex(escape=False, column_format="llcccc", multirow=True,
            caption=("Extrapolation accuracy (per-trial DMS metric; pools $\\pm[3,6]$, outside the trained "
                     "range) for full-rank and low-rank networks. \\emph{Learned} = seeds reaching "
                     "$\\geq 0.8$ training accuracy; positive/negative accuracies are mean $\\pm$ s.d.\\ over "
                     "those learned seeds. \\emph{either$>$0.8} counts learned networks exceeding $0.8$ on at "
                     "least one side."),
            label="tab:extrapolation")
        os.makedirs(os.path.join(RESULTS, "tables"), exist_ok=True)
        with open(os.path.join(RESULTS, "tables", "tab_extrapolation.tex"), "w") as f: f.write(latex)
        print("\nsaved: tables/tab_extrapolation.tex")

    os.makedirs(FIGDIR, exist_ok=True)
    with plt.rc_context({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
                         "legend.fontsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "figure.dpi": 120, "savefig.bbox": "tight"}):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharex=True, sharey=True)
        for ax, (title, df) in zip(axes, panels):
            for nl, g in df.groupby("nl"):
                gl = g[g.learned]
                ax.scatter(gl["x"], gl["y"], s=42, alpha=0.8, color=COLORS.get(nl, "gray"),
                           edgecolor="w", linewidths=0.6, label=f"{NL_LABEL.get(nl, nl)} (n={len(gl)})")
            ax.plot(lims, lims, color="0.5", lw=1, zorder=0)
            ax.axhline(0.5, color="0.8", lw=1, ls="--", zorder=0)
            ax.axvline(0.5, color="0.8", lw=1, ls="--", zorder=0)
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("positive extrapolation accuracy"); ax.set_title(title)
            ax.legend(loc="lower right", frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("negative extrapolation accuracy")
        fig.tight_layout()
        if save:
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(FIGDIR, f"fig_extrapolation_overview.{ext}"), dpi=300)
    print("saved: figures/overview/fig_extrapolation_overview.{pdf,png}")
    return extrap_tab, fig
