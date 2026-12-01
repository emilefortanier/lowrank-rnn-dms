"""
dynamics_plots.py — 2D flow-field plots used in the thesis (rank-2 nets).

Matplotlib layer on top of dynamics.py (imports it, never changes it). This file holds
only the plots that ended up in the thesis: the (kappa_i, kappa_j) flow field, the readout
decision boundary, and the decision-time pair-endpoint scatter.

The rank-3 / PCA / diagnostic plots that didn't make the thesis live in the companion
rank3_dynamics_plots.py (kept locally, not version-controlled). When that file is present
its functions are re-exported here, so dp.latent_pca etc. keep working as before.
"""

import numpy as np
import matplotlib.pyplot as plt

from . import dynamics as dyn


# marker / colour scheme shared by the 2D and 3D fixed-point plots
_KIND_STYLE = {
    "stable": dict(facecolor="white", edgecolor="black", label="stable"),
    "source": dict(facecolor="black", edgecolor="black", label="source"),
    # saddle-k share one style; the k is annotated separately
    "saddle": dict(facecolor="0.5", edgecolor="black", label="saddle"),
}


def _kind_base(kind):
    return "saddle" if kind.startswith("saddle") else kind




#%% 2d flow-field slice
def plot_field(net, plane=(0, 1), kappa_other=None, I=None,
               xlim=(-3, 3), ylim=(-3, 3), res=40, ax=None,
               fps=None, add_fixed_points=True, fp_tol=0.25,
               cmap="viridis", density=0.7, title=None):
    """
    Flow field of the reduced kappa-dynamics in the (mode i, mode j) plane, with the other
    modes held at `kappa_other` (dict {mode: value}, default 0). streamplot = direction,
    pcolormesh = in-plane speed. For R>2 this is a slice (off-plane velocity dropped, so
    approximate); the overlaid fixed points are exact (full N-D) and shown if their
    off-plane coords are within `fp_tol`. Returns (ax, mappable).
    

    thesis: yes — the rank-2 flow-field figures (example-trial + pair-endpoints).
    """
    M, N_mat, N = dyn.extract_connectivity(net)
    Ginv = dyn.gram_inv(M)
    nonlin = dyn.net_nonlin(net)
    R = M.shape[1]
    i, j = plane
    I = np.zeros(N) if I is None else np.asarray(I, dtype=float)

    other = {} if kappa_other is None else dict(kappa_other)

    # build the (res*res, R) grid of kappa points on this slice
    xs = np.linspace(*xlim, res)
    ys = np.linspace(*ylim, res)
    Xg, Yg = np.meshgrid(xs, ys)                       # (res, res), indexing='xy'
    K = np.zeros((res * res, R))
    K[:, i] = Xg.ravel()
    K[:, j] = Yg.ravel()
    for o in range(R):
        if o not in (i, j):
            K[:, o] = other.get(o, 0.0)

    # kappa-space velocity (drive folded in correctly via reduced_velocity)
    Kdot = dyn.reduced_velocity(K, M, N_mat, N, I, Ginv, nonlin)   # (res*res, R)
    U = Kdot[:, i].reshape(res, res)
    V = Kdot[:, j].reshape(res, res)
    speed = np.sqrt(U ** 2 + V ** 2)                       # in-plane speed only (R>2: approx)

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    mappable = ax.pcolormesh(Xg, Yg, speed, cmap=cmap, shading="auto")
    ax.streamplot(xs, ys, U, V, color="white", density=density,
                  linewidth=0.8, arrowsize=0.9)

    # fixed points: exact in N-D; show those near this slice
    if add_fixed_points:
        if fps is None:
            fps = dyn.find_fixed_points(net, I=I)
        for fp in fps:
            off = [abs(fp.kappa[o] - other.get(o, 0.0)) for o in range(R) if o not in (i, j)]
            near = (len(off) == 0) or (max(off) <= fp_tol)
            style = _KIND_STYLE[_kind_base(fp.kind)]
            ax.scatter(fp.kappa[i], fp.kappa[j],
                       marker="*" if fp.spiral else "o",
                       s=190 if fp.spiral else 90,
                       facecolor=style["facecolor"],
                       edgecolor=style["edgecolor"],
                       linewidths=1.4,
                       alpha=1.0 if near else 0.25, zorder=5)
            if near and fp.kind.startswith("saddle"):
                ax.annotate(fp.kind.split("-")[1], (fp.kappa[i], fp.kappa[j]),
                            color="red", fontsize=8, ha="center", va="center", zorder=6)

    ax.set_xlabel(fr"$\kappa_{{{i+1}}}$")
    ax.set_ylabel(fr"$\kappa_{{{j+1}}}$")
    if title is None:
        fixed = ", ".join(fr"$\kappa_{{{o+1}}}$={other.get(o,0.0):.2f}"
                          for o in range(R) if o not in (i, j))
        title = f"flow: modes {i+1},{j+1}" + (f"  |  {fixed}" if fixed else "")
    ax.set_title(title, fontsize=10)
    return ax, mappable



#%% readout decision boundary (kappa plane)
def plot_readout_boundary(net, ax, plane=(0, 1), xlim=None, ylim=None, res=200,
                          shade=True, color="magenta", label=True,
                          shade_alpha=0.10, region_labels=False):
    """
    Overlay the readout decision boundary on a (kappa_i, kappa_j) axis: the zero-contour of
    output(kappa) = W_out . phi(M.kappa). Green side = "same" (output>0), blue = "different".
    Exact for rank-2 (states live in span(M)); for R>2 it's an in-plane slice (other modes = 0).
    Reads the axis limits if xlim/ylim not given, so it lines up with an existing plot.

    shade_alpha   : opacity of the two half-plane fills.
    region_labels : if True, label each region in its interior.
    

    thesis: yes — decision boundary on the rank-2 flow-field figures.
    """
    M, _, N = dyn.extract_connectivity(net)
    nonlin = dyn.net_nonlin(net)
    wout = dyn._np(net.W_out).reshape(N, -1)[:, 0]
    i, j = plane; R = M.shape[1]
    if xlim is None: xlim = ax.get_xlim()
    if ylim is None: ylim = ax.get_ylim()
    xs = np.linspace(*xlim, res); ys = np.linspace(*ylim, res)
    X, Y = np.meshgrid(xs, ys)
    K = np.zeros((res * res, R)); K[:, i] = X.ravel(); K[:, j] = Y.ravel()
    out = (dyn.phi(K @ M.T, nonlin) @ wout).reshape(res, res)   # h = M kappa ; output = W_out·phi(h)
    if shade:
        ax.contourf(X, Y, out, levels=[out.min() - 1, 0.0, out.max() + 1],
                    colors=["tab:blue", "tab:green"], alpha=shade_alpha, zorder=1)
    ax.contour(X, Y, out, levels=[0.0], colors=color, linewidths=2.5, zorder=4)
    if region_labels:
        from scipy import ndimage
        pos, neg = out > 0, out < 0
        for mask2d, txt, col in [(pos, "same", "tab:green"), (neg, "different", "tab:blue")]:
            if mask2d.any():
                # put the label in the interior: centroid of the cells well inside the region
                # (far from the boundary), so it isn't jammed into a corner even if it's curved
                dist = ndimage.distance_transform_edt(mask2d)
                band = dist >= 0.5 * dist.max()
                iy, ix = np.where(band)
                cxm, cym = X[iy, ix].mean(), Y[iy, ix].mean()           # centroid of the deep band
                s = np.argmin((X[iy, ix] - cxm) ** 2 + (Y[iy, ix] - cym) ** 2)  # snap to nearest band cell
                ax.text(X[iy[s], ix[s]], Y[iy[s], ix[s]], txt, color=col, fontsize=7,
                        fontweight="bold", ha="center", va="center", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.75))
    if label:
        ax.plot([], [], color=color, lw=2.5, label="readout = 0 (decision boundary)")
        ax.legend(fontsize=6, loc="upper left", framealpha=0.9)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    return ax



#%% decision-time pair endpoints
def plot_pair_endpoints(net, levels, dt, timings, plane=(0, 1), ax=None, xlim=None, ylim=None,
                        res=160, field=True, boundary=True, noise_std_h=0.0, annotate=False):
    """
    Scatter the decision-time endpoint (mean over the decision window) of every (s1,s2) pair in
    `levels`, projected into the (kappa_i, kappa_j) plane, over the zero-drive flow field and
    readout boundary. color = s1, marker = s2 (two legends); same pairs (s1==s2) get a black
    edge. Noise-off by default. Returns (ax, endpoints dict {(s1,s2): (x,y)}).
    

    thesis: yes — the decision-time pair-endpoints figure (thesis_results_2).
    """
    import torch
    from matplotlib.lines import Line2D
    from . import thesis_common as sa
    M, _, N = dyn.extract_connectivity(net); Ginv = dyn.gram_inv(M); i, j = plane
    dev = next(net.parameters()).device
    was, old = net.training, getattr(net, "noise_std_h", 0.0)
    net.eval(); net.noise_std_h = noise_std_h
    pts = {}
    with torch.no_grad():
        for s1 in levels:
            for s2 in levels:
                x, ep = sa.full_trial_input(s1, s2, dt, timings)
                _, tr = net(x.to(dev), return_dynamics=True)
                d0, d1 = ep["decision"]
                k = dyn.project(tr[0].cpu().numpy()[d0:d1].mean(0), M, Ginv)
                pts[(s1, s2)] = (k[i], k[j])
    net.noise_std_h = old
    if was:
        net.train()

    P = np.array(list(pts.values()))
    fps = dyn.find_fixed_points(net, I=None)
    if xlim is None:
        anchor = P if not fps else np.vstack([P, [[fp.kappa[i], fp.kappa[j]] for fp in fps]])
        c = anchor.mean(0); half = max(float(np.abs(anchor - c).max()) * 1.3, 0.6)
        xlim = (c[0] - half, c[0] + half); ylim = (c[1] - half, c[1] + half)
    if ax is None:
        _, ax = plt.subplots(figsize=(7.2, 6.4))
    if field:
        plot_field(net, plane=plane, I=None, xlim=xlim, ylim=ylim, res=res, ax=ax, fps=fps)
    if boundary:
        plot_readout_boundary(net, ax, plane=plane, xlim=xlim, ylim=ylim, label=False)

    lv = sorted(levels)
    cmap = plt.get_cmap("plasma")
    colors = {s: cmap(k / max(1, len(lv) - 1)) for k, s in enumerate(lv)}
    markers = {s: m for s, m in zip(lv, ["o", "s", "^", "D", "v", "P", "X", "*"])}
    for (s1, s2), (x, y) in pts.items():
        ax.scatter(x, y, color=colors[s1], marker=markers[s2], s=130,
                   edgecolor="k" if s1 == s2 else "white",
                   linewidths=1.8 if s1 == s2 else 0.6, zorder=8)
        if annotate:
            ax.annotate(f"{s1:g},{s2:g}", (x, y), fontsize=6, ha="center", va="center", zorder=9)
    # two legends: colour = x1, marker = x2
    l1 = ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=colors[s], label=f"x1={s:g}")
                            for s in lv], title="colour = x1", fontsize=7, loc="upper left", framealpha=0.9)
    ax.add_artist(l1)
    ax.legend(handles=[Line2D([], [], marker=markers[s], ls="none", color="0.4", label=f"x2={s:g}")
                       for s in lv], title="marker = x2", fontsize=7, loc="lower right", framealpha=0.9)
    ax.set_title(f"decision-time endpoints, all ({len(lv)}x{len(lv)}) pairs  (black edge = same)", fontsize=9)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    return ax, pts


#%% companion module (local only, git-ignored): rank-3 / PCA / diagnostic plots
# present on this machine, absent on the pushed repo. The star-import re-exports its
# functions (latent_pca, plot_trial_pca, interactive_field_3d, ...) so existing callers
# keep working locally; on a fresh clone without it, only the rank-2 plots above exist.
try:
    from .rank3_dynamics_plots import *   # noqa: F401,F403
except ImportError:
    pass
