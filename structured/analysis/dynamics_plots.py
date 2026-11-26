"""
dynamics_plots.py — flow-field and fixed-point plots for the reduced (kappa) dynamics.

Matplotlib layer on top of dynamics.py (imports it, never changes it). Works at any
rank R. For R>2 a 2D plane is only a slice: the in-plane flow drops the off-plane
velocity, so streamlines and speed are approximate, while fixed points are solved in
full N-D and are exact. Plotly streamtubes (interactive_field_3d) give the full 3D view.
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


# ──────────────────────────────────────────────────────────────────────────────
# per-mode activity of a trajectory
# ──────────────────────────────────────────────────────────────────────────────
def mode_variances(traj, net, verbose=True, inert_rel=0.05):
    """Per-mode activity of a trajectory, measured as the variance of its kappa coordinates.
    Flags near-inert modes and picks the busiest 2-plane. inert_rel: a mode counts as 'active'
    if its variance is >= inert_rel * the busiest mode's."""


    M, _, N = dyn.extract_connectivity(net)
    X = np.asarray(dyn._np(traj)).reshape(-1, M.shape[0])   # (T*, N)
    kappa_var = dyn.project(X, M).var(axis=0)               # (R,)
    rel = kappa_var / (kappa_var.max() + 1e-300)
    active = np.where(rel >= inert_rel)[0]
    dominant_plane = tuple(np.argsort(kappa_var)[::-1][:2])
    if verbose:
        print(f"per-mode activity over {X.shape[0]} states (R={len(kappa_var)}):")
        for r in range(len(kappa_var)):
            tag = " (near-inert)" if rel[r] < inert_rel else ""
            print(f"  mode {r+1}: kappa_var={kappa_var[r]:.4e}  rel={rel[r]:.3f}{tag}")
        print(f"  active: {[int(a)+1 for a in active]} | dominant 2-plane: "
              f"{dominant_plane[0]+1},{dominant_plane[1]+1}")
    return dict(kappa_var=kappa_var, active=active, dominant_plane=dominant_plane)


# ──────────────────────────────────────────────────────────────────────────────
# quick numpy Euler rollout (handy when you don't have a recorded trajectory)
# ──────────────────────────────────────────────────────────────────────────────
def simulate_numpy(net, I=None, x0=None, n_steps=250, n_inits=8, alpha=None, seed=0):
    """
    Euler-roll the network's numpy velocity from random inits under a frozen drive I.
    Returns (n_inits, n_steps, N) — a real trajectory of the same system, for when you
    don't have a recorded one.
    """
    M, N_mat, N = dyn.extract_connectivity(net)
    nonlin = dyn.net_nonlin(net)
    if alpha is None:
        alpha = float(getattr(net, "alpha", 0.2))
    I = np.zeros(N) if I is None else np.asarray(I, dtype=float)
    rng = np.random.default_rng(seed)
    if x0 is None:
        x0 = rng.standard_normal((n_inits, N)) * 0.5
    x = np.asarray(x0, dtype=float)
    traj = np.zeros((x.shape[0], n_steps, N))
    for t in range(n_steps):
        x = x + alpha * dyn.velocity(x, M, N_mat, N, I, nonlin)
        traj[:, t, :] = x
    return traj


# ──────────────────────────────────────────────────────────────────────────────
# a 2D flow-field slice of the reduced dynamics
# ──────────────────────────────────────────────────────────────────────────────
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


# ──────────────────────────────────────────────────────────────────────────────
# 3D scatter of the fixed points
# ──────────────────────────────────────────────────────────────────────────────
def plot_fixed_points_3d(fps, dims=(0, 1, 2), ax=None, title="fixed points (kappa space)"):
    """
    3D scatter of all fixed points, marked by kind (stable / saddle-k / source); a star
    flags spirals (complex eigenvalues). Uses the first three kappa dims by default; pass
    dims=(0,1) for a rank-2 net to get a 2D plot instead. Returns the axis.
    """
    if len(fps) == 0:
        print("plot_fixed_points_3d: no fixed points to plot")
        return None
    R = len(fps[0].kappa)
    three_d = R >= 3 and len(dims) == 3

    if ax is None:
        fig = plt.figure(figsize=(6, 5.5))
        ax = fig.add_subplot(111, projection="3d" if three_d else None)

    seen_labels = set()
    for fp in fps:
        base = _kind_base(fp.kind)
        style = _KIND_STYLE[base]
        # label saddles by index; avoid duplicate legend entries
        lbl = fp.kind if fp.kind not in seen_labels else None
        seen_labels.add(fp.kind)
        marker = "*" if fp.spiral else "o"
        size = 240 if fp.spiral else 110
        coords = [fp.kappa[d] for d in dims]
        ax.scatter(*coords, marker=marker, s=size,
                   facecolor=style["facecolor"], edgecolor=style["edgecolor"],
                   linewidths=1.6, label=lbl, depthshade=False if three_d else None)

    ax.set_xlabel(fr"$\kappa_{{{dims[0]+1}}}$")
    ax.set_ylabel(fr"$\kappa_{{{dims[1]+1}}}$")
    if three_d:
        ax.set_zlabel(fr"$\kappa_{{{dims[2]+1}}}$")
    ax.set_title(title + "   (★ = spiral / complex eigenvalues)", fontsize=10)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    return ax


# ──────────────────────────────────────────────────────────────────────────────
# interactive 3D explorer (Plotly streamtubes + fixed-point glyphs). streamtubes trace
# the flow continuously, so they show spiral structure better than discrete arrows.
# ──────────────────────────────────────────────────────────────────────────────
_INTERACTIVE_COLORS = {"stable": "green", "saddle": "orange", "source": "red"}


def interactive_field_3d(net, dims=(0, 1, 2), I=None, fps=None, grid=11,
                         seed_res=5, lim=None, html_path=None, sizeref=0.4,
                         colorscale="Viridis", trajectories=None, traj_labels=None,
                         tube_opacity=1.0, traj_widths=None, traj_opacities=None):
    """
    Interactive 3D view of the reduced kappa-flow with Plotly streamtubes plus fixed-point
    glyphs. Streamtubes integrate the field continuously, so spiral in/out-flow reads clearly.

    net       : LowRankRNN (rank R >= 3)
    dims      : which three kappa axes to render; further modes (R>3) held at 0.
    I         : (N,) frozen drive; None -> zero.
    fps       : precomputed fixed points; None -> find them.
    grid      : field-sampling resolution per axis.
    seed_res  : streamline seed grid is seed_res**3 tubes.
    lim       : (lo, hi) box for all three axes; None -> auto-pad around the fixed points.
    html_path : if given, write a self-contained HTML (opens offline).
    Returns the plotly Figure.
    """
    import plotly.graph_objects as go

    M, N_mat, N = dyn.extract_connectivity(net)
    R = M.shape[1]
    if R < 3 or len(dims) != 3:
        raise ValueError("interactive_field_3d needs R>=3 and three dims; use plot_field for R=2")
    Ginv = dyn.gram_inv(M)
    nonlin = dyn.net_nonlin(net)
    I = np.zeros(N) if I is None else np.asarray(I, dtype=float)
    if fps is None:
        fps = dyn.find_fixed_points(net, I=I)

    # axis limits: auto-pad around the fixed points, else a default box
    if lim is None:
        if fps:
            Kfp = np.array([fp.kappa for fp in fps])[:, list(dims)]
            lo, hi = Kfp.min(0), Kfp.max(0)
            c, half = (lo + hi) / 2, np.maximum((hi - lo) / 2 * 1.8, 0.5)
            lims = [(c[k] - half[k], c[k] + half[k]) for k in range(3)]
        else:
            lims = [(-2.0, 2.0)] * 3
    else:
        lims = [tuple(lim)] * 3

    # sample the reduced kappa-velocity on a 3D grid (streamtubes interpolate it)
    axes_lin = [np.linspace(*lims[k], grid) for k in range(3)]
    G0, G1, G2 = np.meshgrid(*axes_lin, indexing="ij")
    Kgrid = np.zeros((grid ** 3, R))
    Kgrid[:, dims[0]] = G0.ravel()
    Kgrid[:, dims[1]] = G1.ravel()
    Kgrid[:, dims[2]] = G2.ravel()
    Kdot = dyn.reduced_velocity(Kgrid, M, N_mat, N, I, Ginv, nonlin)
    U, V, W = Kdot[:, dims[0]], Kdot[:, dims[1]], Kdot[:, dims[2]]

    # streamline seed points: a coarse volumetric sub-grid spanning the box
    seeds = [np.linspace(lims[k][0] + 0.1 * (lims[k][1] - lims[k][0]),
                         lims[k][1] - 0.1 * (lims[k][1] - lims[k][0]), seed_res)
             for k in range(3)]
    S0, S1, S2 = np.meshgrid(*seeds, indexing="ij")

    fig = go.Figure()
    fig.add_trace(go.Streamtube(
        x=G0.ravel(), y=G1.ravel(), z=G2.ravel(), u=U, v=V, w=W,
        starts=dict(x=S0.ravel(), y=S1.ravel(), z=S2.ravel()),
        sizeref=sizeref, colorscale=colorscale, showscale=True,
        colorbar=dict(title="|kdot|"),
        maxdisplayed=3000, opacity=tube_opacity,
    ))

    # fixed-point glyphs: colour by kind, diamond = spiral, hover shows eigenvalues
    for base in ("stable", "saddle", "source"):
        pts = [fp for fp in fps if _kind_base(fp.kind) == base]
        if not pts:
            continue
        fig.add_trace(go.Scatter3d(
            x=[p.kappa[dims[0]] for p in pts], y=[p.kappa[dims[1]] for p in pts],
            z=[p.kappa[dims[2]] for p in pts], mode="markers", name=base,
            marker=dict(size=[9 if p.spiral else 6 for p in pts],
                        color=_INTERACTIVE_COLORS[base],
                        symbol=["diamond" if p.spiral else "circle" for p in pts],
                        line=dict(width=1, color="black")),
            text=[f"{p.kind}{' · spiral' if p.spiral else ''}<br>eig={np.round(p.eigvals, 3)}"
                  for p in pts],
            hoverinfo="text+name",
        ))

    # optional trajectory overlays (kappa paths, each (T, R)); start = circle, end = diamond
    if trajectories is not None:
        traj_colors = ["black", "magenta", "cyan", "lime", "orange", "yellow"]
        for ti, traj in enumerate(trajectories):
            K = np.asarray(traj)
            if K.ndim != 2 or K.shape[1] <= max(dims):
                raise ValueError("each trajectory must be (T, R) with R > max(dims)")
            name = (traj_labels[ti] if traj_labels is not None and ti < len(traj_labels)
                    else f"trajectory {ti + 1}")
            col = traj_colors[ti % len(traj_colors)]
            width = (traj_widths[ti] if traj_widths is not None and ti < len(traj_widths) else 6)
            op    = (traj_opacities[ti] if traj_opacities is not None and ti < len(traj_opacities) else 1.0)
            fig.add_trace(go.Scatter3d(
                x=K[:, dims[0]], y=K[:, dims[1]], z=K[:, dims[2]],
                mode="lines", name=name, opacity=op, line=dict(width=width, color=col)))
            fig.add_trace(go.Scatter3d(
                x=[K[0, dims[0]], K[-1, dims[0]]], y=[K[0, dims[1]], K[-1, dims[1]]],
                z=[K[0, dims[2]], K[-1, dims[2]]], mode="markers", name=f"{name} ends",
                showlegend=False,
                marker=dict(size=[5, 7], color=col, symbol=["circle", "diamond"],
                            line=dict(width=1, color="black"))))

    fig.update_layout(
        title="interactive reduced flow (streamtubes) + fixed points  "
              "(♦ = spiral / complex eigenvalues)",
        scene=dict(xaxis_title=f"κ{dims[0]+1}", yaxis_title=f"κ{dims[1]+1}",
                   zaxis_title=f"κ{dims[2]+1}"),
    )
    if html_path:
        # full_html + embedded plotly.js => self-contained file, opens offline
        fig.write_html(html_path, include_plotlyjs=True, full_html=True)
        print(f"wrote standalone HTML -> {html_path}")
    return fig



# ──────────────────────────────────────────────────────────────────────────────
# state-space PCA: project neuron-space trajectories (pre-activation h) onto the top PCs.
# which conditions you feed sets the PCs: mode="pairs" (all (s1,s2) trials) -> decision
# geometry; mode="stim1" (one per level, stim1-only) -> memory manifold.
# ──────────────────────────────────────────────────────────────────────────────
def latent_pca(net, levels, dt, timings, mode="pairs", epoch="all",
               k=2, noise_std_h=0.0, delay_ms=None):
    """
    State-space PCA over conditions. Returns a dict with pcs (N,k), mean (N,), var_ratio,
    conds [(label, scores (t,k)) ...] and M (N,R).
    mode="pairs": every (s1,s2) full trial (decision geometry).
    mode="stim1": each level, stim1-only (memory manifold).
    epoch: "all" or an epoch key ("delay", "decision"). Noise-off by default.
    """
    import torch
    from . import structured_analysis as sa
    M, _, N = dyn.extract_connectivity(net)
    dev = next(net.parameters()).device
    was, old = net.training, getattr(net, "noise_std_h", 0.0)
    net.eval(); net.noise_std_h = noise_std_h
    segs, labels = [], []
    with torch.no_grad():
        if mode == "stim1":
            for s in levels:
                x, ep = sa.stim1_only_input(s, dt, timings, delay_ms)
                a, b = (0, ep["delay_end"]) if epoch == "all" else (ep["stim1_end"], ep["delay_end"])
                _, tr = net(x.to(dev), return_dynamics=True)
                segs.append(tr[0].cpu().numpy()[a:b]); labels.append(dict(s1=s, s2=s, same=True))
        elif mode == "pairs":
            for s1 in levels:
                for s2 in levels:
                    x, ep = sa.full_trial_input(s1, s2, dt, timings)
                    a, b = (0, ep["T"]) if epoch == "all" else ep[epoch]
                    _, tr = net(x.to(dev), return_dynamics=True)
                    segs.append(tr[0].cpu().numpy()[a:b])
                    labels.append(dict(s1=s1, s2=s2, same=(s1 == s2)))
        else:
            raise ValueError("mode must be 'stim1' or 'pairs'")
    net.noise_std_h = old
    if was:
        net.train()

    X = np.vstack(segs); mean = X.mean(0); Xc = X - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    pcs = Vt[:k].T
    var_ratio = (S ** 2) / (S ** 2).sum()
    conds = [(lab, (seg - mean) @ pcs) for lab, seg in zip(labels, segs)]
    return dict(pcs=pcs, mean=mean, var_ratio=var_ratio, conds=conds, M=M)


def plot_latent_pca(net, levels, dt, timings, mode="pairs", fps=None, ax=None,
                    mark="end", **kw):
    """
    Full-trajectory PCA of all (s1,s2) conditions: each trajectory a line (same vs different
    styled apart), decision-time state marked, zero-drive fixed points overlaid in the same
    frame. Axes report variance explained; title reports PC3's share.
    """
    out = latent_pca(net, levels, dt, timings, mode=mode, **kw)
    pcs, mean, vr, conds, M = (out[x] for x in ("pcs", "mean", "var_ratio", "conds", "M"))
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 6))
    for lab, Z in conds:
        same = lab["same"]
        col = "crimson" if same else "steelblue"
        lw, al, zo = (2.4, 0.95, 4) if same else (0.8, 0.35, 2)
        ax.plot(Z[:, 0], Z[:, 1], color=col, lw=lw, alpha=al, zorder=zo)
        if mark == "end":
            ax.scatter(Z[-1, 0], Z[-1, 1], color=col, s=(55 if same else 16),
                       edgecolor="k", linewidths=0.4, zorder=(6 if same else 3))
    if fps is None:
        fps = dyn.find_fixed_points(net, I=None)
    for fp in fps:
        z = (M @ fp.kappa - mean) @ pcs
        face = {"stable": "white", "source": "black"}.get(_kind_base(fp.kind), "0.6")
        ax.scatter(z[0], z[1], marker="*" if fp.spiral else "o", s=210,
                   facecolor=face, edgecolor="k", linewidths=1.5, zorder=7)
    ax.plot([], [], color="crimson", lw=2.4, label="same (x1=x2)")
    ax.plot([], [], color="steelblue", lw=1.2, label="different")
    ax.scatter([], [], marker="o", facecolor="white", edgecolor="k", label="fixed point")
    ax.set_xlabel(f"PC1 ({vr[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({vr[1]*100:.0f}%)")
    ax.set_title("decision-geometry PCA — full trajectories, all (s1,s2)\n"
                 f"PC3 = {vr[2]*100:.1f}%   |   top-2 = {vr[:2].sum()*100:.0f}%", fontsize=9)
    ax.legend(fontsize=7, loc="best"); ax.spines[["top", "right"]].set_visible(False)
    return ax, out


def plot_trial_pca(net, trials, levels, dt, timings, basis_mode="pairs",
                   fps=None, axes=None, k=2, noise_std_h=0.0, boundary=True):
    """
    Show how the net solves example `trials` = [(s1,s2), ...] in 2D. The PC basis is fit once
    on the `levels` ensemble (mode=basis_mode), then each trial is projected into it and drawn
    epoch-colored (fixation->stim1->delay->stim2->decision), with start, decision-time state,
    and the zero-drive fixed points overlaid. Returns (axes, out).
    """
    import torch
    from . import structured_analysis as sa
    out = latent_pca(net, levels, dt, timings, mode=basis_mode, epoch="all", k=k,
                     noise_std_h=noise_std_h)
    pcs, mean, vr, M = out["pcs"], out["mean"], out["var_ratio"], out["M"]
    if fps is None:
        fps = dyn.find_fixed_points(net, I=None)
    fp_z = [((M @ fp.kappa - mean) @ pcs, fp) for fp in fps]

    dev = next(net.parameters()).device
    was, old = net.training, getattr(net, "noise_std_h", 0.0)
    net.eval(); net.noise_std_h = noise_std_h
    if axes is None:
        _, axes = plt.subplots(1, len(trials), figsize=(5.2 * len(trials), 5), squeeze=False)
        axes = axes[0]
    readouts = {}
    ep_order = ["fixation", "stim1", "delay", "stim2", "decision"]
    ep_col = {"fixation": "0.6", "stim1": "tab:blue", "delay": "black",
              "stim2": "tab:green", "decision": "crimson"}
    with torch.no_grad():
        for ax, (s1, s2) in zip(axes, trials):
            x, ep = sa.full_trial_input(s1, s2, dt, timings)
            o_full, tr = net(x.to(dev), return_dynamics=True)
            d0, d1 = ep["decision"]
            val = float(o_full[0, d0:d1, 0].mean())          # readout over the decision window
            readouts[(s1, s2)] = val
            Z = (tr[0].cpu().numpy() - mean) @ pcs
            spans = {"fixation": (0, ep["stim1"][0]), "stim1": ep["stim1"], "delay": ep["delay"],
                     "stim2": ep["stim2"], "decision": ep["decision"]}
            for name in ep_order:
                a, b = spans[name]
                ax.plot(Z[a:b, 0], Z[a:b, 1], color=ep_col[name], lw=2.5, label=name, zorder=4)
            ax.scatter(Z[0, 0], Z[0, 1], c="k", s=30, zorder=6)
            ax.scatter(Z[-1, 0], Z[-1, 1], marker="*", c="gold", edgecolor="k", s=180, zorder=8)
            for z, fp in fp_z:
                face = {"stable": "white", "source": "black"}.get(_kind_base(fp.kind), "0.6")
                ax.scatter(z[0], z[1], marker="*" if fp.spiral else "o", s=150, facecolor=face,
                           edgecolor="k", linewidths=1.2, zorder=5, alpha=0.9)
            if boundary:                       # readout decision boundary (reconstructed in PC space)
                plot_readout_boundary_pca(net, ax, pcs, mean)
            truth = "SAME" if s1 == s2 else "DIFFERENT"
            pred = "SAME" if val > 0 else "DIFFERENT"
            ax.set_title(f"x1={s1:g}, x2={s2:g}  ({truth})\n"
                         f"readout={val:+.2f} -> {pred} {'OK' if pred==truth else 'WRONG'}", fontsize=9)
            ax.set_xlabel(f"PC1 ({vr[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({vr[1]*100:.0f}%)")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=6, loc="best", framealpha=0.9)
    net.noise_std_h = old
    if was:
        net.train()
    out["readouts"] = readouts
    return axes, out


def plot_trial_delays(net, trial, delays_ms, levels, dt, timings, basis_mode="pairs",
                      fps=None, noise_std_h=0.0, axes=None):
    """
    Trace one trial at several delay durations (delays_ms) to see how the solution depends on
    delay length. Left: top-2 PC trajectories (basis fit on `levels`), colored by delay — the
    delay segment parks at the memory fixed point, so longer delays overlay. Right: readout(t)
    per delay — the decision forms after stim2 and holds, just shifted later. Returns (axes, out).
    """
    import torch
    from . import structured_analysis as sa
    out = latent_pca(net, levels, dt, timings, mode=basis_mode, epoch="all", noise_std_h=noise_std_h)
    pcs, mean, vr, M = out["pcs"], out["mean"], out["var_ratio"], out["M"]
    if fps is None:
        fps = dyn.find_fixed_points(net, I=None)
    dev = next(net.parameters()).device
    was, old = net.training, getattr(net, "noise_std_h", 0.0)
    net.eval(); net.noise_std_h = noise_std_h
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 5))
    axT, axR = axes
    cmap = plt.get_cmap("viridis"); s1, s2 = trial
    with torch.no_grad():
        for i, D in enumerate(delays_ms):
            tm = {**timings, "delay_duration_max": D, "delay_duration_min": D}   # fixed delay = D
            x, ep = sa.full_trial_input(s1, s2, dt, tm)
            o_t, tr = net(x.to(dev), return_dynamics=True)
            Z = (tr[0].cpu().numpy() - mean) @ pcs
            col = cmap(i / max(1, len(delays_ms) - 1))
            axT.plot(Z[:, 0], Z[:, 1], color=col, lw=2, label=f"{D} ms", zorder=4)
            axT.scatter(Z[-1, 0], Z[-1, 1], color=col, marker="*", s=130, edgecolor="k", zorder=6)
            o = o_t[0, :, 0].cpu().numpy(); t = np.arange(len(o)) * dt
            axR.plot(t, o, color=col, lw=2, label=f"{D} ms")
    net.noise_std_h = old
    if was:
        net.train()
    for fp in fps:
        z = (M @ fp.kappa - mean) @ pcs
        axT.scatter(z[0], z[1], marker="*" if fp.spiral else "o", s=160,
                    facecolor={"stable": "white", "source": "black"}.get(_kind_base(fp.kind), "0.6"),
                    edgecolor="k", linewidths=1.3, zorder=5)
    truth = "SAME" if s1 == s2 else "DIFFERENT"
    axT.set_xlabel(f"PC1 ({vr[0]*100:.0f}%)"); axT.set_ylabel(f"PC2 ({vr[1]*100:.0f}%)")
    axT.set_title(f"trial (x1={s1:g}, x2={s2:g}, {truth}) across delays — PC trajectories", fontsize=9)
    axT.legend(fontsize=7, title="delay"); axT.spines[["top", "right"]].set_visible(False)
    axR.axhline(0, color="0.7", lw=1)
    axR.set_xlabel("time (ms)"); axR.set_ylabel("readout output")
    axR.set_title("readout(t): decision forms after stim2, holds regardless of delay", fontsize=9)
    axR.legend(fontsize=7, title="delay"); axR.spines[["top", "right"]].set_visible(False)
    return axes, out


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


def plot_pair_endpoints(net, levels, dt, timings, plane=(0, 1), ax=None, xlim=None, ylim=None,
                        res=160, field=True, boundary=True, noise_std_h=0.0, annotate=False):
    """
    Scatter the decision-time endpoint (mean over the decision window) of every (s1,s2) pair in
    `levels`, projected into the (kappa_i, kappa_j) plane, over the zero-drive flow field and
    readout boundary. color = s1, marker = s2 (two legends); same pairs (s1==s2) get a black
    edge. Noise-off by default. Returns (ax, endpoints dict {(s1,s2): (x,y)}).
    """
    import torch
    from matplotlib.lines import Line2D
    from . import structured_analysis as sa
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


def plot_readout_boundary_pca(net, ax, pcs, mean, xlim=None, ylim=None, res=160,
                              shade=True, color="magenta", label=False):
    """
    Readout boundary inside a PCA panel: reconstruct h = mean + z1*PC1 + z2*PC2 over a grid and
    contour W_out . phi(h) = 0. Approximate (drops off-PC variance) but fine when the top-2 PCs
    hold most of it. pcs = (N,k) axes, mean = (N,).
    """
    _, _, N = dyn.extract_connectivity(net); nonlin = dyn.net_nonlin(net)
    wout = dyn._np(net.W_out).reshape(N, -1)[:, 0]
    if xlim is None: xlim = ax.get_xlim()
    if ylim is None: ylim = ax.get_ylim()
    xs = np.linspace(*xlim, res); ys = np.linspace(*ylim, res); X, Y = np.meshgrid(xs, ys)
    Zc = np.stack([X.ravel(), Y.ravel()], axis=1)              # (res*res, 2)
    H = mean[None, :] + Zc @ pcs[:, :2].T                      # reconstruct states (res*res, N)
    out = (dyn.phi(H, nonlin) @ wout).reshape(res, res)
    if shade:
        ax.contourf(X, Y, out, levels=[out.min() - 1, 0.0, out.max() + 1],
                    colors=["tab:blue", "tab:green"], alpha=0.08, zorder=0)
    ax.contour(X, Y, out, levels=[0.0], colors=color, linewidths=2, zorder=3)
    if label:
        ax.plot([], [], color=color, lw=2, label="readout = 0")
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    return ax
