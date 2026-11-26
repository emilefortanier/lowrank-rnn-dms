"""
structured_analysis.py — Step 6 behavioural + latent probes for structured-mode DMS.

Three complementary figures (each isolates a different thing; none replaces another):
  1. stim1-only end-of-delay kappa vs stimulus level s   -> memory-trace smoothness
  2. full-trial distance-accuracy curve                   -> behavioural generalization
  3. Dubreuil-style 5-epoch trajectory + flow field       -> mechanism

D=1-specific: a stimulus level s IS the scalar input, written directly into a single
input channel (no encoding vector, no multiplication, no scalar->D-vector rule). If you
move to D>1 later, build the input vectors yourself; this code assumes one channel.

Built on dynamics.py (Gram kappa projection) + the LowRankRNN model. torch is used only
to run the network; the kappa math stays in dynamics.py.
"""
from math import floor

import numpy as np
import torch
import matplotlib.pyplot as plt

from . import dynamics as dyn


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1 — stim1-only end-of-delay kappa vs stimulus level
#   Protocol (per user): fixation -> stim1(s) -> delay, NO stim2, NO decision.
#   Read kappa as a short average over the final `avg_last` delay timesteps (the
#   landscape is fixed during delay since I=0, but the trajectory is still relaxing
#   onto its attractor early on, so we average near the end). One deterministic
#   trajectory per level (hidden noise disabled) unless noise is explicitly wanted.
# ──────────────────────────────────────────────────────────────────────────────
def stim1_only_input(level, dt, timings, delay_ms=None):
    """
    Build a single (1, T, 1) stim1-only probe input for a scalar `level`.
    D=1: the scalar `level` is written directly into the single channel of the stim1
    window; fixation and delay are zero.
    Returns (x, epochs) where epochs marks the discrete window boundaries.
    """
    fix_d = floor(timings["fixation_duration"] / dt)
    stim1_d = floor(timings["stim1_duration_max"] / dt)
    delay_d = floor((timings["delay_duration_max"] if delay_ms is None else delay_ms) / dt)
    T = fix_d + stim1_d + delay_d

    x = torch.zeros(1, T, 1)   # first one acts as batch of 1
    x[0, fix_d:fix_d + stim1_d, 0] = float(level)          # scalar level, single channel
    epochs = dict(fix_d=fix_d, stim1_d=stim1_d, delay_d=delay_d, T=T,
                  stim1_begin=fix_d, stim1_end=fix_d + stim1_d, delay_end=T)
    return x, epochs


@torch.no_grad()
def end_of_delay_kappa(net, levels, dt, timings, avg_last=5, delay_ms=None, noise_std_h=0.0):
    """
    Return K of shape (len(levels), R): the Gram kappa averaged over the final
    `avg_last` delay timesteps of a stim1-only trial, for each level in `levels`.
    Hidden noise is set to `noise_std_h` for the probe (0 => deterministic) and restored.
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
        x, _ = stim1_only_input(s, dt, timings, delay_ms)
        _, traj = net(x.to(device), return_dynamics=True)          # (1, T, N) pre-activations
        h = traj[0].detach().cpu().numpy()
        K[i] = dyn.project(h[-avg_last:], M, Ginv).mean(axis=0)     # avg last few delay steps
    net.noise_std_h = old_noise
    if was_training:
        net.train()
    return K


def plot_kappa_vs_level(net, train_levels, heldout_levels, extrap_levels,
                        dt, timings, avg_last=5, delay_ms=None, axes=None):
    """
    Centerpiece diagnostic: end-of-delay kappa_r vs stimulus level s, one panel per mode,
    with trained / held-out(interp) / extrapolation points distinguished.
      smooth continuation through held-out & +/-4 extrapolation  => abstraction
      step / flatten / saturation                                 => lookup table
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


# ──────────────────────────────────────────────────────────────────────────────
# Figure 2 — full-trial distance-accuracy curve
#   Real same/different judgment (stim1 + stim2 + decision) as a function of |s1 - s2|,
#   with pairs split by whether they involve only trained levels vs held-out / extrapolation
#   levels. This is the primary BEHAVIOURAL result and depends on both stimuli.
# ──────────────────────────────────────────────────────────────────────────────
def full_trial_input(s1, s2, dt, timings):
    """Build a single (1, T, 1) full-trial input (fixation->stim1->delay->stim2->decision).
    D=1: each scalar level is written directly into the single channel of its window."""
    fix_d = floor(timings["fixation_duration"] / dt)
    stim1_d = floor(timings["stim1_duration_max"] / dt)
    delay_d = floor(timings["delay_duration_max"] / dt)
    stim2_d = floor(timings["stim2_duration_max"] / dt)
    dec_d = floor(timings["decision_duration"] / dt)
    T = fix_d + stim1_d + delay_d + stim2_d + dec_d

    x = torch.zeros(1, T, 1)
    s1b, s1e = fix_d, fix_d + stim1_d
    s2b, s2e = s1e + delay_d, s1e + delay_d + stim2_d
    x[0, s1b:s1e, 0] = float(s1)                            # scalar level, single channel
    x[0, s2b:s2e, 0] = float(s2)
    epochs = dict(fix_d=fix_d, stim1=(s1b, s1e), delay=(s1e, s2b), stim2=(s2b, s2e),
                  decision=(s2e, T), T=T)
    return x, epochs


@torch.no_grad()
def trial_decision(net, s1, s2, dt, timings, noise_std_h=0.0):
    """Return the signed decision value (mean readout over the decision window) for one trial."""
    device = next(net.parameters()).device
    old_noise = getattr(net, "noise_std_h", 0.0)
    was_training = net.training
    net.eval(); net.noise_std_h = noise_std_h
    x, ep = full_trial_input(s1, s2, dt, timings)
    out = net(x.to(device))                          # (1, T, 1)
    d0, d1 = ep["decision"]
    val = out[0, d0:d1, 0].mean().item()
    net.noise_std_h = old_noise
    if was_training:
        net.train()
    return val


def distance_accuracy(net, level_pools, dt, timings, noise_std_h=0.0):
    """
    Sweep all ordered (s1, s2) pairs and score the real same/different judgment
    (same iff s1==s2, exact match), grouped by |s1-s2| and by pair provenance.

    level_pools : dict with keys "train", "interp", "extrap" -> lists of levels.
    A pair is "train" only if BOTH levels are trained; otherwise it is labelled by the
    most out-of-distribution level involved (interp < extrap).
    Returns dict: provenance -> {distance: accuracy}, plus a flat records list.
    """
    train = set(level_pools.get("train", []))
    interp = set(level_pools.get("interp", []))
    extrap = set(level_pools.get("extrap", []))
    all_levels = sorted(train | interp | extrap)

    def prov(a, b):
        if a in extrap or b in extrap:
            return "extrap"
        if a in interp or b in interp:
            return "interp"
        return "train"

    records = []  # (provenance, distance, correct)
    for s1 in all_levels:
        for s2 in all_levels:
            val = trial_decision(net, s1, s2, dt, timings, noise_std_h)
            decision_same = val > 0                       # readout>0 => "same"
            truth_same = (s1 == s2)
            correct = (decision_same == truth_same)
            records.append((prov(s1, s2), round(abs(s1 - s2), 6), bool(correct)))

    out = {}
    for p in ("train", "interp", "extrap"):
        by_d = {}
        for (pp, d, c) in records:
            if pp != p:
                continue
            by_d.setdefault(d, []).append(c)
        out[p] = {d: float(np.mean(v)) for d, v in sorted(by_d.items())}
    return out, records


def plot_distance_accuracy(net, level_pools, dt, timings, noise_std_h=0.0, ax=None):
    """Plot accuracy vs |s1-s2|, one line per provenance (train / interp / extrap)."""
    curves, _ = distance_accuracy(net, level_pools, dt, timings, noise_std_h)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    style = {"train": ("k", "o", "trained pairs"),
             "interp": ("tab:orange", "s", "interp (held-out)"),
             "extrap": ("tab:red", "^", "extrapolation")}
    for p, (col, mk, lbl) in style.items():
        d = curves.get(p, {})
        if not d:
            continue
        xs = sorted(d.keys())
        ax.plot(xs, [d[x] for x in xs], "-", marker=mk, color=col, label=lbl)
    ax.axhline(0.5, color="0.6", ls="--", lw=1, label="chance")
    ax.set_xlabel(r"stimulus distance $|s_1 - s_2|$")
    ax.set_ylabel("same/different accuracy")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return ax, curves


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3 — Dubreuil-style 5-epoch trajectory + flow field (mechanism)
#   For a representative (s1, s2), overlay the actual kappa trajectory on the reduced
#   flow field, epoch by epoch. The FROZEN drive I differs per epoch (D=1):
#     fixation/delay/decision -> I = 0 ; stim1 -> I = s1 * W_in[0] ; stim2 -> I = s2 * W_in[0].
#   Uses dynamics_plots.plot_field for the field and dynamics.project for the trajectory.
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def trial_kappa_trajectory(net, s1, s2, dt, timings, noise_std_h=0.0):
    """Run a full trial and return (kappa_traj (T,R), epochs, per-epoch frozen-drive I)."""
    from . import dynamics as _dyn
    M, _, N = _dyn.extract_connectivity(net)
    Ginv = _dyn.gram_inv(M)
    device = next(net.parameters()).device
    old_noise = getattr(net, "noise_std_h", 0.0); was_training = net.training
    net.eval(); net.noise_std_h = noise_std_h
    x, ep = full_trial_input(s1, s2, dt, timings)
    _, traj = net(x.to(device), return_dynamics=True)
    h = traj[0].detach().cpu().numpy()                 # (T, N)
    net.noise_std_h = old_noise
    if was_training:
        net.train()
    kappa = _dyn.project(h, M, Ginv)                   # (T, R)
    win = _dyn._np(net.W_in)[0]                         # (N,) — the single input row (D=1)
    drives = {"fixation": np.zeros(N),
              "stim1": s1 * win,
              "delay": np.zeros(N),
              "stim2": s2 * win,
              "decision": np.zeros(N)}
    return kappa, ep, drives


def plot_trial_epochs(net, s1, s2, dt, timings, plane=(0, 1),
                      xlim=(-3, 3), ylim=(-3, 3), res=32, grid_points=5,
                      noise_std_h=0.0, axes=None):
    """
    5-epoch mechanism figure: the reduced flow field with the correct frozen drive for
    each epoch, and the actual kappa trajectory segment for that epoch overlaid (with the
    prior path dashed). Mirrors Dubreuil's dms.plot_trial_epochs for the structured task.

    Fixed points are computed once per DISTINCT drive (fixation/delay/decision all share
    I=0, so only the 3 unique drives are searched, not 5), then passed into plot_field.
    """
    from . import dynamics_plots as dplt
    kappa, ep, drives = trial_kappa_trajectory(net, s1, s2, dt, timings, noise_std_h)
    order = ["fixation", "stim1", "delay", "stim2", "decision"]
    spans = {"fixation": (0, ep["fix_d"]), "stim1": ep["stim1"], "delay": ep["delay"],
             "stim2": ep["stim2"], "decision": ep["decision"]}
    i, j = plane

    # precompute fixed points once per unique drive vector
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
        dplt.plot_field(net, plane=plane, I=drives[name], xlim=xlim, ylim=ylim, res=res,
                        ax=ax, fps=fps_by_epoch[name], add_fixed_points=True,
                        title=f"{name}  (s1={s1}, s2={s2})")
        a, b = spans[name]
        ax.plot(kappa[:b, i], kappa[:b, j], color="red", ls="--", lw=1.5, alpha=0.5, zorder=4)  # prior
        ax.plot(kappa[a:b, i], kappa[a:b, j], color="red", lw=3, zorder=5)                       # current
        ax.scatter(kappa[a, i], kappa[a, j], c="red", s=40, marker="o", zorder=6)
        ax.scatter(kappa[b - 1, i], kappa[b - 1, j], c="yellow", edgecolor="k", s=70, marker="*", zorder=6)
    return axes, kappa


# ──────────────────────────────────────────────────────────────────────────────
# Confusion breakdown — full-trial accuracy for every (s1, s2) pair
#   Same trial structure and exact-match labelling as eval_structured, but scored
#   PER PAIR (not aggregated) so you can see where errors concentrate.
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def pairwise_accuracy(net, levels, dt, timings, n_trials_per_pair=20,
                      noise_std_h=None, noise_std_x=0.0, device=None, seed=0):
    """
    Full-trial same/different accuracy for every ordered (s1, s2) pair from `levels`.

    Trial = fixation -> stim1(s1) -> delay -> stim2(s2) -> decision (same structure
    full_trial_input / eval_structured use). Exact-match labels: same iff s1 == s2.
    Each pair is run `n_trials_per_pair` times and averaged, because hidden noise makes
    a single trial unreliable.

    noise_std_h : if not None, temporarily set net.noise_std_h for the probe (restored after).
                  None -> use the net's current value (0 for a freshly-loaded checkpoint ->
                  deterministic, so n_trials_per_pair is then redundant). Pass e.g. the training
                  noise to score the noisy operating regime.
    noise_std_x : Gaussian input noise added per trial (0 matches eval_structured's default).

    Returns (acc_matrix, levels), acc_matrix[i, j] = accuracy on (s1=levels[i], s2=levels[j]).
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
            x1, ep = full_trial_input(s1, s2, dt, timings)          # (1, T, 1) clean input
            x = x1.repeat(n_trials_per_pair, 1, 1)                   # (B, T, 1)
            if noise_std_x:
                x = x + noise_std_x * torch.randn(x.shape, generator=g)
            out = net(x.to(device))                                 # (B, T, 1)
            d0, d1 = ep["decision"]
            dec = out[:, d0:d1, 0].mean(dim=1)                      # (B,) signed readout
            correct = (dec > 0) == (s1 == s2)                       # >0 => "same"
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
    Heatmap of pairwise_accuracy: s1 (rows) x s2 (cols), colour = accuracy in [0, 1],
    with the diagonal (the "same" trials) outlined in red. Cells are annotated with their
    accuracy when the level set is small enough (`annotate=None` -> auto if L <= 12).

    Also prints/returns two summaries:
      * accuracy grouped by |s1 - s2|  (does discrimination improve with the gap?)
      * accuracy split by sign branch  (both-neg / crosses-zero / both-pos)

    Returns (ax, matrix, levels, summaries).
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

    # summary 1: accuracy by |s1 - s2|
    by_gap = {}
    for i, s1 in enumerate(levels):
        for j, s2 in enumerate(levels):
            by_gap.setdefault(round(abs(s1 - s2), 6), []).append(mat[i, j])
    gap_summary = {gap: float(np.mean(v)) for gap, v in sorted(by_gap.items())}

    # summary 2: accuracy by sign branch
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
