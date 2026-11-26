import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from random_encoding import config as cfg
from random_encoding.data import name_symbols, vocab_generator, sample_batch_dms_window

# Build vocab
symbols_train, _ = name_symbols(n_train=cfg.n_train, n_test=cfg.n_test)
g = torch.Generator()
g.manual_seed(10)
vocab_train = vocab_generator(symbols_train, embed_dim=cfg.embed_dim, generator=g, device="cpu")

# Sample a single trial (batch_size=1)
start_idx = 20  # example train position

x, y, mask, s1_tokens, s2_tokens = sample_batch_dms_window(
    start_idx=start_idx,
    embed_dim=cfg.embed_dim,
    total_dim=cfg.total_dim,
    batch_size=1,
    vocab=vocab_train,
    dt=cfg.dT,
    fixation_duration=cfg.fixation_duration,
    stim1_duration_min=cfg.stimulus1_duration_min,
    stim1_duration_max=cfg.stimulus1_duration_max,
    delay_duration_min=cfg.delay_duration_min,
    delay_duration_max=cfg.delay_duration_max,
    stim2_duration_min=cfg.stimulus2_duration_min,
    stim2_duration_max=cfg.stimulus2_duration_max,
    decision_duration=cfg.decision_duration,
    context_scale=cfg.context_scale,
    use_context=True,
    device="cpu",
    input_noise_std=3e-2,
)

# x: (1, T, total_dim+1), take trial 0
x_trial = x[0].numpy()          # (T, total_dim+1)
y_trial = y[0, :, 0].numpy()    # (T,)
mask_trial = mask[0, :, 0].numpy()  # (T,)

T = x_trial.shape[0]
label = "SAME" if s1_tokens[0] == s2_tokens[0] else "DIFFERENT"

# Compute phase boundaries from timing
from math import floor
fix_d    = floor(cfg.fixation_duration / cfg.dT)
stim1_d  = floor(cfg.stimulus1_duration_max / cfg.dT)
delay_d  = floor(cfg.delay_duration_max / cfg.dT)
stim2_d  = floor(cfg.stimulus2_duration_max / cfg.dT)
dec_d    = floor(cfg.decision_duration / cfg.dT)

t_fix_end    = fix_d
t_stim1_end  = fix_d + stim1_d
t_delay_end  = fix_d + stim1_d + delay_d
t_stim2_end  = fix_d + stim1_d + delay_d + stim2_d
t_dec_end    = T

fig, axes = plt.subplots(3, 1, figsize=(14, 7),
                          gridspec_kw={'height_ratios': [6, 1, 1]})

# --- Panel 1: input heatmap (T x total_dim, excluding context channel) ---
ax = axes[0]
im = ax.imshow(x_trial[:, :cfg.total_dim].T, aspect='auto', cmap='RdBu_r',
               vmin=-1, vmax=1, interpolation='nearest')
ax.set_ylabel("Feature dim")
ax.set_title(f"Input x  (T={T}, total_dim={cfg.total_dim})  |  start_idx={start_idx}  |  trial: {label}\n"
             f"s1={s1_tokens[0]},  s2={s2_tokens[0]}")

# Mark stimulus window (horizontal band)
ax.axhline(start_idx - 0.5, color='lime', lw=1.5, linestyle='--')
ax.axhline(start_idx + cfg.embed_dim - 0.5, color='lime', lw=1.5, linestyle='--')
ax.text(1, start_idx + cfg.embed_dim / 2, f' embed [{start_idx}:{start_idx+cfg.embed_dim}]',
        color='lime', va='center', fontsize=8)

# Mark phase boundaries (vertical lines)
for t, name in [(t_fix_end, 'stim1'), (t_stim1_end, 'delay'),
                (t_delay_end, 'stim2'), (t_stim2_end, 'decision')]:
    ax.axvline(t - 0.5, color='yellow', lw=1, linestyle=':')
    ax.text(t, cfg.total_dim + 1, name, color='yellow', fontsize=7, ha='left')

plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01)

# --- Panel 2: context channel over time ---
ax2 = axes[1]
ax2.plot(x_trial[:, cfg.total_dim], color='orange', lw=1.5)
ax2.set_ylabel("context\ncue", fontsize=8)
ax2.set_ylim(-0.1, 1.1)
ax2.axhline(start_idx / cfg.context_scale, color='orange', lw=0.8, linestyle='--', alpha=0.5)
for t in [t_fix_end, t_stim1_end, t_delay_end, t_stim2_end]:
    ax2.axvline(t - 0.5, color='yellow', lw=1, linestyle=':')

# --- Panel 3: target signal ---
ax3 = axes[2]
ax3.plot(y_trial, color='steelblue', lw=1.5, label='target')
ax3.fill_between(range(T), -1, 1, where=mask_trial > 0,
                 alpha=0.2, color='steelblue', label='decision window')
ax3.set_ylabel("target\n(±1)", fontsize=8)
ax3.set_ylim(-1.5, 1.5)
ax3.set_xlabel("Timestep")
ax3.legend(fontsize=7, loc='upper left')
for t in [t_fix_end, t_stim1_end, t_delay_end, t_stim2_end]:
    ax3.axvline(t - 0.5, color='yellow', lw=1, linestyle=':')

# Phase labels on bottom panel
phase_centers = [fix_d/2, fix_d + stim1_d/2, t_stim1_end + delay_d/2,
                 t_delay_end + stim2_d/2, t_stim2_end + dec_d/2]
phase_names   = ['fixation', 'stim 1', 'delay', 'stim 2', 'decision']
for cx, name in zip(phase_centers, phase_names):
    ax3.text(cx, -1.3, name, ha='center', fontsize=7, color='white',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='gray', alpha=0.6))

plt.tight_layout()
plt.savefig("trial_visualization.png", dpi=150, bbox_inches='tight')
# plt.show()
print("Saved to trial_visualization.png")
