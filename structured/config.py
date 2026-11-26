"""
Structured-track config — D=1 scalar-level delay-match-to-sample (the thesis track:
tanh vs softplus, full-rank -> SVD -> low-rank).

This file is self-contained. The "common settings" block below is DUPLICATED in
config_random.py; if you change a shared value (e.g. hidden_size, timings, curriculum),
change it in BOTH files to keep the two tracks in sync.
"""
import torch

# ──────────────────────────────────────────────────────────────────────────────
# COMMON SETTINGS  (duplicated in config_random.py — keep in sync)
# ──────────────────────────────────────────────────────────────────────────────
#%% Device & seed
seed = 2
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

#%% Network architecture
hidden_size = 256
rank        = 3      # rank of LowRankRNN (2 is sufficient for DMS with 2D stimuli)

# Neuron nonlinearity phi. "tanh" (saturating, phi'(0)=1) or "softplus" (unbounded,
# phi'(0)=0.5). The SAME choice must be used for the full-rank pretrain AND the low-rank
# model (the SVD reparametrization assumes a shared phi). The dynamics analysis reads this
# from the loaded net, so fixed points / flow fields stay consistent with what was trained.
nonlinearity = "softplus"   # "tanh" | "softplus"

#%% Shared training settings
batch_size  = 128
save_best   = True   # save checkpoint whenever train_acc + val_acc improves
noise_std_h = 1e-2   # hidden-state noise — Dubreuil uses 5e-2 but his stimuli are {0,1}; ours are [-0.5,0.5] so scale down
noise_std_x = 0.0    # input noise

#%% Continuous-time parameters
dT    = 20     # ms per time step
tau   = 100    # membrane time constant (ms)
alpha = dT / tau

#%% Base timings (ms)  delay_duration_* is overridden per curriculum stage
timings = {
    "fixation_duration":  100,
    "stim1_duration_min": 500,
    "stim1_duration_max": 500,
    "delay_duration_min": 500,
    "delay_duration_max": 2000,   # final/longest delay (used for eval)
    "stim2_duration_min": 500,
    "stim2_duration_max": 500,
    "decision_duration":  1000,
}

# ── Full-rank pre-training ────────────────────────────────────────────────────
use_fullrank_init = True  # True: train full-rank first, SVD → LowRankRNN (Dubreuil's approach)
                           # False: train LowRankRNN directly from random init (simpler, worth trying)
steps_fullrank = 5000
lr_fullrank    = 5e-5

# ── Low-rank curriculum training ──────────────────────────────────────────────
# Each stage: gradually increase delay_max, decrease lr.
# lr_rec_scale compensates for the 1/N factor in gradients of m and n:
#   dL/dm ∝ 1/N  →  scale lr_m = lr × (hidden_size / lr_rec_ref_size)
use_lr_rec_scale = False  # True: scale lr for m/n by hidden_size/lr_rec_ref_size; False: single lr (Dubreuil's approach)
lr_rec_ref_size = 512     # Dubreuil's N; change only if you change the reference

curriculum = [
    # stage 1 — short delay, high lr, hard gradient clip
    {"delay_duration_max": 700,  "lr": 1e-3, "steps": 3000, "clip_gradient": 0.05},
    # stage 2 — medium delay, lower lr
    {"delay_duration_max": 1000, "lr": 6e-4, "steps": 2000, "clip_gradient": 1.0},
    # stage 3 — full delay, fine-grained lr
    {"delay_duration_max": 2000, "lr": 2e-4, "steps": 2000, "clip_gradient": None},
]

# ──────────────────────────────────────────────────────────────────────────────
# STRUCTURED-ONLY SETTINGS
# ──────────────────────────────────────────────────────────────────────────────
# D=1: a level s IS the scalar input, written directly into a single input channel —
# no encoding vector, no multiplication, no scalar->D-vector rule. struct_embedding_dim
# is the model's input dimension and must stay 1 for this code path. Same/different
# TRAINING labels use EXACT match: same iff s1 == s2 (identical level).
input_mode           = "structured"
struct_embedding_dim = 1
stimulus_levels      = [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0]
heldout_levels       = [-1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75]
extrapolation_levels = [-4.0, -3.5, -3.0, -2.5, 2.5, 3.0, 3.5, 4.0]   # outside trained range, eval-only
same_fraction        = 0.5                                            # fraction of trials labelled "same"


def structured_train_levels():
    """Levels actually shown during training = stimulus_levels minus heldout_levels."""
    return [s for s in stimulus_levels if s not in heldout_levels]
