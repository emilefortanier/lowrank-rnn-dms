"""
Random/other-track config — random-encoding DMS baselines, the Dubreuil reproduction,
and the mean-field/GMM population analysis (everything that is NOT the structured track).

This file is self-contained. The "common settings" block below is DUPLICATED in
config_structured.py; if you change a shared value (e.g. hidden_size, timings, curriculum),
change it in BOTH files to keep the two tracks in sync.
"""
import torch

# ──────────────────────────────────────────────────────────────────────────────
# COMMON SETTINGS  (duplicated in config_structured.py — keep in sync)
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
rank        = 3      # rank of LowRankRNN

# Neuron nonlinearity phi. "tanh" | "softplus". The SAME choice must be used for the
# full-rank pretrain AND the low-rank model (the SVD reparametrization assumes a shared phi).
nonlinearity = "softplus"   # "tanh" | "softplus"

#%% Shared training settings
batch_size  = 128
save_best   = True   # save checkpoint whenever train_acc + val_acc improves
noise_std_h = 1e-2   # hidden-state noise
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
steps_fullrank = 5000
lr_fullrank    = 5e-5

# ── Low-rank curriculum training ──────────────────────────────────────────────
use_lr_rec_scale = False  # True: scale lr for m/n by hidden_size/lr_rec_ref_size; False: single lr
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
# RANDOM / OTHER-ONLY SETTINGS
# ──────────────────────────────────────────────────────────────────────────────
#%% Vocabulary / task symbols (random-encoding DMS: each symbol is a random D-dim vector)
embed_dim = 2    # stimulus embedding dimension
total_dim = 60   # input dimension for the context task (visualize_trial)
n_train   = 10
n_val     = 10   # unseen symbols evaluated live during training
n_test    = 10
min_dist  = 0.15 # minimum Euclidean distance between any two symbol embeddings

context_scale = 75.0   # context-cue scale (context task)

# ── Population analysis (GMM + SupportLowRankRNN) ─────────────────────────────
n_populations = 1   # number of GMM populations (DMS_analysis notebooks)
