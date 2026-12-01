"""
Configuration for the delay-match-to-sample experiments.

A single scalar stimulus level is the input (D=1): the level is written directly into one
input channel. Networks use a tanh or softplus nonlinearity and are trained with the
full-rank -> SVD -> low-rank recipe. Every setting below is read from this file; changing a
value here is all that is needed to change a run.
"""
import torch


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
rank        = 3      # rank of the low-rank recurrent connectivity (the thesis uses 2 and 3)

# Neuron nonlinearity phi. "tanh" (saturating, phi'(0)=1) or "softplus" (unbounded,
# phi'(0)=0.5). The same choice is used for the full-rank pretrain and the low-rank model,
# since the SVD initialisation assumes a shared nonlinearity. The dynamics analysis reads this
# from the loaded network, so the flow fields and fixed points match what was trained.
nonlinearity = "softplus"   # "tanh" | "softplus"

#%% Training settings
batch_size  = 128
save_best   = True   # keep the checkpoint whenever training + validation accuracy improves
noise_std_h = 1e-2   # hidden-state noise added during training
noise_std_x = 0.0    # input noise

#%% Continuous-time parameters
dT    = 20     # ms per time step
tau   = 100    # membrane time constant (ms)
alpha = dT / tau

#%% Trial timings (ms); delay_duration_max is overridden per curriculum stage
timings = {
    "fixation_duration":  100,
    "stim1_duration_min": 500,
    "stim1_duration_max": 500,
    "delay_duration_min": 500,
    "delay_duration_max": 2000,   # longest delay, used for evaluation
    "stim2_duration_min": 500,
    "stim2_duration_max": 500,
    "decision_duration":  1000,
}

#%% Full-rank pretraining
# True: train a full-rank network first, then initialise the low-rank network from its SVD.
# False: train the low-rank network directly from a random initialisation.
use_fullrank_init = True
steps_fullrank = 5000
lr_fullrank    = 5e-5

#%% Low-rank curriculum training
# Each stage lengthens the delay and lowers the learning rate.
# With use_lr_rec_scale, the learning rate for the modes m and n is scaled by
# hidden_size / lr_rec_ref_size to compensate for the 1/N factor in their gradients.
use_lr_rec_scale = False
lr_rec_ref_size  = 512     # reference network size for the mode learning-rate scaling

curriculum = [
    # stage 1 — short delay, high learning rate, hard gradient clip
    {"delay_duration_max": 700,  "lr": 1e-3, "steps": 3000, "clip_gradient": 0.05},
    # stage 2 — medium delay, lower learning rate
    {"delay_duration_max": 1000, "lr": 6e-4, "steps": 2000, "clip_gradient": 1.0},
    # stage 3 — full delay, fine learning rate
    {"delay_duration_max": 2000, "lr": 2e-4, "steps": 2000, "clip_gradient": None},
]

#%% Stimulus levels
# The scalar level is the input itself (one channel), so there is no encoding vector.
# Same/different training labels use exact match: same iff the two levels are identical.
input_mode           = "structured"
struct_embedding_dim = 1                                              # input dimension; stays 1
stimulus_levels      = [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0]
heldout_levels       = [-1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75]  # interpolation (in-range, unseen)
extrapolation_levels = [-4.0, -3.5, -3.0, -2.5, 2.5, 3.0, 3.5, 4.0]          # outside trained range, eval-only
same_fraction        = 0.5                                            # fraction of trials labelled "same"


def structured_train_levels():
    """Levels actually shown during training: stimulus_levels minus the held-out levels."""
    return [s for s in stimulus_levels if s not in heldout_levels]
