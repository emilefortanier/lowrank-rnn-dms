"""
thesis_common.py — shared helpers for the thesis-figure notebooks.

Collects the pieces that several figures need: loading trained checkpoints, measuring
task accuracy, and building the single-trial inputs that drive the network. The figure
code itself lives in the per-section modules (performance, fig_dynamics, saturation,
subtraction, shape_extrapolation); this module holds what they have in common.

The task uses a one-dimensional stimulus: a scalar level is written directly into the
single input channel during the relevant window, with zeros elsewhere.
"""
import os
from math import floor

import numpy as np
import torch

from structured import config as cfg
from structured import data as data
from shared import losses as losses
from shared.models import LowRankRNN, ContinuousRNN
from . import dynamics as dyn


#%% paths (resolved relative to this file, so the helpers work from any notebook)
_HERE       = os.path.dirname(os.path.abspath(__file__))     # structured/analysis
_STRUCTURED = os.path.dirname(_HERE)                         # structured
RESULTS  = os.path.join(_STRUCTURED, "results")
GRID_DIR = os.path.join(_STRUCTURED, "trained models", "grid_closing")
FIGS     = os.path.join(RESULTS, "figures", "single_net")    # per-network figures
TABLES   = os.path.join(RESULTS, "tables")                   # .tex / .csv tables
_FR_DIR  = os.path.join(GRID_DIR, "_fullrank_seeds")         # full-rank network checkpoints

_FRLR = {"tanh": "5e-05", "softplus": "0.001"}   # the full-rank learning-rate tag in filenames


#%% loading trained networks
def load_net(path):
    """
    Load a low-rank checkpoint and return (net, checkpoint, nonlinearity, rank, seed).
    The network is returned in evaluation mode on the CPU.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    input_size, hidden_size = sd["W_in"].shape[0], sd["W_in"].shape[1]
    rank = sd["m"].shape[1]
    nl   = ck.get("nonlinearity", "tanh")
    net = LowRankRNN(input_size, hidden_size, 1, rank, alpha=cfg.alpha, nonlinearity=nl)
    net.load_state_dict(sd); net.eval()
    return net, ck, nl, rank, ck.get("seed", None)


def ckpt_path(nl, rank, seed):
    """Path of a low-rank checkpoint given its nonlinearity, rank and seed."""
    return os.path.join(GRID_DIR, f"{nl}_r{rank}_frlr{_FRLR[nl]}_lr3_s{seed}.pt")


def load_fullrank(nl, seed, lr=0.001):
    """
    Load a full-rank network and return (net, checkpoint) as a ContinuousRNN in
    evaluation mode on the CPU.
    """
    path = os.path.join(_FR_DIR, f"fr_{nl}_frlr{lr:g}_s{seed}.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    N  = sd["W_rec"].shape[0]
    net = ContinuousRNN(1, N, 1, alpha=cfg.alpha, nonlinearity=ck.get("nonlinearity", nl))
    net.load_state_dict(sd); net.eval()
    return net, ck


#%% task accuracy
@torch.no_grad()
def eval_accuracy(net, levels, dt=None, timings=None, same_fraction=0.5, batch_size=1500,
                  seed=123, noise_std_x=0.0, delay="random"):
    """
    Same/different accuracy over a batch of trials drawn from `levels`. Each trial votes
    once, from the sign of the mean readout over the decision window. `delay="random"`
    draws the delay from the training range; `delay="max"` fixes it at the longest delay.
    """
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


#%% single-trial inputs (one-dimensional stimulus, one input channel)
def stim1_only_input(level, dt, timings, delay_ms=None):
    """
    Build a (1, T, 1) input for a probe trial with the first stimulus only:
    fixation, then the first stimulus, then the delay (no second stimulus, no decision).
    Returns (x, epochs), where `epochs` holds the window boundaries in timesteps.
    """
    fix_d = floor(timings["fixation_duration"] / dt)
    stim1_d = floor(timings["stim1_duration_max"] / dt)
    delay_d = floor((timings["delay_duration_max"] if delay_ms is None else delay_ms) / dt)
    T = fix_d + stim1_d + delay_d

    x = torch.zeros(1, T, 1)
    x[0, fix_d:fix_d + stim1_d, 0] = float(level)
    epochs = dict(fix_d=fix_d, stim1_d=stim1_d, delay_d=delay_d, T=T,
                  stim1_begin=fix_d, stim1_end=fix_d + stim1_d, delay_end=T)
    return x, epochs


def full_trial_input(s1, s2, dt, timings):
    """
    Build a (1, T, 1) input for a complete trial:
    fixation, first stimulus s1, delay, second stimulus s2, decision.
    Returns (x, epochs) with the window boundaries in timesteps.
    """
    fix_d = floor(timings["fixation_duration"] / dt)
    stim1_d = floor(timings["stim1_duration_max"] / dt)
    delay_d = floor(timings["delay_duration_max"] / dt)
    stim2_d = floor(timings["stim2_duration_max"] / dt)
    dec_d = floor(timings["decision_duration"] / dt)
    T = fix_d + stim1_d + delay_d + stim2_d + dec_d

    x = torch.zeros(1, T, 1)
    s1b, s1e = fix_d, fix_d + stim1_d
    s2b, s2e = s1e + delay_d, s1e + delay_d + stim2_d
    x[0, s1b:s1e, 0] = float(s1)
    x[0, s2b:s2e, 0] = float(s2)
    epochs = dict(fix_d=fix_d, stim1=(s1b, s1e), delay=(s1e, s2b), stim2=(s2b, s2e),
                  decision=(s2e, T), T=T)
    return x, epochs


@torch.no_grad()
def trial_decision(net, s1, s2, dt, timings, noise_std_h=0.0):
    """Signed decision value (mean readout over the decision window) for one (s1, s2) trial."""
    device = next(net.parameters()).device
    old_noise = getattr(net, "noise_std_h", 0.0)
    was_training = net.training
    net.eval(); net.noise_std_h = noise_std_h
    x, ep = full_trial_input(s1, s2, dt, timings)
    out = net(x.to(device))
    d0, d1 = ep["decision"]
    val = out[0, d0:d1, 0].mean().item()
    net.noise_std_h = old_noise
    if was_training:
        net.train()
    return val


@torch.no_grad()
def trial_kappa_trajectory(net, s1, s2, dt, timings, noise_std_h=0.0):
    """
    Run one full (s1, s2) trial and return (kappa, epochs, drives):
      kappa   : (T, R) latent trajectory, the state projected onto the recurrent modes
      epochs  : the window boundaries in timesteps
      drives  : the fixed input drive during each epoch (zero outside the two stimuli,
                and the stimulus value times the input vector during each stimulus)
    """
    M, _, N = dyn.extract_connectivity(net)
    Ginv = dyn.gram_inv(M)
    device = next(net.parameters()).device
    old_noise = getattr(net, "noise_std_h", 0.0); was_training = net.training
    net.eval(); net.noise_std_h = noise_std_h
    x, ep = full_trial_input(s1, s2, dt, timings)
    _, traj = net(x.to(device), return_dynamics=True)
    h = traj[0].detach().cpu().numpy()                 # (T, N)
    net.noise_std_h = old_noise
    if was_training:
        net.train()
    kappa = dyn.project(h, M, Ginv)                    # (T, R)
    win = dyn._np(net.W_in)[0]                          # (N,) the single input row
    drives = {"fixation": np.zeros(N),
              "stim1": s1 * win,
              "delay": np.zeros(N),
              "stim2": s2 * win,
              "decision": np.zeros(N)}
    return kappa, ep, drives
