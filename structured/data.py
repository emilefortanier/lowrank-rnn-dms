"""structured/data.py — scalar-level (D=1) DMS trial generation + level sampling."""
from math import floor
import numpy as np
import torch

def sample_levels_min_dist(n, low, high, min_dist, existing=(), rng=None, max_tries=100000):
    """
    Sample `n` scalar levels uniformly in [low, high] by rejection sampling, keeping each at
    least `min_dist` apart from every already-accepted level and from every value in `existing`
    (`existing` lets new draws stay away from a base set, e.g. extension levels away from the
    trained levels). Returns a sorted list of floats.

    Raises ValueError if it cannot place all `n` within max_tries (range too tight for n/min_dist).
    """
    rng = np.random.default_rng() if rng is None else rng
    placed = [float(e) for e in existing]
    out = []
    for _ in range(n):
        for _try in range(max_tries):
            c = float(rng.uniform(low, high))
            if all(abs(c - p) >= min_dist for p in placed):
                placed.append(c); out.append(c); break
        else:
            raise ValueError(
                f"could not place {n} levels in [{low}, {high}] at min_dist={min_dist} "
                f"(placed {len(out)}); reduce n, reduce min_dist, or widen the range."
            )
    return sorted(out)


def sample_batch_dms_structured(
    batch_size,
    levels,
    dt,
    fixation_duration,
    stim1_duration_min,
    stim1_duration_max,
    delay_duration_min,
    delay_duration_max,
    stim2_duration_min,
    stim2_duration_max,
    decision_duration,
    same_fraction=0.5,
    generator=None,
    device="cpu",
    noise_std_x=0.0,
):
    """
    Generate a batch of delay-match-to-sample trials.

    Each stimulus is a scalar level s drawn from `levels`, written directly into the single
    input channel (D=1); the input is (B, T, 1). Labels use exact match:
        same (target +1)      iff  s1 == s2
        different (target -1) iff  s1 != s2

    Trial structure (durations vary per trial within the configured ranges):
        fixation -> stim1 -> delay -> stim2 -> decision

    Returns
    -------
    x         : (B, T, D)  input (stimuli inserted in their windows; optional input noise)
    y         : (B, T, 1)  target, +1/-1 during the decision window, else 0
    mask      : (B, T, 1)  1 during the decision window, else 0
    s1_levels : list[float]  the stim1 level of each trial (for analysis/plots)
    s2_levels : list[float]  the stim2 level of each trial
    """
    levels = list(levels)
    n_lev = len(levels)
    if n_lev < 1:
        raise ValueError("`levels` must be non-empty")
    lev_t = torch.tensor(levels, dtype=torch.float32)

    # discrete timings (max windows define the fixed tensor length)
    fixation_d = floor(fixation_duration / dt)
    stim1_max_d = floor(stim1_duration_max / dt)
    delay_max_d = floor(delay_duration_max / dt)
    stim2_max_d = floor(stim2_duration_max / dt)
    decision_d = floor(decision_duration / dt)
    total_duration = fixation_d + stim1_max_d + delay_max_d + stim2_max_d + decision_d

    # base input = optional Gaussian noise; clean signal is ADDED in the stim windows
    # (D=1: a single input channel)
    x = noise_std_x * torch.randn(
        batch_size, total_duration, 1, dtype=torch.float32, device="cpu", generator=generator
    )
    y = torch.zeros(batch_size, total_duration, 1, dtype=torch.float32)
    mask = torch.zeros(batch_size, total_duration, 1, dtype=torch.float32)

    # labels: 1 = same, 0 = different, at the requested balance
    labels = (torch.rand(batch_size, generator=generator, device="cpu") < same_fraction).long()

    s1_idx = torch.randint(0, n_lev, (batch_size,), generator=generator, device="cpu")
    s2_idx = s1_idx.clone()
    diff_mask = labels == 0
    num_diff = int(diff_mask.sum().item())
    if num_diff > 0:
        if n_lev < 2:
            raise ValueError("need >= 2 distinct levels to generate 'different' trials")
        # nonzero offset guarantees s2_idx != s1_idx -> a genuinely different level
        offsets = torch.randint(1, n_lev, (num_diff,), generator=generator, device="cpu")
        s2_idx[diff_mask] = (s1_idx[diff_mask] + offsets) % n_lev

    s1 = lev_t[s1_idx]                       # (B,)
    s2 = lev_t[s2_idx]

    for i in range(batch_size):
        stim1_d = floor(np.random.uniform(stim1_duration_min, stim1_duration_max) / dt)
        delay_d = floor(np.random.uniform(delay_duration_min, delay_duration_max) / dt)
        stim2_d = floor(np.random.uniform(stim2_duration_min, stim2_duration_max) / dt)

        s1_begin = fixation_d
        s1_end = s1_begin + stim1_d
        s2_begin = s1_end + delay_d
        s2_end = s2_begin + stim2_d
        d_begin = s2_end
        d_end = d_begin + decision_d

        x[i, s1_begin:s1_end, 0] += s1[i]    # scalar level written into the single channel (D=1)
        x[i, s2_begin:s2_end, 0] += s2[i]

        choice = 1.0 if labels[i].item() == 1 else -1.0
        y[i, d_begin:d_end, 0] = choice
        mask[i, d_begin:d_end, 0] = 1.0

    return x.to(device), y.to(device), mask.to(device), s1.tolist(), s2.tolist()
