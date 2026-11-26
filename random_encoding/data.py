"""random_encoding/data.py — random-vocab + Dubreuil DMS trial generation and vocab helpers."""
from math import floor
import numpy as np
import torch

def randvec(embed_dim=5, lower=-0.5, upper=0.5, generator=None, device="cpu"):
    v = torch.empty(embed_dim, dtype=torch.float32, device="cpu")
    v.uniform_(lower, upper, generator=generator)
    return v.to(device)


def vocab_generator(symbols, embed_dim=5, lower=-0.5, upper=0.5, generator=None, device="cpu",
                    min_dist=0.0, max_tries=10000):
    """
    Generate symbol embeddings. If min_dist > 0, embeddings are guaranteed to be
    at least min_dist apart from each other (Euclidean), using rejection sampling.
    Raises ValueError if a valid placement can't be found within max_tries.
    """
    vocab = {}
    placed = []  # list of CPU tensors already accepted

    for sym in symbols:
        for attempt in range(max_tries):
            v = randvec(embed_dim, lower, upper, generator=generator, device="cpu")
            if min_dist <= 0.0 or all(torch.dist(v, p).item() >= min_dist for p in placed):
                placed.append(v)
                vocab[sym] = v.to(device)
                break
        else:
            raise ValueError(
                f"Could not place symbol '{sym}' with min_dist={min_dist} after {max_tries} tries. "
                f"Try reducing min_dist or the number of symbols."
            )

    return vocab


def name_symbols(n_train, n_test, n_val):
    train_symbols = [f"S{i}_train" for i in range(n_train)]
    test_symbols = [f"S{i}_test" for i in range(n_test)]
    val_symbols = [f"S{i}_val" for i in range(n_val)]
    return train_symbols, test_symbols, val_symbols


def sample_batch_dms_window(
    start_idx,
    embed_dim,
    total_dim,
    batch_size,
    vocab,
    dt,
    fixation_duration,
    stim1_duration_min,
    stim1_duration_max,
    delay_duration_min,
    delay_duration_max,
    stim2_duration_min,
    stim2_duration_max,
    decision_duration,
    context_scale=75.0,
    use_context=True,
    generator=None,
    device="cpu",
    noise_std_x=3e-2,
):
    """
    Dubreuil-style DMS trial generation with:
      fixation -> stim1 -> delay -> stim2 -> decision

    Input:
      x shape = (B, T, total_dim [+1 if context])
      y shape = (B, T, 1), target is -1 or +1 during decision window
      mask shape = (B, T, 1), 1 only during decision window
    """
    assert total_dim >= embed_dim
    assert 0 <= start_idx <= (total_dim - embed_dim)

    # Discrete timing constants
    fixation_d = floor(fixation_duration / dt)
    stim1_min_d = floor(stim1_duration_min / dt)
    stim1_max_d = floor(stim1_duration_max / dt)
    delay_min_d = floor(delay_duration_min / dt)
    delay_max_d = floor(delay_duration_max / dt)
    stim2_min_d = floor(stim2_duration_min / dt)
    stim2_max_d = floor(stim2_duration_max / dt)
    decision_d = floor(decision_duration / dt)

    total_duration = fixation_d + stim1_max_d + delay_max_d + stim2_max_d + decision_d


    # Base tensors (generated on CPU for MPS compatibility, moved to device after)
    x_signal = noise_std_x * torch.randn(
        batch_size, total_duration, total_dim,
        dtype=torch.float32,
        device="cpu",
        generator=generator
    )
    y = torch.zeros(batch_size, total_duration, 1, dtype=torch.float32)
    mask = torch.zeros(batch_size, total_duration, 1, dtype=torch.float32)

    tokens = list(vocab.keys())
    n_symbols = len(tokens)
    V = torch.stack([vocab[t] for t in tokens], dim=0).cpu()    #shape (n_symbols, embed_dim)


    # 1 = same, 0 = different
    # target choice = +1 same, -1 different

    labels = torch.randint(0, 2, (batch_size,), dtype=torch.int64, generator=generator, device="cpu")

    s1_idx = torch.randint(0, n_symbols, (batch_size,), generator=generator, device="cpu")
    s2_idx = s1_idx.clone()

    diff_mask = (labels == 0)
    num_diff = int(diff_mask.sum().item())    # number of "different" trials
    if num_diff > 0:
        offsets = torch.randint(1, n_symbols, (num_diff,), generator=generator, device="cpu")
        s2_idx[diff_mask] = (s1_idx[diff_mask] + offsets) % n_symbols

    v1 = V[s1_idx]   # (B, embed_dim)
    v2 = V[s2_idx]   # (B, embed_dim)


    # Trial-specific durations
    for i in range(batch_size):
        delay_d = floor(np.random.uniform(delay_duration_min, delay_duration_max) / dt)
        stim1_d = floor(np.random.uniform(stim1_duration_min, stim1_duration_max) / dt)
        stim2_d = floor(np.random.uniform(stim2_duration_min, stim2_duration_max) / dt)

        stim1_begin = fixation_d
        stim1_end = stim1_begin + stim1_d
        stim2_begin = stim1_end + delay_d
        stim2_end = stim2_begin + stim2_d
        decision_begin = stim2_end
        decision_end = decision_begin + decision_d

        # insert stimulus 1 and 2 in the selected feature window
        x_signal[i, stim1_begin:stim1_end, start_idx:start_idx + embed_dim] = v1[i].unsqueeze(0)
        x_signal[i, stim2_begin:stim2_end, start_idx:start_idx + embed_dim] = v2[i].unsqueeze(0)

        # targets: +1 for same, -1 for different, only in decision window
        choice = 1.0 if labels[i].item() == 1 else -1.0
        y[i, decision_begin:decision_end, 0] = choice
        mask[i, decision_begin:decision_end, 0] = 1.0

    # Optional scalar context cue

    if use_context:
        c_value = start_idx / context_scale
        c = torch.full(
            (batch_size, total_duration, 1),
            c_value,
            dtype=torch.float32,
        )
        x = torch.cat([x_signal, c], dim=2)
    else:
        x = x_signal

    s1_tokens = [tokens[i] for i in s1_idx.tolist()]
    s2_tokens = [tokens[i] for i in s2_idx.tolist()]

    return x.to(device), y.to(device), mask.to(device), s1_tokens, s2_tokens

def sample_batch_dms_dubrieul(
    batch_size,
    dt,
    fixation_duration,
    stim1_duration_min,
    stim1_duration_max,
    delay_duration_min,
    delay_duration_max,
    stim2_duration_min,
    stim2_duration_max,
    decision_duration,
    generator=None,
    device="cpu",
):

    A = torch.tensor([1,0])
    B = torch.tensor([0,1])

    stacked_symbols = torch.stack([A, B], dim=0)

    fixation_d = floor(fixation_duration / dt)
    stim1_min_d = floor(stim1_duration_min / dt)
    stim1_max_d = floor(stim1_duration_max / dt)
    delay_min_d = floor(delay_duration_min / dt)
    delay_max_d = floor(delay_duration_max / dt)
    stim2_min_d = floor(stim2_duration_min / dt)
    stim2_max_d = floor(stim2_duration_max / dt)
    decision_d = floor(decision_duration / dt)

    total_duration = fixation_d + stim1_max_d + delay_max_d + stim2_max_d + decision_d

    x_signal = torch.zeros(batch_size, total_duration, 2, dtype=torch.float32)
    y = torch.zeros(batch_size, total_duration, 1 , dtype=torch.float32)

    labels = torch.randint(0, 2, (batch_size,), dtype=torch.int64, generator=generator, device="cpu")    #labels: 1 for same, 0 for different

    stim1_idx = torch.randint(0, 2, (batch_size,), generator=generator, device="cpu")
    stim2_idx = stim1_idx.clone()

    diff_idx = torch.where(labels == 0)[0]

    stim2_idx[diff_idx] = (stim1_idx[diff_idx] + 1) % 2

    stim1 = stacked_symbols[stim1_idx].float()   # (batch_size, 2)
    stim2 = stacked_symbols[stim2_idx].float()

    mask_evaluation = torch.zeros(batch_size, total_duration, 1, dtype=torch.float32)

    for trial in range(batch_size):
        stim1_dur  = int(np.floor(np.random.uniform(stim1_duration_min, stim1_duration_max) / dt))
        delay_dur  = int(np.floor(np.random.uniform(delay_duration_min,  delay_duration_max)  / dt))
        stim2_dur  = int(np.floor(np.random.uniform(stim2_duration_min, stim2_duration_max) / dt))

        s1_begin = fixation_d
        s1_end   = s1_begin  + stim1_dur
        s2_begin = s1_end    + delay_dur
        s2_end   = s2_begin  + stim2_dur
        d_begin  = s2_end
        d_end    = d_begin   + decision_d

        # both channels active during each stimulus window (matches Dubreuil)
        x_signal[trial, s1_begin:s1_end, :] = stim1[trial]   # broadcasts (2,) → (dur, 2)
        x_signal[trial, s2_begin:s2_end, :] = stim2[trial]

        choice = 1.0 if labels[trial].item() == 1 else -1.0
        y[trial, d_begin:d_end, 0] = choice
        mask_evaluation[trial, d_begin:d_end, 0] = 1.0

    # add Gaussian noise to full input (Dubreuil std_default = 3e-2)
    x = x_signal + 3e-2 * torch.randn(batch_size, total_duration, 2)

    return x.to(device), y.to(device), mask_evaluation.to(device)


