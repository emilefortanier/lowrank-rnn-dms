import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from math import floor, sqrt


#%% 1) Random vector generation

def randvec(embed_dim=5, lower=-0.5, higher=0.5, generator=None, device="cpu"):
    """creates a random vector of size embed_dim sampled from uniform distribution"""
    v = torch.empty(embed_dim, dtype=torch.float32, device=device)
    return v.uniform_(lower, higher, generator=generator)

def vocab_generator(symbols, embed_dim=5, lower=-0.5, higher=0.5, generator=None, device="cpu"):
    """creates a vocabulary with keys: symbols and values: random vectors from randvec"""
    vocab = {symb: randvec(embed_dim, lower, higher, generator=generator, device=device) for symb in symbols}
    return vocab

def name_symbols(n_train, n_test):
    """gets the symbol names (e.g. S0_train)"""
    symbols_train = [f"S{i}_train" for i in range(n_train)]
    symbols_test  = [f"S{i}_test" for i in range(n_test)]
    return symbols_train, symbols_test


#%% 2) Batch creation (rule window + scalar context cue)

def sample_batch_sliding(
    start_idx,
    embed_dim,
    total_dim,
    batch_size,
    vocab,
    context_scale=75.0,
    generator=None,
    device="cpu",
    noise_std=0.3,
    fixation_duration=100,
    stimulus1_duration_min=500,
    stimulus1_duration_max=500,
    delay_duration_min=500,
    delay_duration_max=3000,
    stimulus2_duration_min=500,
    stimulus2_duration_max=500,
    decision_duration=1000
):
    """
    Each stimulus is a random generated vector of embed_dim dimensions.

    First create a vector of dim total_dim full of noise.
    Then insert the rule into a window of length embed_dim:
    x[..., start_idx : (start_idx + embed_dim),....] = rule_vector

    Concatenate scalar context cue:
    c = start_idx / context_scale

    Output:
      y = 0: DIFFERENT
      y = 1: SAME

    Returns:
      x: (batch, T=2, total_dim + 1)
      y: (batch,)
      s1_tokens, s2_tokens
    """
    #discrete timings of stimuli
    fixation_duration_discrete = floor(fixation_duration / dT)
    min_stimulus1_duration_discrete = floor(stimulus1_duration_min / dT)
    max_stimulus1_duration_discrete = floor(stimulus1_duration_max / dT)
    min_stimulus2_duration_discrete = floor(stimulus2_duration_min / dT)
    max_stimulus2_duration_discrete = floor(stimulus2_duration_max / dT)
    decision_duration_discrete = floor(decision_duration / dT)
    min_delay_duration_discrete = floor(delay_duration_min / dT)
    max_delay_duration_discrete = floor(delay_duration_max / dT)
    total_duration_discrete = fixation_duration_discrete + max_stimulus1_duration_discrete + max_delay_duration_discrete + \
    max_stimulus2_duration_discrete + decision_duration_discrete

    #Sample durations
    delay_duration = np.random.uniform(delay_duration_min, delay_duration_max)
    delay_duration_discrete = floor(delay_duration / dT)
    stimulus1_duration = np.random.uniform(stimulus1_duration_min, stimulus1_duration_max)
    stimulus1_duration_discrete = floor(stimulus1_duration / dT)
    stimulus2_duration = np.random.uniform(stimulus2_duration_min, stimulus2_duration_max)
    stimulus2_duration_discrete = floor(stimulus2_duration / dT)
    decision_time_discrete = fixation_duration_discrete + stimulus1_duration_discrete + \
                             delay_duration_discrete + stimulus2_duration_discrete
    stim1_begin = fixation_duration_discrete
    stim1_end = stim1_begin + stimulus1_duration_discrete
    stim2_begin = stim1_end + delay_duration_discrete
    stim2_end = stim2_begin + stimulus2_duration_discrete

    assert total_dim >= embed_dim, "total_dim must be >= embed_dim"
    assert 0 <= start_idx <= (total_dim - embed_dim), "start_idx out of range"
    assert context_scale != 0, "context_scale must be nonzero"

    tokens = list(vocab.keys())
    n_symbols = len(tokens)


    # stack vocab into a tensor (n_symbols, embed_dim)
    V = torch.stack([vocab[t] for t in tokens], dim=0).to(device)

    # labels for same/different, one per trial
    labels = torch.randint(0, 2, (batch_size,), dtype=torch.int64, generator=generator, device=device)
    # target over time: shape (batch_size, total_duration_discrete, 1)
    y = torch.zeros(batch_size, total_duration_discrete, 1, dtype=torch.float32, device=device)

    # one random label per trial, constant over the decision window
    labels_float = labels.float().unsqueeze(1).unsqueeze(2)  # shape (B,1,1)

    y[:, decision_time_discrete:decision_time_discrete + decision_duration_discrete, :] = labels_float
    s1_idx = torch.randint(0, n_symbols, (batch_size,), generator=generator, device=device)

    # second symbol indices
    s2_idx = s1_idx.clone()
    diff_mask = (y == 0)
    num_diff = int(diff_mask.sum().item())
    if num_diff > 0:
        offsets = torch.randint(1, n_symbols, (num_diff,), generator=generator, device=device)
        s2_idx[diff_mask] = (s1_idx[diff_mask] + offsets) % n_symbols

    # obtain signal vectors
    v1 = V[s1_idx]
    v2 = V[s2_idx]

    # pure noise in the stimulus channels
    x_signal = torch.randn(batch_size, T, total_dim, dtype=torch.float32, device=device, generator=generator) * noise_std

    # insert rule window
    x_signal[:, 0, start_idx:start_idx + embed_dim] = v1
    x_signal[:, 1, start_idx:start_idx + embed_dim] = v2

    # scalar context cue
    c_value = start_idx / context_scale
    c = torch.full((batch_size, T, 1), c_value, dtype=torch.float32, device=device)

    # concatenate signal and context
    x = torch.cat([x_signal, c], dim=2)   # (batch, T, total_dim + 1)

    s1_tokens = [tokens[i] for i in s1_idx.detach().cpu().tolist()]
    s2_tokens = [tokens[i] for i in s2_idx.detach().cpu().tolist()]

    return x, y, s1_tokens, s2_tokens


#%% 3) Simple RNN model

class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size=64, train_input_weights=True):
        super().__init__()
        self.hidden_size = hidden_size

        self.W_in = nn.Linear(input_size, hidden_size, bias=False)
        self.W_hh = nn.Linear(hidden_size, hidden_size)
        self.W_out = nn.Linear(hidden_size, 2)

        if not train_input_weights:
            self.W_in.weight.requires_grad = False

    def forward(self, x):
        """
        x: (batch, T, input_size)
        returns logits: (batch, 2)
        """
        B, T, D = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device)

        for t in range(T):
            inp = self.W_in(x[:, t, :])
            h = torch.tanh(self.W_hh(h) + inp)

        logits = self.W_out(h)
        return logits


#%% 4) Train on a restricted set of start positions

def train_restricted_positions(
    model,
    vocab_train,
    embed_dim,
    total_dim,
    train_starts,
    context_scale=75.0,
    device="cpu",
    seed=0,
    steps=12000,
    batch_size=128,
    lr=1e-3,
    noise_std=0.2,
    print_every=300,
    fixation_duration = 100,
    stimulus1_duration_min = 500,
    stimulus1_duration_max = 500,
    delay_duration_min = 500,
    delay_duration_max = 3000,
    stimulus2_duration_min = 500,
    stimulus2_duration_max = 500,
    decision_duration = 1000
):
    """
    Train by randomly sampling start_idx only from train_starts.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    acc_hist = []
    loss_hist = []
    start_hist = []

    model.train()
    for step in range(steps):
        start_idx = train_starts[torch.randint(
            low=0,
            high=len(train_starts),
            size=(1,),
            generator=g,
            device=device
        ).item()]

        x, y, _, _ = sample_batch_sliding(
            start_idx=start_idx,
            embed_dim=embed_dim,
            total_dim=total_dim,
            batch_size=batch_size,
            vocab=vocab_train,
            context_scale=context_scale,
            generator=g,
            device=device,
            noise_std=noise_std,
            fixation_duration=100,
            stimulus1_duration_min=500,
            stimulus1_duration_max=500,
            delay_duration_min=500,
            delay_duration_max=3000,
            stimulus2_duration_min=500,
            stimulus2_duration_max=500,
            decision_duration=1000
        )

        logits = model(x)
        loss = loss_fn(logits, y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        pred = logits.argmax(dim=1)
        acc = (pred == y).float().mean().item()

        acc_hist.append(acc)
        loss_hist.append(loss.item())
        start_hist.append(start_idx)

        if (step + 1) % print_every == 0:
            print(
                f"step {step+1}/{steps} | "
                f"start_idx={start_idx:02d} | "
                f"c={start_idx/context_scale:.3f} | "
                f"loss={loss.item():.4f} | "
                f"train_acc={acc:.3f}"
            )

    return acc_hist, loss_hist, start_hist


#%% 5) Evaluate over a chosen set of start positions

def eval_over_starts(
    model,
    vocab,
    embed_dim,
    total_dim,
    eval_starts,
    context_scale=75.0,
    device="cpu",
    seed=123,
    batch_size=2000,
    noise_std=0.3,
):
    """
    Returns:
      starts: list of start_idx
      accs: list of accuracy for each start_idx
    """
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    accs = []

    model.eval()
    with torch.no_grad():
        for start_idx in eval_starts:
            x, y, _, _ = sample_batch_sliding(
                start_idx=start_idx,
                embed_dim=embed_dim,
                total_dim=total_dim,
                batch_size=batch_size,
                vocab=vocab,
                context_scale=context_scale,
                generator=g,
                device=device,
                noise_std=noise_std,
            )
            logits = model(x)
            pred = logits.argmax(dim=1)
            acc = (pred == y).float().mean().item()
            accs.append(acc)

    return list(eval_starts), accs


#%% 6) Demo run

if __name__ == "__main__":
    device = "cpu"

    # PARAMETERS
    embed_dim = 5
    total_dim = 80
    hidden_size = 128

    n_train = 40
    n_test = 10

    steps = 12000
    batch_size = 128
    lr = 1e-3
    noise_std = 0.1
    seed = 50
    context_scale = 75.0
    train_input_weights = False

    # Continuous parameters
    dT = 20
    tau = 100 # ms

    # DMS parameters
    fixation_duration = 100
    stimulus1_duration_min = 500
    stimulus1_duration_max = 500
    delay_duration_min = 500
    delay_duration_max = 3000
    stimulus2_duration_min = 500
    stimulus2_duration_max = 500
    decision_duration = 1000

    # split over positions
    train_starts = list(range(0, 50))    # 0..49
    test_starts  = list(range(60, 76))   # 60..75

    # make vocab
    symbols_train, symbols_test = name_symbols(n_train=n_train, n_test=n_test)

    g_vocab_train = torch.Generator(device=device)
    g_vocab_train.manual_seed(999) #different seed for vocab_train

    g_vocab_test = torch.Generator(device=device)
    g_vocab_test.manual_seed(888)

    vocab_train = vocab_generator(
        symbols_train,
        embed_dim=embed_dim,
        generator=g_vocab_train,
        device=device
    )
    vocab_test = vocab_generator(
        symbols_test,
        embed_dim=embed_dim,
        generator=g_vocab_test,
        device=device
    )

    # seed before model weight initialization
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = SimpleRNN(
        input_size=total_dim + 1,
        hidden_size=hidden_size,
        train_input_weights=train_input_weights
    ).to(device)

    # train
    print("\n===== TRAINING: restricted start positions + scalar context cue =====")
    acc_hist, loss_hist, start_hist = train_restricted_positions(
        model=model,
        vocab_train=vocab_train,
        embed_dim=embed_dim,
        total_dim=total_dim,
        train_starts=train_starts,
        context_scale=context_scale,
        device=device,
        seed=seed,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        noise_std=noise_std,
        print_every=300,
    )

    # eval on training positions, train vocab
    print("\n===== EVAL: TRAIN positions / TRAIN vocab =====")
    starts_tr_train, accs_tr_train = eval_over_starts(
        model=model,
        vocab=vocab_train,
        embed_dim=embed_dim,
        total_dim=total_dim,
        eval_starts=train_starts,
        context_scale=context_scale,
        device=device,
        seed=seed + 100,
        noise_std=noise_std,
    )

    # eval on test positions, train vocab
    print("\n===== EVAL: TEST positions / TRAIN vocab =====")
    starts_te_train, accs_te_train = eval_over_starts(
        model=model,
        vocab=vocab_train,
        embed_dim=embed_dim,
        total_dim=total_dim,
        eval_starts=test_starts,
        context_scale=context_scale,
        device=device,
        seed=seed + 200,
        noise_std=noise_std,
    )

    # eval on training positions, test vocab
    print("\n===== EVAL: TRAIN positions / TEST vocab =====")
    starts_tr_test, accs_tr_test = eval_over_starts(
        model=model,
        vocab=vocab_test,
        embed_dim=embed_dim,
        total_dim=total_dim,
        eval_starts=train_starts,
        context_scale=context_scale,
        device=device,
        seed=seed + 300,
        noise_std=noise_std,
    )

    # eval on test positions, test vocab
    print("\n===== EVAL: TEST positions / TEST vocab =====")
    starts_te_test, accs_te_test = eval_over_starts(
        model=model,
        vocab=vocab_test,
        embed_dim=embed_dim,
        total_dim=total_dim,
        eval_starts=test_starts,
        context_scale=context_scale,
        device=device,
        seed=seed + 400,
        noise_std=noise_std,
    )

    # plot learning curve
    plt.figure(figsize=(9, 3))
    plt.plot(acc_hist)
    plt.title(
        f"Training accuracy over steps | "
        f"fixed_Win={not train_input_weights} | "
        f"context_scale={context_scale}"
    )
    plt.xlabel("training step")
    plt.ylabel("train accuracy")
    plt.tight_layout()
    plt.show()

    # plot train positions
    plt.figure(figsize=(9, 3))
    plt.plot(starts_tr_train, accs_tr_train, label="train positions / train vocab")
    plt.plot(starts_tr_test,  accs_tr_test,  label="train positions / test vocab")
    plt.title("Accuracy on TRAINED start positions")
    plt.xlabel("start_idx")
    plt.ylabel("accuracy")
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # plot test positions
    plt.figure(figsize=(9, 3))
    plt.plot(starts_te_train, accs_te_train, label="test positions / train vocab")
    plt.plot(starts_te_test,  accs_te_test,  label="test positions / test vocab")
    plt.title("Accuracy on UNSEEN start positions")
    plt.xlabel("start_idx")
    plt.ylabel("accuracy")
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.tight_layout()
    plt.show()