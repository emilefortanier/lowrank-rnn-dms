"""
Baseline: total_dim == embed_dim, fixed start_idx=0, no context cue.
Tests whether the RNN can learn abstract DMS at all before tackling
the harder generalisation-across-feature-channels task.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import numpy as np

import random_encoding.config as cfg
from random_encoding.data import name_symbols, vocab_generator
from shared.models import ContinuousRNN
from random_encoding.train_eval import train_simple, eval_simple
from shared.plots import plot_learning_curves


def main():
    device = cfg.device

    symbols_train, symbols_test = name_symbols(
        n_train=cfg.n_train,
        n_test=cfg.n_test,
    )

    #seed initialisation
    g_train = torch.Generator(device="cpu")    #seperate seeds for train and test sets
    g_train.manual_seed(10)
    g_test = torch.Generator(device="cpu")
    g_test.manual_seed(20)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    vocab_train = vocab_generator(symbols_train, embed_dim=cfg.embed_dim,
                                  generator=g_train, device=device)
    vocab_test = vocab_generator(symbols_test, embed_dim=cfg.embed_dim,
                                 generator=g_test, device=device)



    # Input is just the raw embed_dim stimulus (no context channel)
    model = ContinuousRNN(
        input_size=cfg.embed_dim,
        hidden_size=cfg.hidden_size,
        output_size=1,
        alpha=cfg.alpha,
        train_input_weights=True,
        noise_std_h=cfg.noise_std_h,
    ).to(device)

    loss_hist, acc_hist = train_simple(
        model=model,
        vocab_train=vocab_train,
        embed_dim=cfg.embed_dim,
        dt=cfg.dT,
        timings=cfg.timings,
        device=device,
        seed=cfg.seed,
        steps=cfg.steps,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        noise_std_x=cfg.noise_std_x,
        print_every=300,
    )

    plot_learning_curves(loss_hist, acc_hist)

    # Evaluate on train vocab and test vocab
    _, acc_train = eval_simple(
        model=model, vocab=vocab_train, embed_dim=cfg.embed_dim,
        dt=cfg.dT, timings=cfg.timings,
        device=device, seed=cfg.seed + 100, batch_size=2000,
    )

    _, acc_test = eval_simple(
        model=model, vocab=vocab_test, embed_dim=cfg.embed_dim,
        dt=cfg.dT, timings=cfg.timings,
        device=device, seed=cfg.seed + 200, batch_size=2000,
    )

    print(f"\n--- Baseline results ---")
    print(f"Train vocab accuracy : {acc_train:.3f}")
    print(f"Test  vocab accuracy : {acc_test:.3f}")


if __name__ == "__main__":
    main()
