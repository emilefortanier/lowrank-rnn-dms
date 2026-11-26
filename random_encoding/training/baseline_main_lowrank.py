"""
Baseline low-rank: total_dim == embed_dim, fixed start_idx=0, no context cue.
Same as baseline_main_fullrank.py but uses LowRankRNN (W_rec = m @ n.T / N, rank r)
instead of a full-rank ContinuousRNN.
"""

#pak weights met beste op validation accuracy 0.95.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import numpy as np

import random_encoding.config as cfg
from random_encoding.data import name_symbols, vocab_generator
from shared.models import ContinuousRNN, LowRankRNN
from random_encoding.train_eval import train_simple, eval_simple
from shared.plots import plot_learning_curves, plot_vocab


FORCE_RETRAIN = True   # set True to retrain even if a model exists


def main():

    device = cfg.device    # train device on MPS/CUDA
    symbols_train, symbols_test, symbols_val = name_symbols(
        n_train=cfg.n_train,
        n_test=cfg.n_test,
        n_val =cfg.n_val,
    )

    #generator/seed initialisation
    g_train = torch.Generator(device="cpu")
    g_train.manual_seed(10)
    g_test = torch.Generator(device="cpu")
    g_test.manual_seed(20)
    g_val = torch.Generator(device="cpu")
    g_val.manual_seed(30)
    # use different seeds for each vocabulary to ensure randomness is independent of network size
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # create train, val and test vocabularies
    # val uses fresh symbols not seen during training, tracks generalization live

    vocab_train = vocab_generator(symbols_train, embed_dim=cfg.embed_dim,
                                  generator=g_train, device=device, min_dist=cfg.min_dist)
    vocab_val   = vocab_generator(symbols_val,   embed_dim=cfg.embed_dim,
                                  generator=g_val,   device=device, min_dist=cfg.min_dist)
    vocab_test  = vocab_generator(symbols_test,  embed_dim=cfg.embed_dim,
                                  generator=g_test,  device=device, min_dist=cfg.min_dist)

    plot_vocab(vocab_train, vocab_val, vocab_test, embed_dim=cfg.embed_dim)

    _here = os.path.dirname(os.path.abspath(__file__))
    lowrank_ckpt_path = os.path.join(_here, f"../trained models/lowrank models/dms_lowrank_h{cfg.hidden_size}_e{cfg.embed_dim}_r{cfg.rank}.pt")

    if cfg.use_fullrank_init:
        # ── Option A: train full-rank first, SVD → LowRankRNN (Dubreuil's approach) ──
        model_fr = ContinuousRNN(
            input_size=cfg.embed_dim,
            hidden_size=cfg.hidden_size,
            output_size=1,
            alpha=cfg.alpha,
            train_input_weights=True,
            noise_std_h=cfg.noise_std_h,
        ).to(device)

        ckpt_path = os.path.join(_here, f"../trained models/full rank models/dms_fullrank_h{cfg.hidden_size}_e{cfg.embed_dim}.pt")
        if os.path.exists(ckpt_path) and not FORCE_RETRAIN:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model_fr.load_state_dict(ckpt['state_dict'] if 'state_dict' in ckpt else ckpt)
            print(f"Loaded full-rank model from {ckpt_path}, skipping training.")
        else:
            train_simple(
                model=model_fr, vocab_train=vocab_train, embed_dim=cfg.embed_dim,
                dt=cfg.dT, timings=cfg.timings, device=device, seed=cfg.seed,
                steps=cfg.steps_fullrank, batch_size=cfg.batch_size,
                lr=cfg.lr_fullrank, clip_gradient=1.0, noise_std_x=cfg.noise_std_x,
                print_every=300, vocab_val=vocab_val, vocab_test=vocab_test,
                save_best=cfg.save_best, save_path=ckpt_path,
            )

        u, s, v = np.linalg.svd(model_fr.W_rec.detach().cpu().numpy())
        m_init = torch.from_numpy(s[:cfg.rank] * u[:, :cfg.rank]).to(device) * cfg.hidden_size ** 0.5
        n_init = torch.from_numpy(v[:cfg.rank, :].T).to(device) * cfg.hidden_size ** 0.5
        model = LowRankRNN(
            input_size=cfg.embed_dim, hidden_size=cfg.hidden_size, output_size=1,
            rank=cfg.rank, alpha=cfg.alpha, noise_std_h=cfg.noise_std_h,
            train_input_weights=True,
            W_in_init=model_fr.W_in.detach(),
            m_init=m_init, n_init=n_init,
            W_out_init=model_fr.W_out.detach(),
        ).to(device)
        print("Initialised LowRankRNN from full-rank SVD.")
    else:
        # ── Option B: train LowRankRNN directly from random init ─────────────────
        model = LowRankRNN(
            input_size=cfg.embed_dim, hidden_size=cfg.hidden_size, output_size=1,
            rank=cfg.rank, alpha=cfg.alpha, noise_std_h=cfg.noise_std_h,
            train_input_weights=True,
        ).to(device)
        print("Initialised LowRankRNN from random init (no full-rank pre-training).")



    print(f"LowRankRNN | hidden={cfg.hidden_size} | rank={cfg.rank} | "
          f"params in W_rec: {2 * cfg.hidden_size * cfg.rank} "
          f"(vs full-rank: {cfg.hidden_size ** 2})")

    # Curriculum training — all hyperparameters come from cfg.curriculum
    lr_rec_scale = cfg.hidden_size / cfg.lr_rec_ref_size

    loss_hist, acc_hist, val_acc_hist = [], [], []
    for stage, c in enumerate(cfg.curriculum):
        stage_timings = {**cfg.timings, "delay_duration_max": c["delay_duration_max"]}
        print(f"\n--- Curriculum stage {stage+1}/{len(cfg.curriculum)} | "
              f"delay_max={c['delay_duration_max']}ms | lr={c['lr']} | "
              f"lr_m/n={c['lr'] * lr_rec_scale:.2e} ---")
        lh, ah, vh = train_simple(
            model=model,
            vocab_train=vocab_train,
            embed_dim=cfg.embed_dim,
            dt=cfg.dT,
            timings=stage_timings,
            device=device,
            seed=cfg.seed + stage,
            steps=c["steps"],
            batch_size=cfg.batch_size,
            lr=c["lr"],
            lr_rec_scale=lr_rec_scale,
            use_lr_rec_scale=cfg.use_lr_rec_scale,
            noise_std_x=cfg.noise_std_x,
            clip_gradient=c["clip_gradient"],
            print_every=300,
            vocab_val=vocab_val,
            vocab_test=vocab_test,
            save_best=cfg.save_best,
            save_path=lowrank_ckpt_path,
        )
        loss_hist += lh; acc_hist += ah; val_acc_hist += vh

    if not cfg.save_best:
        torch.save({
            'state_dict': model.state_dict(),
            'vocab_train': vocab_train,
            'vocab_val':   vocab_val,
            'vocab_test':  vocab_test,
        }, lowrank_ckpt_path)
        print(f"Saved low-rank model to {lowrank_ckpt_path}")

    plot_learning_curves(loss_hist, acc_hist)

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

    print(f"\n--- Baseline low-rank results (rank={cfg.rank}) ---")
    print(f"Train vocab accuracy : {acc_train:.3f}")
    print(f"Test  vocab accuracy : {acc_test:.3f}")


if __name__ == "__main__":
    main()

