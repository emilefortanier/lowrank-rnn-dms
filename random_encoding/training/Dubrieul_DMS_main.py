import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import numpy as np
import matplotlib.pyplot as plt

import random_encoding.config as cfg
from shared.models import ContinuousRNN, LowRankRNN
from random_encoding.train_eval import train_dubrieul, eval_dubrieul
from shared.plots import plot_learning_curves

FORCE_RETRAIN = True   # set True to retrain even if a model exists


def main():
    embed_dim = 2
    device = cfg.device  # train device on MPS

    #seed initialisation
    g_train = torch.Generator(device="cpu")
    g_train.manual_seed(10)

    torch.manual_seed(cfg.seed)
    _here = os.path.dirname(os.path.abspath(__file__))
    lowrank_ckpt_path = os.path.join(_here,
                                     f"../trained models/DMS Dubrieul lr models/dms_lowrank_h{cfg.hidden_size}_e2_r{cfg.rank}.pt")


    if cfg.use_fullrank_init:
        # ── Option A: train full-rank first, SVD → LowRankRNN ──
        model_fr = ContinuousRNN(
            input_size=embed_dim,
            hidden_size=cfg.hidden_size,
            output_size=1,
            alpha=cfg.alpha,
            train_input_weights=True,
            noise_std_h=cfg.noise_std_h,
        ).to(device)

        ckpt_path = os.path.join(_here, f"../trained models/DMS Dubrieul fr models/dms_fullrank_h{cfg.hidden_size}_e2.pt")
        if os.path.exists(ckpt_path) and not FORCE_RETRAIN:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model_fr.load_state_dict(ckpt['state_dict'] if 'state_dict' in ckpt else ckpt)
            print(f"Loaded full-rank model from {ckpt_path}, skipping training.")
        else:
            train_dubrieul(
                model=model_fr,
                dt=cfg.dT, timings=cfg.timings, device=device, seed=cfg.seed,
                steps=cfg.steps_fullrank, batch_size=cfg.batch_size,
                lr=cfg.lr_fullrank, clip_gradient=1.0,
                print_every=300,
                save_best=cfg.save_best, save_path=ckpt_path,
            )

        u, s, v = np.linalg.svd(model_fr.W_rec.detach().cpu().numpy())

        # Singular value spectrum — check if top-2 dominate (required for rank-2 transfer)
        plt.figure(figsize=(6, 3))
        plt.plot(s[:20], 'o-')
        plt.axvline(cfg.rank - 1, color='red', linestyle='--', label=f'rank={cfg.rank} cutoff')
        plt.xlabel('index')
        plt.ylabel('singular value')
        plt.title(f'W_rec singular value spectrum (top 20) | N={cfg.hidden_size}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(_here, f"../trained models/DMS Dubrieul fr models/svd_spectrum_h{cfg.hidden_size}.png"), dpi=150)
        plt.show()
        print(f"Top 5 singular values: {s[:5].round(4)}")
        print(f"Ratio s[1]/s[2] (dominance): {s[1]/s[2]:.2f}  (higher = cleaner rank-{cfg.rank} structure)")

        m_init = torch.from_numpy(s[:cfg.rank] * u[:, :cfg.rank]).to(device) * cfg.hidden_size ** 0.5
        n_init = torch.from_numpy(v[:cfg.rank, :].T).to(device) * cfg.hidden_size ** 0.5
        model_lr = LowRankRNN(
            input_size=embed_dim, hidden_size=cfg.hidden_size, output_size=1,
            rank=cfg.rank, alpha=cfg.alpha, noise_std_h=cfg.noise_std_h,
            train_input_weights=True,
            W_in_init=model_fr.W_in.detach(),
            m_init=m_init, n_init=n_init,
            W_out_init=model_fr.W_out.detach(),
        ).to(device)
        print("Initialised LowRankRNN from full-rank SVD.")
    else:
        # ── Option B: train LowRankRNN directly from random init ─────────────────
        model_lr = LowRankRNN(
            input_size=embed_dim, hidden_size=cfg.hidden_size, output_size=1,
            rank=cfg.rank, alpha=cfg.alpha, noise_std_h=cfg.noise_std_h,
            train_input_weights=True,
        ).to(device)
        print("Initialised LowRankRNN from random init (no full-rank pre-training).")

    print(f"LowRankRNN | hidden={cfg.hidden_size} | rank={cfg.rank} | "
          f"params in W_rec: {2 * cfg.hidden_size * cfg.rank} "
          f"(vs full-rank: {cfg.hidden_size ** 2})")

    # Curriculum training — all hyperparameters come from cfg.curriculum
    lr_rec_scale = cfg.hidden_size / cfg.lr_rec_ref_size

    loss_hist, acc_hist = [], []
    for stage, c in enumerate(cfg.curriculum):
        stage_timings = {**cfg.timings, "delay_duration_max": c["delay_duration_max"]}
        print(f"\n--- Curriculum stage {stage+1}/{len(cfg.curriculum)} | "
              f"delay_max={c['delay_duration_max']}ms | lr={c['lr']} | "
              f"lr_m/n={c['lr'] * lr_rec_scale:.2e} ---")
        lh, ah = train_dubrieul(
            model=model_lr,
            dt=cfg.dT,
            timings=stage_timings,
            device=device,
            use_lr_rec_scale=cfg.use_lr_rec_scale,
            seed=cfg.seed + stage,
            steps=c["steps"],
            batch_size=cfg.batch_size,
            lr=c["lr"],
            lr_rec_scale=lr_rec_scale,
            clip_gradient=c["clip_gradient"],
            print_every=300,
            save_best=cfg.save_best,
            save_path=lowrank_ckpt_path,
        )
        loss_hist += lh; acc_hist += ah

    if not cfg.save_best:
        torch.save({ 'state_dict': model_lr.state_dict(),}, lowrank_ckpt_path)
        print(f"Saved low-rank model to {lowrank_ckpt_path}")

    plot_learning_curves(loss_hist, acc_hist)

    _, acc_final = eval_dubrieul(
        model=model_lr,
        dt=cfg.dT, timings=cfg.timings,
        device=device, seed=cfg.seed + 100, batch_size=2000,
    )
    print(f"\n--- Dubreuil DMS results (rank={cfg.rank}) ---")
    print(f"Final accuracy : {acc_final:.3f}")


if __name__ == "__main__":
    main()






