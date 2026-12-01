"""
baseline_main_structured.py — train a single low-rank network on the structured DMS task.

The stimulus is one-dimensional (D=1): the scalar level is written directly into the single
input channel. The network is trained on cfg.structured_train_levels() (the stimulus levels
minus the held-out interpolation levels); its generalization is tracked during training on the
held-out interpolation levels, and final accuracy is reported on the training, interpolation
and extrapolation sets.

With cfg.use_fullrank_init, training follows the full-rank -> SVD -> low-rank framework: a
full-rank network is trained first, its recurrent weight is truncated to rank R by SVD to
initialise the low-rank network, which is then trained through the delay curriculum. All
settings come from config.py. (The networks reported in the thesis are produced by the
seed sweeps grid_overnight.py / grid_closing.py, which apply the same recipe at scale.)
"""

import os
import sys
import hashlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import numpy as np

import structured.config as cfg
from shared.models import ContinuousRNN, LowRankRNN
from structured.train_eval import train_structured, eval_structured
from shared.plots import plot_learning_curves



def main():
    # This entry point is for the structured task; the random-vocabulary task lives in random_encoding/.
    if cfg.input_mode != "structured":
        print(f"cfg.input_mode == {cfg.input_mode!r}; this script is for 'structured'. "
              f"Use the random_encoding training scripts for random/vocab mode.")
        return

    device = cfg.device
    D = cfg.struct_embedding_dim
    assert D == 1, "structured samplers/probes are D=1-specific; set struct_embedding_dim = 1"    # work with only 1 dimensional stimuli

    train_levels  = cfg.structured_train_levels()
    val_levels    = cfg.heldout_levels          # interpolation (within range, unseen)
    extrap_levels = cfg.extrapolation_levels    # outside trained range

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    print(f"[structured] D={D} | train={train_levels}")
    print(f"[structured] heldout(interp)={val_levels} | extrapolation={extrap_levels}")

    _here = os.path.dirname(os.path.abspath(__file__))
    # Checkpoints live under: trained models/structured input/{nonlinearity}/rank{R}.
    # (The networks used in the thesis are produced by grid_closing.py, under grid_runs/.)
    _struct_root = os.path.join(_here, "..", "trained models", "structured input", cfg.nonlinearity)
    _lr_dir = os.path.join(_struct_root, f"rank{cfg.rank}")
    os.makedirs(_lr_dir, exist_ok=True)
    lr_ckpt = os.path.join(_lr_dir, f"dms_structured_h{cfg.hidden_size}_D{D}_r{cfg.rank}_s{cfg.seed}.pt")

    if cfg.use_fullrank_init:
        # Option A: full-rank pretrain -> SVD -> LowRankRNN, with checkpoint caching.
        # Cache identity = everything that makes two full-rank runs non-interchangeable:
        # seed, lr_fullrank, hidden_size, struct_embedding_dim, and the ACTUAL training
        # level set (hashed). Hashing train_levels (not just stimulus_levels) means a change
        # to either stimulus_levels or heldout_levels yields a different filename, so a model
        # trained on the old +-2 levels is NOT silently reused for the new +-4 levels.
        levels_hash = hashlib.md5(",".join(f"{s:g}" for s in sorted(train_levels)).encode()).hexdigest()[:8]
        # nonlinearity is part of the cache identity: a full-rank tanh net must NOT be reused
        # as the SVD seed for a softplus low-rank model. tanh keeps the legacy (suffix-free)
        # filename so existing caches still match.
        nl_tag = "" if cfg.nonlinearity == "tanh" else f"_{cfg.nonlinearity}"
        fr_ckpt = os.path.join(_struct_root, "fullrank",
            f"fullrank_structured_h{cfg.hidden_size}_D{D}_seed{cfg.seed}_lr{cfg.lr_fullrank:g}_levels{levels_hash}{nl_tag}.pt")

        cache_mode = getattr(cfg, "fullrank_cache_mode", "reuse")
        if cache_mode not in ("reuse", "retrain", "reuse_only"):
            raise ValueError(f"fullrank_cache_mode must be reuse/retrain/reuse_only, got {cache_mode!r}")
        exists = os.path.exists(fr_ckpt)

        model_fr = ContinuousRNN(input_size=D, hidden_size=cfg.hidden_size, output_size=1,
                                 alpha=cfg.alpha, train_input_weights=True, noise_std_h=cfg.noise_std_h,
                                 nonlinearity=cfg.nonlinearity).to(device)

        if cache_mode == "reuse_only" and not exists:
            raise FileNotFoundError(
                f"fullrank_cache_mode='reuse_only' but no cached full-rank checkpoint at:\n  {fr_ckpt}\n"
                f"Check that seed / lr_fullrank / hidden_size / struct_embedding_dim / level-set match a prior run.")

        if exists and cache_mode in ("reuse", "reuse_only"):
            fr = torch.load(fr_ckpt, map_location=device, weights_only=False)
            model_fr.load_state_dict(fr["state_dict"])
            print(f"[full-rank] REUSED cached checkpoint: {os.path.basename(fr_ckpt)}")
            print(f"[full-rank]   seed={fr.get('seed','?')} lr={fr.get('lr_fullrank','?')} "
                  f"steps_run={fr.get('steps_run','?')} | "
                  f"final train_acc={fr.get('train_acc', float('nan')):.3f} "
                  f"val_acc={fr.get('val_acc', float('nan')):.3f}")
        else:
            if cache_mode == "retrain":
                why = "retrain: overwriting existing cache" if exists else "retrain: no existing cache"
            else:
                why = "no matching cache found"
            print(f"[full-rank] TRAINING fresh ({why}) -> will cache to {os.path.basename(fr_ckpt)}")
            os.makedirs(os.path.dirname(fr_ckpt), exist_ok=True)
            # Full-rank now KEEPS ITS BEST, same criterion as low-rank (combined = mean_train + val).
            # train_structured writes the best model to fr_ckpt during training.
            _, ah_fr, vh_fr = train_structured(model=model_fr, train_levels=train_levels, dt=cfg.dT, timings=cfg.timings,
                same_fraction=cfg.same_fraction, device=device, seed=cfg.seed,
                steps=cfg.steps_fullrank, batch_size=cfg.batch_size, lr=cfg.lr_fullrank, clip_gradient=1.0,
                noise_std_x=cfg.noise_std_x, print_every=300, val_levels=val_levels, use_lr_rec_scale=False,
                save_best=cfg.save_best, save_path=fr_ckpt, test_levels=extrap_levels)

            if cfg.save_best and os.path.exists(fr_ckpt):
                # reload the BEST weights so the SVD seed for the low-rank stage uses the best
                # full-rank model, not the final training step.
                best_fr = torch.load(fr_ckpt, map_location=device, weights_only=False)
                model_fr.load_state_dict(best_fr["state_dict"])
                fr_train_acc = float(best_fr.get("train_acc", float("nan")))
                fr_val_acc = float(best_fr.get("val_acc", float("nan")))
                best_step = best_fr.get("step")
            else:
                # save_best disabled (or nothing beat the initial): keep the final model
                fr_train_acc = float(np.mean(ah_fr[-300:])) if ah_fr else float("nan")
                fr_val_acc = float(vh_fr[-1]) if vh_fr else float("nan")
                best_step = None

            # re-save with the full cache metadata (needed by the 'reuse' branch) on top of
            # the chosen (best) weights.
            torch.save({
                "state_dict": model_fr.state_dict(),
                "seed": cfg.seed,
                "lr_fullrank": cfg.lr_fullrank,
                "steps_configured": cfg.steps_fullrank,
                "steps_run": len(ah_fr),
                "best_step": best_step,
                "stimulus_levels": list(cfg.stimulus_levels),
                "train_levels": list(train_levels),
                "hidden_size": cfg.hidden_size,
                "struct_embedding_dim": D,
                "nonlinearity": cfg.nonlinearity,
                "train_acc": fr_train_acc,
                "val_acc": fr_val_acc,
            }, fr_ckpt)
            print(f"[full-rank] SAVED BEST {os.path.basename(fr_ckpt)} | "
                  f"best_step={best_step} steps_run={len(ah_fr)} "
                  f"train_acc={fr_train_acc:.3f} val_acc={fr_val_acc:.3f}")

        U, S, V = np.linalg.svd(model_fr.W_rec.detach().cpu().numpy())
        m_init = torch.from_numpy(S[:cfg.rank] * U[:, :cfg.rank]).to(device) * cfg.hidden_size ** 0.5
        n_init = torch.from_numpy(V[:cfg.rank, :].T).to(device) * cfg.hidden_size ** 0.5
        model = LowRankRNN(input_size=D, hidden_size=cfg.hidden_size, output_size=1, rank=cfg.rank,
                           alpha=cfg.alpha, noise_std_h=cfg.noise_std_h, train_input_weights=True,
                           W_in_init=model_fr.W_in.detach(), m_init=m_init, n_init=n_init,
                           W_out_init=model_fr.W_out.detach(), nonlinearity=cfg.nonlinearity).to(device)
        print("Initialised LowRankRNN from full-rank SVD.")
    else:
        # Option B: train LowRankRNN directly from random init (not used in thesis)
        model = LowRankRNN(input_size=D, hidden_size=cfg.hidden_size, output_size=1, rank=cfg.rank,
                           alpha=cfg.alpha, noise_std_h=cfg.noise_std_h, train_input_weights=True,
                           nonlinearity=cfg.nonlinearity).to(device)
        print("Initialised LowRankRNN from random init.")

    print(f"LowRankRNN | hidden={cfg.hidden_size} | rank={cfg.rank} | D={D}")

    # curriculum: structured-specific if defined, else the shared one
    curriculum = getattr(cfg, "curriculum_structured", cfg.curriculum)
    lr_rec_scale = cfg.hidden_size / cfg.lr_rec_ref_size
    loss_hist, acc_hist, val_acc_hist = [], [], []
    for stage, c in enumerate(curriculum):
        stage_timings = {**cfg.timings, "delay_duration_max": c["delay_duration_max"]}
        print(f"\n--- Curriculum stage {stage+1}/{len(curriculum)} | "
              f"delay_max={c['delay_duration_max']}ms | lr={c['lr']} ---")
        lh, ah, vh = train_structured(model=model, train_levels=train_levels, dt=cfg.dT,
            timings=stage_timings, same_fraction=cfg.same_fraction, device=device,
            seed=cfg.seed + stage, steps=c["steps"], batch_size=cfg.batch_size, lr=c["lr"],
            lr_rec_scale=lr_rec_scale, use_lr_rec_scale=cfg.use_lr_rec_scale, noise_std_x=cfg.noise_std_x,
            clip_gradient=c["clip_gradient"], print_every=300, val_levels=val_levels,
            save_best=cfg.save_best, save_path=lr_ckpt, test_levels=extrap_levels)
        loss_hist += lh; acc_hist += ah; val_acc_hist += vh

    if not cfg.save_best:
        torch.save({'state_dict': model.state_dict(), 'train_levels': train_levels,
                    'val_levels': val_levels, 'extrapolation_levels': extrap_levels,
                    'nonlinearity': cfg.nonlinearity}, lr_ckpt)
        print(f"Saved structured low-rank model to {lr_ckpt}")

    plot_learning_curves(loss_hist, acc_hist)

    _, a_tr = eval_structured(model, train_levels,  cfg.dT, cfg.timings,
                              same_fraction=cfg.same_fraction, device=device, seed=cfg.seed + 100)
    _, a_in = eval_structured(model, val_levels,    cfg.dT, cfg.timings,
                              same_fraction=cfg.same_fraction, device=device, seed=cfg.seed + 200)
    _, a_ex = eval_structured(model, extrap_levels, cfg.dT, cfg.timings,
                              same_fraction=cfg.same_fraction, device=device, seed=cfg.seed + 300)
    print(f"\n--- Structured results (rank={cfg.rank}, D={D}) ---")
    print(f"Train levels accuracy        : {a_tr:.3f}")
    print(f"Interpolation (held-out) acc : {a_in:.3f}")
    print(f"Extrapolation acc            : {a_ex:.3f}")


if __name__ == "__main__":
    main()
