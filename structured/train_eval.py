"""structured/train_eval.py — training & evaluation for structured-mode (D=1 scalar level) DMS."""
import time
import numpy as np
import torch
from shared.losses import loss_mse, accuracy_dms
from .data import sample_batch_dms_structured



# ──────────────────────────────────────────────────────────────────────────────
# Structured-input mode (input_mode == "structured").
# SEPARATE from train_simple/eval_simple by design so the random-mode path is
# untouched; some intentional duplication is the tradeoff for that isolation.
# ──────────────────────────────────────────────────────────────────────────────
def eval_structured(model, levels, dt, timings,
                    same_fraction=0.5, device="cpu", seed=123, batch_size=2000, noise_std_x=0.0):
    """Evaluate structured-mode DMS on trials drawn from `levels` (exact-match labels)."""
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    model.eval()
    with torch.no_grad():
        x, y, mask, _, _ = sample_batch_dms_structured(
            batch_size=batch_size, levels=levels, dt=dt, **timings,
            same_fraction=same_fraction,
            generator=g, device=device, noise_std_x=noise_std_x)
        out = model(x)
        return loss_mse(out, y, mask).item(), accuracy_dms(out, y, mask).item()


def train_structured(model, train_levels, dt, timings,
                     same_fraction=0.5, device="cpu", seed=0, steps=12000, batch_size=128,
                     lr=1e-3, lr_rec_scale=1.0, use_lr_rec_scale=True, noise_std_x=0.0,
                     clip_gradient=None, print_every=300, early_stop_acc_train=0.98,
                     early_stop_loss=0.003, early_stop_window=300, val_levels=None,
                     save_best=False, save_path=None, test_levels=None):
    """
    Structured-mode training (input_mode == "structured"), mirroring train_simple but drawing
    scalar LEVELS from `train_levels` via sample_batch_dms_structured. `val_levels` = held-out
    interpolation levels for live generalization tracking. Separate from train_simple by design
    so the random-mode path is untouched.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    if use_lr_rec_scale:
        rec_params   = [p for n, p in model.named_parameters() if p.requires_grad and n in ('m', 'n')]
        other_params = [p for n, p in model.named_parameters() if p.requires_grad and n not in ('m', 'n')]
        opt = torch.optim.Adam([{'params': rec_params, 'lr': lr * lr_rec_scale},
                                {'params': other_params, 'lr': lr}])
    else:
        opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    loss_hist, acc_hist, val_acc_hist = [], [], []
    best_combined = -1.0    #intitial value
    model.train(); t_interval = time.time()    # put in training mode
    for step in range(steps):
        x, y, mask, _, _ = sample_batch_dms_structured(
            batch_size=batch_size, levels=train_levels, dt=dt, **timings,
            same_fraction=same_fraction,
            generator=g, device=device, noise_std_x=noise_std_x)
        output = model(x)
        loss = loss_mse(output, y, mask); acc = accuracy_dms(output, y, mask)
        opt.zero_grad(); loss.backward()
        if clip_gradient is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_gradient)
        opt.step()
        loss_hist.append(loss.item()); acc_hist.append(acc.item())

        if (step + 1) % print_every == 0:    # printing and keeping track of best performance (now based on mean(training accruacy last "print_every" steps) and val-accuracy")
            elapsed = time.time() - t_interval
            if val_levels is not None:
                _, val_acc = eval_structured(model=model, levels=val_levels, dt=dt, timings=timings,
                    same_fraction=same_fraction,
                    device=device, seed=seed + step, batch_size=512, noise_std_x=noise_std_x)
                val_acc_hist.append(val_acc); model.train()
                train_acc_mean = np.mean(acc_hist[-print_every:])
                print(f"step {step+1}/{steps} | loss={loss.item():.4f} | "
                      f"train_acc={acc.item():.3f} (mean={train_acc_mean:.3f}) | "
                      f"val_acc={val_acc:.3f} | {elapsed:.1f}s/{print_every}steps")
                if save_best and save_path is not None:
                    combined = train_acc_mean + val_acc
                    if combined > best_combined:
                        best_combined = combined
                        torch.save({'state_dict': model.state_dict(), 'train_levels': train_levels,
                                    'val_levels': val_levels, 'test_levels': test_levels,
                                    'step': step + 1,
                                    'train_acc': train_acc_mean, 'val_acc': val_acc,
                                    'combined': combined,
                                    'nonlinearity': getattr(model, 'nonlinearity', 'tanh')}, save_path)
                        print(f"  -> new best (mean_train={train_acc_mean:.3f} + val={val_acc:.3f} = {combined:.3f}), saved.")
            else:
                print(f"step {step+1}/{steps} | loss={loss.item():.4f} | "
                      f"train_acc={acc.item():.3f} | {elapsed:.1f}s/{print_every}steps")
            t_interval = time.time()

        # early stop on TRAIN accuracy + TRAIN loss (both over the last early_stop_window steps),
        # independent of val: stop once mean train acc >= early_stop_acc_train AND mean train
        # loss <= early_stop_loss. Either threshold can be set to None to disable that half.
        if (early_stop_acc_train is not None and early_stop_loss is not None
                and len(acc_hist) >= early_stop_window
                and np.mean(acc_hist[-early_stop_window:]) >= early_stop_acc_train
                and np.mean(loss_hist[-early_stop_window:]) <= early_stop_loss):
            print(f"Early stop at step {step+1}: mean train acc = "
                  f"{np.mean(acc_hist[-early_stop_window:]):.3f} | "
                  f"mean loss = {np.mean(loss_hist[-early_stop_window:]):.4f}")
            break
    return loss_hist, acc_hist, val_acc_hist
