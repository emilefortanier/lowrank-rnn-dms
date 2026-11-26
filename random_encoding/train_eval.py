"""random_encoding/train_eval.py — training & evaluation for random-vocab + Dubreuil DMS."""
import time
import numpy as np
import torch
from shared.losses import loss_mse, accuracy_dms
from .data import sample_batch_dms_window, sample_batch_dms_dubrieul


def train_restricted_positions(
    model,
    vocab_train,
    embed_dim,
    total_dim,
    train_starts,
    dt,
    timings,
    context_scale=75.0,
    use_context=True,
    device="cpu",
    seed=0,
    steps=12000,
    batch_size=128,
    lr=1e-3,
    noise_std_x=3e-2,
    print_every=300,
    acc_min=0.9,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    opt = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )

    loss_hist = []
    acc_hist = []
    start_hist = []

    start_idx = train_starts[torch.randint(
        low=0, high=len(train_starts), size=(1,), generator=g,
    ).item()]

    model.train()
    t_interval = time.time()
    for step in range(steps):

        x, y, mask, _, _ = sample_batch_dms_window(
            start_idx=start_idx,
            embed_dim=embed_dim,
            total_dim=total_dim,
            batch_size=batch_size,
            vocab=vocab_train,
            dt=dt,
            **timings,
            context_scale=context_scale,
            use_context=use_context,
            generator=g,
            device=device,
            noise_std_x=noise_std_x,
        )

        output = model(x)
        loss = loss_mse(output, y, mask)
        acc = accuracy_dms(output, y, mask)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if acc.item() >= acc_min:
            possible_starts = [s for s in train_starts if s != start_idx]
            if len(possible_starts) > 0:
                rand_i = torch.randint(
                    low=0, high=len(possible_starts), size=(1,), generator=g,
                ).item()
                start_idx = possible_starts[rand_i]

        loss_hist.append(loss.item())
        acc_hist.append(acc.item())
        start_hist.append(start_idx)

        if (step + 1) % print_every == 0:
            elapsed = time.time() - t_interval
            print(
                f"step {step+1}/{steps} | "
                f"start_idx={start_idx:02d} | "
                f"c={start_idx/context_scale:.3f} | "
                f"loss={loss.item():.4f} | "
                f"train_acc={acc.item():.3f} | "
                f"{elapsed:.1f}s/{print_every}steps"
            )
            t_interval = time.time()

    return loss_hist, acc_hist, start_hist


def train_simple(
    model,
    vocab_train,
    embed_dim,
    dt,
    timings,
    device="cpu",
    seed=0,
    steps=12000,
    batch_size=128,
    lr=1e-3,
    lr_rec_scale=1.0,
    use_lr_rec_scale=True,
    noise_std_x=3e-2,
    clip_gradient=None,
    print_every=300,
    early_stop_acc_train=0.95,
    early_stop_acc_val = 0.90,
    early_stop_window=300,
    vocab_val=None,
    save_best=False,
    save_path=None,
    vocab_test=None,
):
    """
    Simplified training: total_dim == embed_dim, start_idx always 0,
    Baseline DMS performance.

    Stops early if mean train accuracy over the last `early_stop_window` steps
    >= early_stop_acc AND (if vocab_val provided) the latest val_acc >= early_stop_acc.
    Set early_stop_acc=None to disable.

    lr_rec_scale: multiplier on lr for recurrent weights (m, n) only.
                  Use lr_rec_scale = N / N_ref (e.g. 4096/512 = 8) to compensate
                  for the 1/N gradient factor when training larger networks.
    use_lr_rec_scale: if False, single lr for all params (Dubreuil's approach).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    if use_lr_rec_scale:
        rec_params   = [p for name, p in model.named_parameters() if p.requires_grad and name in ('m', 'n')]
        other_params = [p for name, p in model.named_parameters() if p.requires_grad and name not in ('m', 'n')]
        opt = torch.optim.Adam([
            {'params': rec_params,   'lr': lr * lr_rec_scale},
            {'params': other_params, 'lr': lr},
        ])
    else:
        opt = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr
        )

    loss_hist = []
    acc_hist = []
    val_acc_hist = []
    best_combined = -1.0

    model.train()
    t_interval = time.time()
    for step in range(steps):
        x, y, mask, _, _ = sample_batch_dms_window(
            start_idx=0,
            embed_dim=embed_dim,
            total_dim=embed_dim,
            batch_size=batch_size,
            vocab=vocab_train,
            dt=dt,
            **timings,
            context_scale=1.0,
            use_context=False,
            generator=g,
            device=device,
            noise_std_x=noise_std_x,
        )

        output = model(x)
        loss = loss_mse(output, y, mask)
        acc = accuracy_dms(output, y, mask)

        opt.zero_grad()
        loss.backward()
        if clip_gradient is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_gradient)
        opt.step()

        loss_hist.append(loss.item())
        acc_hist.append(acc.item())

        if (step + 1) % print_every == 0:
            elapsed = time.time() - t_interval

            if vocab_val is not None:
                _, val_acc = eval_simple(
                    model=model, vocab=vocab_val, embed_dim=embed_dim,
                    dt=dt, timings=timings, device=device,
                    seed=seed + step, batch_size=512, noise_std_x=noise_std_x,
                )
                val_acc_hist.append(val_acc)
                model.train()

                train_acc_mean = np.mean(acc_hist[-print_every:])
                print(
                    f"step {step+1}/{steps} | "
                    f"loss={loss.item():.4f} | "
                    f"train_acc={acc.item():.3f} (mean={train_acc_mean:.3f}) | "
                    f"val_acc={val_acc:.3f} | "
                    f"{elapsed:.1f}s/{print_every}steps"
                )

                # save best: maximise mean_train_acc + val_acc
                if save_best and save_path is not None:
                    combined = train_acc_mean + val_acc
                    if combined > best_combined:
                        best_combined = combined
                        torch.save({
                            'state_dict': model.state_dict(),
                            'vocab_train': vocab_train,
                            'vocab_val':   vocab_val,
                            'vocab_test':  vocab_test,
                            'step':        step + 1,
                            'train_acc':   train_acc_mean,
                            'val_acc':     val_acc,
                            'combined':    combined,
                        }, save_path)
                        print(f"  -> new best (mean_train={train_acc_mean:.3f} + val={val_acc:.3f} = {combined:.3f}), saved.")
            else:
                print(
                    f"step {step+1}/{steps} | "
                    f"loss={loss.item():.4f} | "
                    f"train_acc={acc.item():.3f} | "
                    f"{elapsed:.1f}s/{print_every}steps"
                )
            t_interval = time.time()

        # early stopping: train acc sustained >= threshold, AND val acc >= threshold
        if (early_stop_acc_train is not None
                and len(acc_hist) >= early_stop_window
                and np.mean(acc_hist[-early_stop_window:]) >= early_stop_acc_train):
            if vocab_val is None or (len(val_acc_hist) > 0 and val_acc_hist[-1] >= early_stop_acc_val):
                print(f"Early stop at step {step+1}: "
                      f"mean train acc = {np.mean(acc_hist[-early_stop_window:]):.3f}"
                      + (f" | val acc = {val_acc_hist[-1]:.3f}" if val_acc_hist else ""))
                break

    return loss_hist, acc_hist, val_acc_hist


def finetune_support(
    model,
    vocab_train,
    embed_dim,
    dt,
    timings,
    device="cpu",
    seed=0,
    steps=300,
    batch_size=128,
    lr=1e-3,
    noise_std_x=3e-2,
    clip_gradient=None,
    print_every=100,
    vocab_val=None,
    save_best=False,
    save_path=None,
    vocab_test=None,
):
    """
    Fine-tune a SupportLowRankRNN by resampling the gaussian basis at every step.
    The coefficients (m_coeffs, n_coeffs, etc.) are optimised while the basis is
    treated as a random variable — so the learned coefficients generalise to any
    fresh basis draw at test time.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    opt = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )

    loss_hist = []
    acc_hist = []
    val_acc_hist = []
    best_combined = -1.0

    model.train()
    t_interval = time.time()
    for step in range(steps):
        # resample gaussian basis and recompute proxy parameters
        model.resample_basis()

        x, y, mask, _, _ = sample_batch_dms_window(
            start_idx=0,
            embed_dim=embed_dim,
            total_dim=embed_dim,
            batch_size=batch_size,
            vocab=vocab_train,
            dt=dt,
            **timings,
            context_scale=1.0,
            use_context=False,
            generator=g,
            device=device,
            noise_std_x=noise_std_x,
        )

        output = model(x)
        loss = loss_mse(output, y, mask)
        acc = accuracy_dms(output, y, mask)

        opt.zero_grad()
        loss.backward()
        if clip_gradient is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_gradient)
        opt.step()
        # recompute proxies with updated coefficients (same basis) so they stay in sync
        model._define_proxy_parameters()

        loss_hist.append(loss.item())
        acc_hist.append(acc.item())

        if (step + 1) % print_every == 0:
            elapsed = time.time() - t_interval

            if vocab_val is not None:
                model.resample_basis()   # fresh basis for evaluation
                _, val_acc = eval_simple(
                    model=model, vocab=vocab_val, embed_dim=embed_dim,
                    dt=dt, timings=timings, device=device,
                    seed=seed + step, batch_size=512, noise_std_x=noise_std_x,
                )
                val_acc_hist.append(val_acc)
                model.train()

                train_acc_mean = np.mean(acc_hist[-print_every:])
                print(
                    f"step {step+1}/{steps} | "
                    f"loss={loss.item():.4f} | "
                    f"train_acc={acc.item():.3f} (mean={train_acc_mean:.3f}) | "
                    f"val_acc={val_acc:.3f} | "
                    f"{elapsed:.1f}s/{print_every}steps"
                )

                if save_best and save_path is not None:
                    combined = train_acc_mean + val_acc
                    if combined > best_combined:
                        best_combined = combined
                        torch.save({
                            'state_dict': model.state_dict(),
                            'vocab_train': vocab_train,
                            'vocab_val':   vocab_val,
                            'vocab_test':  vocab_test,
                            'step':        step + 1,
                            'train_acc':   train_acc_mean,
                            'val_acc':     val_acc,
                            'combined':    combined,
                        }, save_path)
                        print(f"  -> new best (mean_train={train_acc_mean:.3f} + val={val_acc:.3f} = {combined:.3f}), saved.")
            else:
                train_acc_mean = np.mean(acc_hist[-print_every:])
                print(
                    f"step {step+1}/{steps} | "
                    f"loss={loss.item():.4f} | "
                    f"train_acc={acc.item():.3f} (mean={train_acc_mean:.3f}) | "
                    f"{elapsed:.1f}s/{print_every}steps"
                )
            t_interval = time.time()

    return loss_hist, acc_hist, val_acc_hist


def eval_simple(
    model,
    vocab,
    embed_dim,
    dt,
    timings,
    device="cpu",
    seed=123,
    batch_size=2000,
    noise_std_x=3e-2,
):
    """Evaluate the simple baseline (total_dim == embed_dim, start_idx=0)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    model.eval()
    with torch.no_grad():
        x, y, mask, _, _ = sample_batch_dms_window(
            start_idx=0,
            embed_dim=embed_dim,
            total_dim=embed_dim,
            batch_size=batch_size,
            vocab=vocab,
            dt=dt,
            **timings,
            context_scale=1.0,
            use_context=False,
            generator=g,
            device=device,
            noise_std_x=noise_std_x,
        )
        output = model(x)
        loss = loss_mse(output, y, mask).item()
        acc = accuracy_dms(output, y, mask).item()

    return loss, acc


def eval_over_starts(
    model,
    vocab,
    embed_dim,
    total_dim,
    eval_starts,
    dt,
    timings,
    context_scale=75.0,
    use_context=True,
    device="cpu",
    seed=123,
    batch_size=2000,
    noise_std_x=3e-2,
):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    starts = []
    losses = []
    accs = []

    model.eval()
    with torch.no_grad():
        for start_idx in eval_starts:
            x, y, mask, _, _ = sample_batch_dms_window(
                start_idx=start_idx,
                embed_dim=embed_dim,
                total_dim=total_dim,
                batch_size=batch_size,
                vocab=vocab,
                dt=dt,
                **timings,
                context_scale=context_scale,
                use_context=use_context,
                generator=g,
                device=device,
                noise_std_x=noise_std_x,
            )

            output = model(x)
            loss = loss_mse(output, y, mask).item()
            acc = accuracy_dms(output, y, mask).item()

            starts.append(start_idx)
            losses.append(loss)
            accs.append(acc)

    return starts, losses, accs

def train_dubrieul(
    model,
    dt,
    timings,
    device="cpu",
    seed=0,
    steps=12000,
    batch_size=128,
    lr=1e-3,
    lr_rec_scale=1.0,
    use_lr_rec_scale=True,
    clip_gradient=None,
    print_every=300,
    early_stop_acc=None,
    early_stop_window=300,
    save_best=False,
    save_path=None,
):
    """
    Training for Dubreuil-style DMS: 2 fixed stimuli A=(1,0), B=(0,1).
    No vocab — stimuli are fixed, so no train/val/test split needed.

    lr_rec_scale: multiplier on lr for recurrent weights (m, n) only.
                  Use lr_rec_scale = N / N_ref (e.g. 4096/512 = 8) to compensate
                  for the 1/N gradient factor when training larger networks.
    use_lr_rec_scale: if False, single lr for all params (Dubreuil's approach).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    if use_lr_rec_scale:
        rec_params   = [p for name, p in model.named_parameters() if p.requires_grad and name in ('m', 'n')]
        other_params = [p for name, p in model.named_parameters() if p.requires_grad and name not in ('m', 'n')]
        opt = torch.optim.Adam([
            {'params': rec_params,   'lr': lr * lr_rec_scale},
            {'params': other_params, 'lr': lr},
        ])
    else:
        opt = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr
        )

    loss_hist = []
    acc_hist = []
    best_acc = -1.0

    model.train()
    t_interval = time.time()
    for step in range(steps):
        x, y, mask = sample_batch_dms_dubrieul(
            batch_size=batch_size,
            dt=dt,
            **timings,
            generator=g,
            device=device,
        )

        output = model(x)
        loss = loss_mse(output, y, mask)
        acc = accuracy_dms(output, y, mask)

        opt.zero_grad()
        loss.backward()
        if clip_gradient is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_gradient)
        opt.step()

        loss_hist.append(loss.item())
        acc_hist.append(acc.item())

        if (step + 1) % print_every == 0:
            elapsed = time.time() - t_interval
            train_acc_mean = np.mean(acc_hist[-print_every:])
            print(
                f"step {step+1}/{steps} | "
                f"loss={loss.item():.4f} | "
                f"train_acc={acc.item():.3f} (mean={train_acc_mean:.3f}) | "
                f"{elapsed:.1f}s/{print_every}steps"
            )

            if save_best and save_path is not None:
                if train_acc_mean > best_acc:
                    best_acc = train_acc_mean
                    torch.save({
                        'state_dict': model.state_dict(),
                        'step':        step + 1,
                        'train_acc':   train_acc_mean,
                    }, save_path)
                    print(f"  -> new best (mean_train={train_acc_mean:.3f}), saved.")

            t_interval = time.time()

        if (early_stop_acc is not None
                and len(acc_hist) >= early_stop_window
                and np.mean(acc_hist[-early_stop_window:]) >= early_stop_acc):
            print(f"Early stop at step {step+1}: "
                  f"mean train acc = {np.mean(acc_hist[-early_stop_window:]):.3f}")
            break

    return loss_hist, acc_hist


def eval_dubrieul(
    model,
    dt,
    timings,
    device="cpu",
    seed=123,
    batch_size=2000,
):
    """Evaluate on Dubreuil-style DMS (2 fixed stimuli, fresh random batch of trials)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    model.eval()
    with torch.no_grad():
        x, y, mask = sample_batch_dms_dubrieul(
            batch_size=batch_size,
            dt=dt,
            **timings,
            generator=g,
            device=device,
        )
        output = model(x)
        loss = loss_mse(output, y, mask).item()
        acc = accuracy_dms(output, y, mask).item()

    return loss, acc


def finetune_support_dubrieul(
    model,
    dt,
    timings,
    device="cpu",
    seed=0,
    steps=300,
    batch_size=128,
    lr=1e-3,
    clip_gradient=None,
    print_every=100,
    save_best=False,
    save_path=None,
):
    """
    Fine-tune a SupportLowRankRNN on Dubreuil-style DMS (2 fixed stimuli, no vocab).
    Resamples the gaussian basis at every step so coefficients generalise to any fresh basis.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    opt = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )

    loss_hist = []
    acc_hist = []
    best_acc = -1.0

    model.train()
    t_interval = time.time()
    for step in range(steps):
        model.resample_basis()

        x, y, mask = sample_batch_dms_dubrieul(
            batch_size=batch_size,
            dt=dt,
            **timings,
            generator=g,
            device=device,
        )

        output = model(x)
        loss = loss_mse(output, y, mask)
        acc = accuracy_dms(output, y, mask)

        opt.zero_grad()
        loss.backward()
        if clip_gradient is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_gradient)
        opt.step()
        model._define_proxy_parameters()

        loss_hist.append(loss.item())
        acc_hist.append(acc.item())

        if (step + 1) % print_every == 0:
            elapsed = time.time() - t_interval
            train_acc_mean = np.mean(acc_hist[-print_every:])
            print(
                f"step {step+1}/{steps} | "
                f"loss={loss.item():.4f} | "
                f"train_acc={acc.item():.3f} (mean={train_acc_mean:.3f}) | "
                f"{elapsed:.1f}s/{print_every}steps"
            )

            if save_best and save_path is not None:
                if train_acc_mean > best_acc:
                    best_acc = train_acc_mean
                    torch.save({'state_dict': model.state_dict()}, save_path)
                    print(f"  -> new best (mean_train={train_acc_mean:.3f}), saved.")
            t_interval = time.time()

    return loss_hist, acc_hist
