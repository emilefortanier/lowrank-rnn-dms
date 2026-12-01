"""
grid_overnight.py — sweep training recipes to find which learning rates train each network.

The full-rank -> SVD -> low-rank pipeline only converges for some combinations of seed and
learning rate, so rather than guess, this script sweeps a grid and records what works. It
reuses the models and the train/eval helpers and writes only to its own output folder.

Per seed: nonlinearity (2) x rank (2) x full-rank learning rate (4) x low-rank LR scale (3)
= 48 low-rank runs, built on 8 full-rank pretrains (2 nonlinearities x 4 learning rates) that
are each reused across their 6 rank / LR-scale combinations.

Seeds are the outer loop and the run is time-boxed to BUDGET_HOURS, so it completes as many as
fit. The low-rank sweep is gated on the full-rank pretrain: if the full-rank network did not
learn (training accuracy < FR_MIN_ACC) its SVD initialisation is not useful, so the low-rank
runs for that seed/LR are skipped. Each result is written to grid_results.csv as it finishes,
and a restart resumes from what is already recorded, so a crash or timeout loses no work.
Output goes to trained models/grid_runs/.

Usage:
    python grid_overnight.py            # full sweep
    python grid_overnight.py --smoke    # quick sanity check
"""
import os, sys, csv, time, math
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import torch

import structured.config as cfg
from shared.models import ContinuousRNN, LowRankRNN
from structured.train_eval import train_structured, eval_structured

SMOKE = "--smoke" in sys.argv

#%% settings
BUDGET_HOURS = 8.0
HIDDEN       = cfg.hidden_size
D            = 1
NONLINS      = ["tanh", "softplus"]
RANKS        = [2, 3]
LR_FULLRANK  = [1e-5, 5e-5, 2e-4, 1e-3]  # full-rank learning rates we try (log-spaced)

LR_SCALES    = [0.3, 1.0, 3.0]
MAX_SEEDS    = 40                         # time box is what actually stops it
STEPS_FR     = cfg.steps_fullrank         # full-rank pretrain steps
# Only run the low-rank sweep when the full-rank pretrain reached this training accuracy; a
# full-rank network that stayed at chance gives a useless SVD initialisation, so it is skipped.
FR_MIN_ACC   = 0.80

if SMOKE:                               # tiny end-to-end sanity check
    BUDGET_HOURS = 0.2
    NONLINS, RANKS, LR_FULLRANK, LR_SCALES, MAX_SEEDS = ["softplus"], [2], [1e-3], [1.0], 1
    STEPS_FR, FR_MIN_ACC = 120, 0.6

device        = cfg.device
train_levels  = cfg.structured_train_levels()
val_levels    = cfg.heldout_levels
extrap_levels = cfg.extrapolation_levels

_here    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(_here, "..", "trained models", "grid_runs")
FR_DIR   = os.path.join(OUT_DIR, "_fullrank_seeds")
os.makedirs(FR_DIR, exist_ok=True)
_sfx     = "_smoke" if SMOKE else ""
CSV_PATH = os.path.join(OUT_DIR, f"grid_results{_sfx}.csv")     # low-rank results
FR_CSV   = os.path.join(OUT_DIR, f"fullrank_summary{_sfx}.csv") # full-rank result for every seed/LR

FIELDS = ["timestamp", "seed", "nl", "rank", "lr_fullrank", "lr_scale", "stage1_lr",
          "fr_train_acc", "fr_val_acc", "train_acc", "interp_acc", "extrap_acc",
          "lr_steps_run", "lr_steps_cfg", "early_stopped", "seconds"]
FR_FIELDS = ["timestamp", "seed", "nl", "lr_fullrank", "fr_train_acc", "fr_val_acc",
             "learned", "seconds"]


class BudgetExceeded(Exception):
    pass


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _append(path, fields, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()


def append_row(row):    _append(CSV_PATH, FIELDS, row)
def append_fr_row(row): _append(FR_CSV, FR_FIELDS, row)


def steps_for(stage):
    return 120 if SMOKE else stage["steps"]


def train_fullrank(nl, seed, lr_fr):
    """Train a full-rank net; return (model_fr, fr_train_acc, fr_val_acc, seconds)."""
    t_fr = time.time()
    fr_path = os.path.join(FR_DIR, f"fr_{nl}_frlr{lr_fr:g}_s{seed}.pt")
    model_fr = ContinuousRNN(input_size=D, hidden_size=HIDDEN, output_size=1, alpha=cfg.alpha,
                             train_input_weights=True, noise_std_h=cfg.noise_std_h,
                             nonlinearity=nl).to(device)
    log(f"  full-rank train | nl={nl} lr_fr={lr_fr:g} seed={seed} steps={STEPS_FR}")
    torch.manual_seed(seed); np.random.seed(seed)
    _, ah, vh = train_structured(
        model=model_fr, train_levels=train_levels, dt=cfg.dT, timings=cfg.timings,
        same_fraction=cfg.same_fraction, device=device, seed=seed, steps=STEPS_FR,
        batch_size=cfg.batch_size, lr=lr_fr, clip_gradient=1.0, noise_std_x=cfg.noise_std_x,
        print_every=(60 if SMOKE else 500), val_levels=val_levels, use_lr_rec_scale=False,
        save_best=True, save_path=fr_path, test_levels=extrap_levels)
    if os.path.exists(fr_path):                       # reload BEST full-rank weights for the SVD seed
        best = torch.load(fr_path, map_location=device, weights_only=False)
        model_fr.load_state_dict(best["state_dict"])
        fr_tr, fr_val = float(best.get("train_acc", float("nan"))), float(best.get("val_acc", float("nan")))
    else:
        fr_tr = float(np.mean(ah[-300:])) if ah else float("nan")
        fr_val = float(vh[-1]) if vh else float("nan")
    log(f"  full-rank done  | best train_acc={fr_tr:.3f} val_acc={fr_val:.3f} ({round(time.time()-t_fr)}s)")
    return model_fr, fr_tr, fr_val, round(time.time() - t_fr)


def svd_init(model_fr, rank):
    # SVD the full-rank W_rec and keep the top-R modes as the low-rank m / n. The sqrt(N)
    # factors cancel the explicit 1/N in W = m @ n.T / N, so the low-rank net starts as the
    # best rank-R approximation of the full-rank one.
    U, S, V = np.linalg.svd(model_fr.W_rec.detach().cpu().numpy())
    m_init = (torch.from_numpy(S[:rank] * U[:, :rank]).to(device) * HIDDEN ** 0.5).float()
    n_init = (torch.from_numpy(V[:rank, :].T).to(device) * HIDDEN ** 0.5).float()
    return m_init, n_init


def run_lowrank(nl, seed, lr_fr, rank, lr_scale, model_fr, fr_tr, fr_val):
    """Train one low-rank config through the curriculum, eval, and write a CSV row."""
    t_cfg = time.time()
    m_init, n_init = svd_init(model_fr, rank)
    net = LowRankRNN(input_size=D, hidden_size=HIDDEN, output_size=1, rank=rank, alpha=cfg.alpha,
                     noise_std_h=cfg.noise_std_h, train_input_weights=True,
                     W_in_init=model_fr.W_in.detach(), m_init=m_init, n_init=n_init,
                     W_out_init=model_fr.W_out.detach(), nonlinearity=nl).to(device)

    # train it through the delay curriculum: short -> full delay, learning rate stepping down
    steps_run = steps_cfg = 0
    for si, stage in enumerate(cfg.curriculum):
        st = {**cfg.timings, "delay_duration_max": stage["delay_duration_max"]}
        n_steps = steps_for(stage)
        steps_cfg += n_steps
        _, ah, _ = train_structured(
            model=net, train_levels=train_levels, dt=cfg.dT, timings=st,
            same_fraction=cfg.same_fraction, device=device, seed=seed + si, steps=n_steps,
            batch_size=cfg.batch_size, lr=stage["lr"] * lr_scale, use_lr_rec_scale=False,
            noise_std_x=cfg.noise_std_x, clip_gradient=stage["clip_gradient"],
            print_every=(60 if SMOKE else 1000), val_levels=None)
        steps_run += len(ah)

    # score it on the three level sets: trained, interpolation (in-range), extrapolation (out-of-range)
    _, a_tr = eval_structured(net, train_levels,  cfg.dT, cfg.timings, same_fraction=cfg.same_fraction, device=device, seed=seed + 100)
    _, a_in = eval_structured(net, val_levels,    cfg.dT, cfg.timings, same_fraction=cfg.same_fraction, device=device, seed=seed + 200)
    _, a_ex = eval_structured(net, extrap_levels, cfg.dT, cfg.timings, same_fraction=cfg.same_fraction, device=device, seed=seed + 300)

    ckpt = os.path.join(OUT_DIR, f"{nl}_r{rank}_frlr{lr_fr:g}_lr{lr_scale:g}_s{seed}.pt")
    torch.save({"state_dict": net.state_dict(), "nonlinearity": nl, "rank": rank, "seed": seed,
                "lr_fullrank": lr_fr, "lr_scale": lr_scale, "hidden_size": HIDDEN,
                "train_levels": train_levels, "val_levels": val_levels,
                "train_acc": a_tr, "interp_acc": a_in, "extrap_acc": a_ex}, ckpt)

    append_row({
        "timestamp": datetime.now().isoformat(timespec="seconds"), "seed": seed, "nl": nl,
        "rank": rank, "lr_fullrank": f"{lr_fr:g}", "lr_scale": lr_scale,
        "stage1_lr": f"{cfg.curriculum[0]['lr'] * lr_scale:g}",
        "fr_train_acc": round(fr_tr, 4), "fr_val_acc": round(fr_val, 4),
        "train_acc": round(a_tr, 4), "interp_acc": round(a_in, 4), "extrap_acc": round(a_ex, 4),
        "lr_steps_run": steps_run, "lr_steps_cfg": steps_cfg,
        "early_stopped": steps_run < steps_cfg, "seconds": round(time.time() - t_cfg)})
    log(f"    -> nl={nl} r={rank} lr_fr={lr_fr:g} lr_scale={lr_scale} | "
        f"train={a_tr:.3f} interp={a_in:.3f} extrap={a_ex:.3f} "
        f"({'early' if steps_run < steps_cfg else 'full'}, {round(time.time()-t_cfg)}s)")


def load_fullrank(nl, seed, lr_fr):
    """Reload a previously-trained full-rank net from its checkpoint. None if missing."""
    fr_path = os.path.join(FR_DIR, f"fr_{nl}_frlr{lr_fr:g}_s{seed}.pt")
    if not os.path.exists(fr_path):
        return None
    best = torch.load(fr_path, map_location=device, weights_only=False)
    m = ContinuousRNN(input_size=D, hidden_size=HIDDEN, output_size=1, alpha=cfg.alpha,
                      noise_std_h=cfg.noise_std_h, nonlinearity=nl).to(device)
    m.load_state_dict(best["state_dict"])
    return m


def load_progress():
    """Read existing CSVs so a restart RESUMES instead of redoing/duplicating work."""
    done_fr, fr_info, done_lr = set(), {}, set()
    if os.path.exists(FR_CSV):
        for r in csv.DictReader(open(FR_CSV)):
            k = (int(r["seed"]), r["nl"], float(r["lr_fullrank"]))
            done_fr.add(k)
            fr_info[k] = (r["learned"] == "True", float(r["fr_train_acc"]), float(r["fr_val_acc"]))
    if os.path.exists(CSV_PATH):
        for r in csv.DictReader(open(CSV_PATH)):
            done_lr.add((int(r["seed"]), r["nl"], int(r["rank"]),
                         float(r["lr_fullrank"]), float(r["lr_scale"])))
    return done_fr, fr_info, done_lr


def main():
    t0 = time.time(); budget_s = BUDGET_HOURS * 3600
    log(f"grid start | budget={BUDGET_HOURS}h hidden={HIDDEN} | CSV={CSV_PATH}")
    done_fr, fr_info, done_lr = load_progress()
    if done_fr or done_lr:
        log(f"RESUME: {len(done_fr)} full-rank + {len(done_lr)} low-rank configs already recorded")
    seeds_done = 0
    try:
        for seed in range(1, MAX_SEEDS + 1):
            if time.time() - t0 > budget_s:
                raise BudgetExceeded()
            log(f"=== SEED {seed} ===  (elapsed {(time.time()-t0)/3600:.2f}h)")
            for nl in NONLINS:
                for lr_fr in LR_FULLRANK:               # one full-rank pretrain per (nl, lr_fr), reused for low rank networks
                    if time.time() - t0 > budget_s:
                        raise BudgetExceeded()
                    fr_key = (seed, nl, float(lr_fr))
                    # which (rank, lr_scale) runs built on this pretrain are left to do?
                    pending = [(rk, ls) for rk in RANKS for ls in LR_SCALES
                               if (seed, nl, rk, float(lr_fr), float(ls)) not in done_lr]
                    if fr_key in done_fr:               # pretrained on an earlier run: reuse it or skip
                        learned, fr_tr, fr_val = fr_info[fr_key]
                        if not learned or not pending:
                            continue                       # full-rank did not learn, or its low-rank runs are done
                        model_fr = load_fullrank(nl, seed, lr_fr)
                        if model_fr is None:               # checkpoint gone -> retrain (don't re-log FR)
                            model_fr, fr_tr, fr_val, _ = train_fullrank(nl, seed, lr_fr)
                        log(f"  resume: FR {nl} lr_fr={lr_fr:g} s{seed} learned; {len(pending)} low-rank pending")
                    else:                               # fresh: pretrain, then gate on whether it learned
                        model_fr, fr_tr, fr_val, fr_sec = train_fullrank(nl, seed, lr_fr)
                        learned = fr_tr >= FR_MIN_ACC
                        append_fr_row({"timestamp": datetime.now().isoformat(timespec="seconds"),
                                       "seed": seed, "nl": nl, "lr_fullrank": f"{lr_fr:g}",
                                       "fr_train_acc": round(fr_tr, 4), "fr_val_acc": round(fr_val, 4),
                                       "learned": learned, "seconds": fr_sec})
                        done_fr.add(fr_key); fr_info[fr_key] = (learned, fr_tr, fr_val)
                        if not learned:
                            log(f"  full-rank at chance (train={fr_tr:.3f} < {FR_MIN_ACC}) -> SKIP "
                                f"low-rank | nl={nl} lr_fr={lr_fr:g} seed={seed}")
                            continue
                        log(f"  full-rank LEARNED (train={fr_tr:.3f}) -> low-rank sweep "
                            f"| nl={nl} lr_fr={lr_fr:g} seed={seed}")
                    for rank, lr_scale in pending:      # SVD the full-rank net into each remaining low-rank config
                        if time.time() - t0 > budget_s:
                            raise BudgetExceeded()
                        try:
                            run_lowrank(nl, seed, lr_fr, rank, lr_scale, model_fr, fr_tr, fr_val)
                            done_lr.add((seed, nl, rank, float(lr_fr), float(lr_scale)))
                        except Exception as e:
                            log(f"    !! config FAILED nl={nl} r={rank} lr_fr={lr_fr:g} "
                                f"lr_scale={lr_scale} seed={seed}: {e!r}")
            seeds_done += 1
    except BudgetExceeded:
        log(f"budget reached ({BUDGET_HOURS}h) — stopping cleanly")
    except KeyboardInterrupt:
        log("interrupted — partial results already in CSV")

    log(f"grid DONE | seeds fully completed={seeds_done} | elapsed {(time.time()-t0)/3600:.2f}h")
    _summarize()


def _summarize():
    if not os.path.exists(CSV_PATH):
        return
    import collections
    rows = list(csv.DictReader(open(CSV_PATH)))
    if not rows:
        return
    rows.sort(key=lambda r: float(r["interp_acc"]), reverse=True)
    log(f"top configs by interpolation accuracy (of {len(rows)} runs):")
    for r in rows[:8]:
        print(f"    interp={r['interp_acc']}  train={r['train_acc']}  extrap={r['extrap_acc']}  "
              f"| nl={r['nl']} r={r['rank']} lr_fr={r['lr_fullrank']} lr_scale={r['lr_scale']} seed={r['seed']}",
              flush=True)


if __name__ == "__main__":
    main()
