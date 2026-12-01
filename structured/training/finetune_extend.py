"""
finetune_extend.py — progressive fine-tuning of a trained softplus low-rank RNN on an EXTENDED
vocab, to test whether exposure to larger stimuli (in the net's best abstraction direction)
extends/sharpens its memory manifold so it generalizes further.

Pipeline:
  1. load a trained net (softplus r2 or r3)
  2. determine the abstraction DIRECTION (+ or -) from a confusion table over ~[-10,10]
  3. base vocab = chosen-direction original train levels (drop the opposite side by default)
  4. 3 editable phases add ever-larger stimuli; fine-tune (progressive) and evaluate after each
Outputs (isolated dir): per-phase checkpoints, finetune_results.csv, confusion pngs.

Reuses LowRankRNN, train_structured/eval_structured, plot_pairwise_accuracy. Modifies nothing else.

Usage:
    python finetune_extend.py            # full run
    python finetune_extend.py --smoke    # quick end-to-end check (isolated dir)
"""
import os, sys, csv, json, importlib, importlib.util
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import structured.config as cfg
from shared.models import LowRankRNN
from structured.train_eval import train_structured, eval_structured

from structured.analysis import shape_extrapolation as sa

SMOKE = "--smoke" in sys.argv
device = cfg.device
_here = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.abspath(os.path.join(_here, "..", "trained models"))

# ── knobs ─────────────────────────────────────────────────────────────────────
CKPT        = os.path.join(MODELS, "grid_runs", "softplus_r3_frlr0.001_lr3_s1.pt")
DIRECTION   = "auto"          # "auto" | "pos" | "neg"
DROP_OPPOSITE = True          # base vocab keeps only the chosen-direction original levels
CUMULATIVE  = True            # phase-k vocab = base + phases 1..k, continue from previous weights
TRAIN_MODE  = "all"           # "all" = fine-tune everything | "readout" = freeze m,n,W_in,h0; train only W_out
PHASE_ADD   = [               # magnitudes to ADD per phase (sign set by DIRECTION); edit freely
    [2.5, 3.0],
    [4.0, 4.5, 5.0, 5.5],
    [14.0, 14.5, 15.0],
]
FT_LR           = 5e-4
STEPS_PER_PHASE = 3000
SEED            = 0
EXTRAP_EVAL = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]   # fixed far-probe MAGNITUDES (signed by dir)
CONF_RANGE, CONF_STEP = 10.0, 1.0                     # direction confusion grid ~[-10,10]

if "--readout" in sys.argv: TRAIN_MODE = "readout"    # CLI overrides for convenience
if "--all" in sys.argv: TRAIN_MODE = "all"
OUT_DIR = os.path.join(MODELS, f"finetune_extend_{TRAIN_MODE}" + ("_smoke" if SMOKE else ""))
if SMOKE:
    PHASE_ADD = [[2.5, 3.0]]
    STEPS_PER_PHASE = 150
    CONF_STEP = 2.0
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(OUT_DIR, "finetune_results.csv")
FIELDS = ["timestamp", "phase", "direction", "vocab_min", "vocab_max", "n_vocab",
          "interp_acc", "extrap_acc", "evals_json", "seconds"]


def log(m): print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


def load_net(path):
    ck = torch.load(path, map_location="cpu", weights_only=False); sd = ck["state_dict"]
    nl = ck.get("nonlinearity", "tanh")
    net = LowRankRNN(input_size=sd["W_in"].shape[0], hidden_size=sd["W_in"].shape[1], output_size=1,
                     rank=sd["m"].shape[1], alpha=cfg.alpha, noise_std_h=cfg.noise_std_h,
                     nonlinearity=nl).to(device)
    net.load_state_dict(sd); net.eval()
    return net, ck, nl


def set_trainable(net, mode):
    """mode='readout' -> train only W_out (freeze m, n, W_in, h0); mode='all' -> train everything."""
    if mode == "readout":
        for name, prm in net.named_parameters():
            prm.requires_grad = (name == "W_out")
    else:
        for prm in net.parameters():
            prm.requires_grad = True
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def acc(net, levels, seed=123):
    if len(levels) < 2:
        return float("nan")
    return float(eval_structured(net, levels, cfg.dT, cfg.timings, same_fraction=0.5,
                                 device=device, seed=seed, batch_size=(200 if SMOKE else 2000))[1])


def midpoints(levels):
    t = sorted(levels)
    return [round((t[k] + t[k + 1]) / 2, 4) for k in range(len(t) - 1)]


def signed(mags, sign):
    return [round(sign * m, 4) for m in mags]


def pick_direction(net):
    """Return +1 or -1 = the side that extrapolates better (unless DIRECTION forces it)."""
    if DIRECTION == "pos": return +1
    if DIRECTION == "neg": return -1
    pos = signed([2.5, 3.0, 3.5, 4.0], +1); neg = signed([2.5, 3.0, 3.5, 4.0], -1)
    ap, an = acc(net, pos, seed=11), acc(net, neg, seed=22)
    log(f"  direction probe: positive-extrap acc={ap:.3f}  negative-extrap acc={an:.3f}")
    return +1 if ap >= an else -1


def save_confusion(net, tag):
    levels = [round(x, 3) for x in np.arange(-CONF_RANGE, CONF_RANGE + 1e-9, CONF_STEP) if abs(x) > 1e-9]
    ax, *_ = sa.plot_pairwise_accuracy(net, levels, cfg.dT, cfg.timings,
                                       n_trials_per_pair=(10 if SMOKE else 40), noise_std_h=cfg.noise_std_h)
    ax.set_title(f"pairwise accuracy [{-CONF_RANGE:g},{CONF_RANGE:g}]  ({tag})", fontsize=9)
    p = os.path.join(OUT_DIR, f"confusion_{tag}.png"); ax.figure.savefig(p, dpi=110, bbox_inches="tight")
    plt.close(ax.figure); log(f"  saved {os.path.basename(p)}")


def main():
    import time
    log(f"finetune_extend | CKPT={os.path.basename(CKPT)} | out={OUT_DIR}")
    net, ck, nl = load_net(CKPT)
    log(f"  loaded rank={net.rank} nl={nl} | TRAIN_MODE={TRAIN_MODE}")

    save_confusion(net, "before")
    sign = pick_direction(net); dname = "pos" if sign > 0 else "neg"
    log(f"  ABSTRACTION DIRECTION = {dname} (sign {sign:+d})")

    orig = cfg.structured_train_levels()
    base = sorted(s for s in orig if (s * sign > 0)) if DROP_OPPOSITE else sorted(orig)
    log(f"  base vocab ({dname}{' only' if DROP_OPPOSITE else ', full'}): {base}")
    extrap_eval = signed(EXTRAP_EVAL, sign)   # fixed far probe (same across phases -> frontier moves)

    base_state = {k: v.clone() for k, v in net.state_dict().items()}   # for non-cumulative reload

    for k, add_mags in enumerate(PHASE_ADD, start=1):
        t0 = time.time()
        adds = signed(add_mags, sign)
        if CUMULATIVE:
            cum = [m for ph in PHASE_ADD[:k] for m in ph]
            vocab = sorted(set(base) | set(signed(cum, sign)))
            # `net` carries over from the previous phase (progressive)
        else:
            net.load_state_dict(base_state)                 # independent: restart from the loaded net
            vocab = sorted(set(base) | set(adds))
        log(f"=== PHASE {k} | add {adds} | vocab n={len(vocab)} [{min(vocab):g},{max(vocab):g}] "
            f"| TRAIN_MODE={TRAIN_MODE} ===")

        interp = midpoints(vocab)
        n_tr = set_trainable(net, TRAIN_MODE)              # (re)apply freeze per phase
        train_structured(model=net, train_levels=vocab, dt=cfg.dT, timings=cfg.timings,
                         same_fraction=cfg.same_fraction, device=device, seed=SEED + k,
                         steps=STEPS_PER_PHASE, batch_size=cfg.batch_size, lr=FT_LR,
                         use_lr_rec_scale=False, clip_gradient=None, noise_std_x=cfg.noise_std_x,
                         print_every=(50 if SMOKE else 500), val_levels=interp)

        a_tr = acc(net, vocab, seed=100 + k)
        a_in = acc(net, interp, seed=200 + k)
        a_ex = acc(net, extrap_eval, seed=300 + k)
        evals = {"train": round(a_tr, 4), "interp": round(a_in, 4),
                 "extrap_fixed": round(a_ex, 4),
                 "per_extrap": {f"{m:g}": round(acc(net, [0.5 * sign, m], seed=400), 4) for m in extrap_eval}}
        ckpt = os.path.join(OUT_DIR, f"phase{k}_{dname}.pt")
        torch.save({"state_dict": net.state_dict(), "nonlinearity": nl, "rank": net.rank,
                    "direction": dname, "phase": k, "vocab": vocab, "base_ckpt": CKPT,
                    "train_acc": a_tr, "interp_acc": a_in, "extrap_acc": a_ex, "evals": evals}, ckpt)
        new = not os.path.exists(CSV_PATH)
        with open(CSV_PATH, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new: w.writeheader()
            w.writerow({"timestamp": datetime.now().isoformat(timespec="seconds"), "phase": k,
                        "direction": dname, "vocab_min": min(vocab), "vocab_max": max(vocab),
                        "n_vocab": len(vocab), "interp_acc": round(a_in, 4), "extrap_acc": round(a_ex, 4),
                        "evals_json": json.dumps(evals), "seconds": round(time.time() - t0)})
        log(f"  -> phase {k}: train={a_tr:.3f} interp={a_in:.3f} extrap(fixed far)={a_ex:.3f} "
            f"({round(time.time()-t0)}s)")

    save_confusion(net, "after")
    log(f"DONE | results -> {CSV_PATH}")


if __name__ == "__main__":
    main()
