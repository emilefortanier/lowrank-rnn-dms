"""
exp2_random_levels.py — Experiment set 2: positive random-vocab levels for the softplus
low-rank RNN (same/different DMS, D=1).

Two-phase, gated:
  PHASE 1 (A_base search): find a WORKING low-rank solution on the base vocab. Sweep
      lr_fullrank x seed x lr_scale; a config "works" if low-rank train_acc >= WIN_THRESH.
  PHASE 2 (probe): ONLY if phase 1 found a winner, probe the extended vocabs (range-extension
      B1/B2/B3, gap-filling C_noanchor/C_anchor) using the best winning recipe(s).
  If phase 1 finds nothing, STOP (don't waste time on B/C).

Design notes from the failed first attempt: the earlier full-rank solutions on finely-spaced
levels were NOT low-rank (flat singular spectrum), so rank-3 SVD init learned nothing at any
lr_scale. Fixes tried here: COARSER levels (min_dist 0.5 in [0.5,3]) and a LOWER full-rank LR
(1e-4 alongside 1e-3) that may find a more low-rank solution.

Self-contained; reuses ContinuousRNN/LowRankRNN, train_structured/eval_structured,
sample_levels_min_dist. Modifies NO existing project file. Resumable + time-boxed.

Usage:
    python exp2_random_levels.py            # full run
    python exp2_random_levels.py --smoke    # tiny end-to-end check
"""
import os, sys, csv, json, time, hashlib
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import torch

import structured.config as cfg
from shared.models import ContinuousRNN, LowRankRNN
from structured.train_eval import train_structured, eval_structured
from structured.data import sample_levels_min_dist

SMOKE = "--smoke" in sys.argv

# ── knobs ─────────────────────────────────────────────────────────────────────
BUDGET_HOURS = 7.0
HIDDEN       = cfg.hidden_size
D            = 1
NL           = "softplus"
RANK         = 3
LR_FULLRANK  = [1e-3, 1e-4]              # 1e-3 learns fast; 1e-4 may find a more low-rank solution
LR_SCALES    = [1.0, 3.0]               # low-rank curriculum LR multiplier
SEEDS        = [1, 2, 3]
STEPS_FR     = cfg.steps_fullrank
FR_MIN_ACC   = 0.80                      # gate: full-rank must learn before we SVD it
WIN_THRESH   = 0.80                      # A_base low-rank "works" if train_acc >= this
N_PROBE_WINNERS = 2                      # how many best A_base recipes to carry into B/C

# level-vocab construction (COARSER than attempt 1)
VOCAB_SEED   = 2024
BASE_LOW, BASE_HIGH = 0.5, 3.0
MIN_DIST     = 0.5
N_TRAIN      = 5

if SMOKE:
    BUDGET_HOURS = 0.25
    LR_FULLRANK, LR_SCALES, SEEDS, STEPS_FR = [1e-3], [1.0], [1], 120
    FR_MIN_ACC, WIN_THRESH, N_PROBE_WINNERS = 0.55, 0.0, 1

device = cfg.device

# ── build the level vocab ONCE (nested & comparable across conditions) ─────────
def midpoints(levels):
    t = sorted(levels)
    return [round((t[k] + t[k + 1]) / 2, 4) for k in range(len(t) - 1)]

_rng    = np.random.default_rng(VOCAB_SEED)
base    = sample_levels_min_dist(N_TRAIN, BASE_LOW, BASE_HIGH, MIN_DIST, rng=_rng)
interp  = midpoints(base)
ext1    = sample_levels_min_dist(2, 3.0, 4.5, MIN_DIST, existing=base,               rng=_rng)
ext2    = sample_levels_min_dist(2, 4.5, 6.0, MIN_DIST, existing=base + ext1,        rng=_rng)
ext3    = sample_levels_min_dist(2, 6.0, 7.5, MIN_DIST, existing=base + ext1 + ext2, rng=_rng)
anchors = sample_levels_min_dist(5, 10.0, 15.0, MIN_DIST, existing=base,             rng=_rng)

FAR_BANDS = {                          # reach ruler for A/B (fixed, beyond the base range)
    "far_3_5":  [3.5, 4.0, 4.5],
    "far_5_7":  [5.5, 6.0, 6.5],
    "far_7_9":  [7.5, 8.0, 8.5],
    "far_9_13": [9.5, 11.0, 12.5],
}
GAP = [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]   # between base (<3) and anchors (>10)

def _evals_AB(train):
    return {"interp": midpoints(train), **FAR_BANDS}

A_BASE = {"name": "A_base", "train": base, "evals": {"interp": interp, **FAR_BANDS}}
PROBE_CONDITIONS = [
    {"name": "B1_ext45",    "train": base + ext1,                "evals": _evals_AB(base + ext1)},
    {"name": "B2_ext6",    "train": base + ext1 + ext2,         "evals": _evals_AB(base + ext1 + ext2)},
    {"name": "B3_ext75",    "train": base + ext1 + ext2 + ext3,  "evals": _evals_AB(base + ext1 + ext2 + ext3)},
    {"name": "C_noanchor", "train": base,                       "evals": {"interp": interp, "gap": GAP}},
    {"name": "C_anchor",   "train": base + anchors,             "evals": {"interp": interp, "gap": GAP,
                                                                          "beyond_anchor": [15.5, 17.0, 18.5]}},
]
for c in [A_BASE, *PROBE_CONDITIONS]:
    c["train"] = sorted(round(x, 4) for x in c["train"])

# ── output paths ──────────────────────────────────────────────────────────────
_here    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(_here, "..", "trained models", "exp2_random_levels")
FR_DIR   = os.path.join(OUT_DIR, "_fullrank_seeds")
os.makedirs(FR_DIR, exist_ok=True)
_sfx     = "_smoke" if SMOKE else ""
CSV_PATH = os.path.join(OUT_DIR, f"exp2_results{_sfx}.csv")
FR_CSV   = os.path.join(OUT_DIR, f"fullrank_summary{_sfx}.csv")

FIELDS = ["timestamp", "condition", "lr_fullrank", "seed", "lr_scale", "stage1_lr", "train_max",
          "n_train", "fr_train_acc", "fr_val_acc", "train_acc", "interp_acc", "evals_json",
          "early_stopped", "seconds"]
FR_FIELDS = ["timestamp", "train_hash", "lr_fullrank", "seed", "fr_train_acc", "fr_val_acc",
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
        w.writerow(row); f.flush()


def train_hash(levels):
    return hashlib.md5(repr([round(x, 4) for x in sorted(levels)]).encode()).hexdigest()[:8]


def steps_for(stage):
    return 120 if SMOKE else stage["steps"]


def fr_path_for(train_levels, lr_fr, seed):
    return os.path.join(FR_DIR, f"fr_{train_hash(train_levels)}_frlr{lr_fr:g}_s{seed}.pt")


def train_fullrank(train_levels, val_levels, lr_fr, seed):
    """Train a full-rank net; cache by (train hash, lr_fr, seed). Returns (model, tr, val, sec)."""
    t_fr = time.time()
    fr_path = fr_path_for(train_levels, lr_fr, seed)
    model_fr = ContinuousRNN(input_size=D, hidden_size=HIDDEN, output_size=1, alpha=cfg.alpha,
                             train_input_weights=True, noise_std_h=cfg.noise_std_h,
                             nonlinearity=NL).to(device)
    log(f"  full-rank train | hash={train_hash(train_levels)} lr_fr={lr_fr:g} seed={seed} "
        f"n_train={len(train_levels)} steps={STEPS_FR}")
    torch.manual_seed(seed); np.random.seed(seed)
    _, ah, vh = train_structured(
        model=model_fr, train_levels=train_levels, dt=cfg.dT, timings=cfg.timings,
        same_fraction=cfg.same_fraction, device=device, seed=seed, steps=STEPS_FR,
        batch_size=cfg.batch_size, lr=lr_fr, clip_gradient=1.0, noise_std_x=cfg.noise_std_x,
        print_every=(60 if SMOKE else 500), val_levels=val_levels, use_lr_rec_scale=False,
        save_best=True, save_path=fr_path)
    if os.path.exists(fr_path):
        best = torch.load(fr_path, map_location=device, weights_only=False)
        model_fr.load_state_dict(best["state_dict"])
        fr_tr = float(best.get("train_acc", float("nan"))); fr_val = float(best.get("val_acc", float("nan")))
    else:
        fr_tr = float(np.mean(ah[-300:])) if ah else float("nan")
        fr_val = float(vh[-1]) if vh else float("nan")
    log(f"  full-rank done  | train={fr_tr:.3f} val={fr_val:.3f} ({round(time.time()-t_fr)}s)")
    return model_fr, fr_tr, fr_val, round(time.time() - t_fr)


def load_fullrank(train_levels, lr_fr, seed):
    fr_path = fr_path_for(train_levels, lr_fr, seed)
    if not os.path.exists(fr_path):
        return None
    best = torch.load(fr_path, map_location=device, weights_only=False)
    m = ContinuousRNN(input_size=D, hidden_size=HIDDEN, output_size=1, alpha=cfg.alpha,
                      noise_std_h=cfg.noise_std_h, nonlinearity=NL).to(device)
    m.load_state_dict(best["state_dict"]); return m


def svd_init(model_fr, rank):
    U, S, V = np.linalg.svd(model_fr.W_rec.detach().cpu().numpy())
    m_init = (torch.from_numpy(S[:rank] * U[:, :rank]).to(device) * HIDDEN ** 0.5).float()
    n_init = (torch.from_numpy(V[:rank, :].T).to(device) * HIDDEN ** 0.5).float()
    return m_init, n_init, S


def get_fullrank(train_levels, val_levels, lr_fr, seed, done_fr, fr_info):
    """Resolve a full-rank net: reload if recorded+learned, else train+log. Returns (model|None, tr, val)."""
    th = train_hash(train_levels); key = (th, lr_fr, seed)
    if key in done_fr:
        learned, fr_tr, fr_val = fr_info[key]
        if not learned:
            return None, fr_tr, fr_val
        m = load_fullrank(train_levels, lr_fr, seed)
        if m is None:
            m, fr_tr, fr_val, _ = train_fullrank(train_levels, val_levels, lr_fr, seed)
        return m, fr_tr, fr_val
    m, fr_tr, fr_val, sec = train_fullrank(train_levels, val_levels, lr_fr, seed)
    learned = fr_tr >= FR_MIN_ACC
    _append(FR_CSV, FR_FIELDS, {"timestamp": datetime.now().isoformat(timespec="seconds"),
            "train_hash": th, "lr_fullrank": f"{lr_fr:g}", "seed": seed,
            "fr_train_acc": round(fr_tr, 4), "fr_val_acc": round(fr_val, 4),
            "learned": learned, "seconds": sec})
    done_fr.add(key); fr_info[key] = (learned, fr_tr, fr_val)
    return (m if learned else None), fr_tr, fr_val


def run_lowrank(cond, lr_fr, seed, lr_scale, model_fr, fr_tr, fr_val):
    """Train one low-rank config through the curriculum; eval all sets; log a row. Returns (train_acc, interp)."""
    t_cfg = time.time()
    train_levels = cond["train"]
    m_init, n_init, S = svd_init(model_fr, RANK)
    net = LowRankRNN(input_size=D, hidden_size=HIDDEN, output_size=1, rank=RANK, alpha=cfg.alpha,
                     noise_std_h=cfg.noise_std_h, train_input_weights=True,
                     W_in_init=model_fr.W_in.detach(), m_init=m_init, n_init=n_init,
                     W_out_init=model_fr.W_out.detach(), nonlinearity=NL).to(device)
    steps_run = steps_cfg = 0
    for si, stage in enumerate(cfg.curriculum):
        st = {**cfg.timings, "delay_duration_max": stage["delay_duration_max"]}
        n_steps = steps_for(stage); steps_cfg += n_steps
        _, ah, _ = train_structured(
            model=net, train_levels=train_levels, dt=cfg.dT, timings=st,
            same_fraction=cfg.same_fraction, device=device, seed=seed + si, steps=n_steps,
            batch_size=cfg.batch_size, lr=stage["lr"] * lr_scale, use_lr_rec_scale=False,
            noise_std_x=cfg.noise_std_x, clip_gradient=stage["clip_gradient"],
            print_every=(60 if SMOKE else 1000), val_levels=None)
        steps_run += len(ah)

    _, a_tr = eval_structured(net, train_levels, cfg.dT, cfg.timings,
                              same_fraction=cfg.same_fraction, device=device, seed=seed + 100)
    evals = {}
    for k, (name, levels) in enumerate(cond["evals"].items()):
        _, a = eval_structured(net, levels, cfg.dT, cfg.timings, same_fraction=cfg.same_fraction,
                               device=device, seed=seed + 200 + 10 * k)
        evals[name] = round(a, 4)

    cdir = os.path.join(OUT_DIR, cond["name"]); os.makedirs(cdir, exist_ok=True)
    ckpt = os.path.join(cdir, f"{cond['name']}_frlr{lr_fr:g}_s{seed}_lr{lr_scale:g}.pt")
    torch.save({"state_dict": net.state_dict(), "nonlinearity": NL, "rank": RANK, "seed": seed,
                "condition": cond["name"], "lr_fullrank": lr_fr, "lr_scale": lr_scale,
                "hidden_size": HIDDEN, "train_levels": train_levels,
                "val_levels": cond["evals"].get("interp"), "eval_sets": cond["evals"],
                "singular_values": [float(x) for x in S[:12]],
                "train_acc": a_tr, "evals": evals}, ckpt)

    _append(CSV_PATH, FIELDS, {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "condition": cond["name"],
        "lr_fullrank": f"{lr_fr:g}", "seed": seed, "lr_scale": lr_scale,
        "stage1_lr": f"{cfg.curriculum[0]['lr'] * lr_scale:g}",
        "train_max": max(train_levels), "n_train": len(train_levels),
        "fr_train_acc": round(fr_tr, 4), "fr_val_acc": round(fr_val, 4), "train_acc": round(a_tr, 4),
        "interp_acc": evals.get("interp", ""), "evals_json": json.dumps(evals),
        "early_stopped": steps_run < steps_cfg, "seconds": round(time.time() - t_cfg)})
    log(f"    -> {cond['name']} frlr={lr_fr:g} s{seed} lr_scale={lr_scale} | train={a_tr:.3f} "
        f"{ {k: evals[k] for k in list(evals)[:3]} } (svals top3={[round(float(x),2) for x in S[:3]]}, "
        f"{round(time.time()-t_cfg)}s)")
    return a_tr, evals.get("interp", float("nan"))


def load_progress():
    """Read CSVs -> (done_fr, fr_info, done_lr, abase). abase maps A_base config -> (train_acc, interp)."""
    done_fr, fr_info, done_lr, abase = set(), {}, set(), {}
    if os.path.exists(FR_CSV):
        for r in csv.DictReader(open(FR_CSV)):
            k = (r["train_hash"], float(r["lr_fullrank"]), int(r["seed"]))
            done_fr.add(k)
            fr_info[k] = (r["learned"] == "True", float(r["fr_train_acc"]), float(r["fr_val_acc"]))
    if os.path.exists(CSV_PATH):
        for r in csv.DictReader(open(CSV_PATH)):
            key = (r["condition"], float(r["lr_fullrank"]), int(r["seed"]), float(r["lr_scale"]))
            done_lr.add(key)
            if r["condition"] == "A_base":
                interp = float(r["interp_acc"]) if r["interp_acc"] not in ("", None) else float("nan")
                abase[(float(r["lr_fullrank"]), int(r["seed"]), float(r["lr_scale"]))] = \
                    (float(r["train_acc"]), interp)
    return done_fr, fr_info, done_lr, abase


def main():
    t0 = time.time(); budget_s = BUDGET_HOURS * 3600
    def over_budget(): return time.time() - t0 > budget_s
    log(f"exp2 start | budget={BUDGET_HOURS}h nl={NL} rank={RANK} | base(min_dist={MIN_DIST})={base}")
    log(f"  interp={interp} | ext1={ext1} ext2={ext2} ext3={ext3} anchors={anchors}")
    done_fr, fr_info, done_lr, abase = load_progress()
    if done_fr or done_lr:
        log(f"RESUME: {len(done_fr)} full-rank + {len(done_lr)} low-rank runs recorded")

    # ── PHASE 1: find a working low-rank solution on A_base ──────────────────
    log("=== PHASE 1: A_base search ===")
    try:
        for lr_fr in LR_FULLRANK:
            for seed in SEEDS:
                if over_budget():
                    raise BudgetExceeded()
                pend = [ls for ls in LR_SCALES if ("A_base", lr_fr, seed, float(ls)) not in done_lr]
                if not pend:
                    continue
                model_fr, fr_tr, fr_val = get_fullrank(base, interp, lr_fr, seed, done_fr, fr_info)
                if model_fr is None:
                    log(f"  FR chance (train={fr_tr:.3f}) lr_fr={lr_fr:g} s{seed} -> skip"); continue
                for lr_scale in pend:
                    if over_budget():
                        raise BudgetExceeded()
                    try:
                        a_tr, a_in = run_lowrank(A_BASE, lr_fr, seed, lr_scale, model_fr, fr_tr, fr_val)
                        done_lr.add(("A_base", lr_fr, seed, float(lr_scale)))
                        abase[(lr_fr, seed, float(lr_scale))] = (a_tr, a_in)
                    except Exception as e:
                        log(f"    !! A_base FAILED lr_fr={lr_fr:g} s{seed} lr_scale={lr_scale}: {e!r}")
    except BudgetExceeded:
        log("budget reached during PHASE 1 — stopping"); _summarize(); return

    winners = {k: v for k, v in abase.items() if v[0] >= WIN_THRESH}   # k=(lr_fr,seed,lr_scale) v=(tr,interp)
    log(f"PHASE 1 done | {len(winners)}/{len(abase)} A_base configs reached train>={WIN_THRESH}")
    if not winners:
        log("NO working low-rank solution on A_base — NOT probing extended vocabs. "
            "Try: higher rank, coarser/fewer levels, or a different full-rank LR.")
        _summarize(); return

    picked = sorted(winners, key=lambda k: (winners[k][1], winners[k][0]), reverse=True)[:N_PROBE_WINNERS]
    for k in picked:
        log(f"  winner: lr_fr={k[0]:g} seed={k[1]} lr_scale={k[2]} "
            f"(A_base train={winners[k][0]:.3f} interp={winners[k][1]:.3f})")

    # ── PHASE 2: probe extended vocabs with the winning recipe(s) ────────────
    log("=== PHASE 2: probe extended vocabs ===")
    try:
        for (lr_fr, seed, lr_scale) in picked:
            for cond in PROBE_CONDITIONS:
                if over_budget():
                    raise BudgetExceeded()
                if (cond["name"], lr_fr, seed, float(lr_scale)) in done_lr:
                    continue
                model_fr, fr_tr, fr_val = get_fullrank(cond["train"], cond["evals"].get("interp") or interp,
                                                       lr_fr, seed, done_fr, fr_info)
                if model_fr is None:
                    log(f"  FR chance for {cond['name']} lr_fr={lr_fr:g} s{seed} -> skip"); continue
                try:
                    run_lowrank(cond, lr_fr, seed, lr_scale, model_fr, fr_tr, fr_val)
                    done_lr.add((cond["name"], lr_fr, seed, float(lr_scale)))
                except Exception as e:
                    log(f"    !! {cond['name']} FAILED lr_fr={lr_fr:g} s{seed} lr_scale={lr_scale}: {e!r}")
    except BudgetExceeded:
        log("budget reached during PHASE 2 — stopping")
    log(f"exp2 DONE | elapsed {(time.time()-t0)/3600:.2f}h")
    _summarize()


def _summarize():
    if not os.path.exists(CSV_PATH):
        return
    rows = list(csv.DictReader(open(CSV_PATH)))
    if not rows:
        return
    log(f"results ({len(rows)} runs):")
    rows.sort(key=lambda r: (r["condition"], float(r["lr_fullrank"]), int(r["seed"]), float(r["lr_scale"])))
    for r in rows:
        log(f"  {r['condition']:11} frlr{r['lr_fullrank']:>5} s{r['seed']} lr{r['lr_scale']:>3} | "
            f"train={r['train_acc']} interp={r['interp_acc']} | {r['evals_json']}")


if __name__ == "__main__":
    main()
