# Low-rank RNNs and abstract rule learning in delay-match-to-sample

Code for the thesis investigating whether recurrent neural networks trained on a
delay-match-to-sample (DMS) task learn an **abstract**, value-invariant same/different rule
or an input-specific lookup table.

## Summary

A network sees two stimuli separated by a delay and must report whether they match. We ask
whether it solves this by comparing the stimuli abstractly (a rule that should keep working on
stimulus values never seen in training) or by memorising the trained values. Networks are
analysed with the low-rank RNN framework (Dubreuil, Valente et al., 2022), which projects the
high-dimensional state onto a few recurrent modes (the latent *kappa* coordinates) so the
dynamics behind each decision can be read out and visualised. The analysis measures how far the
memory of a stimulus moves beyond the trained range, whether the latent state encodes the
*signed* difference between the two stimuli (an abstract subtraction), and how sameness and
difference-resolution hold up far outside the training range.

## Setup

See `requirements.txt` (PyTorch is installed separately, per the note there). The code is
configuration-driven: edit `structured/config.py`, then run. All settings — architecture,
nonlinearity, stimulus levels, timings, the training curriculum — live in that one file.

Trained checkpoints and generated figures/tables are **not** tracked in this repository (they
are large); they are reproduced by the training scripts and notebooks below.

## Usage

**Training.** The networks reported in the thesis come from the seed sweeps:

```bash
python structured/training/grid_overnight.py   # search learning rates that train each network
python structured/training/grid_closing.py     # collect many seeds at the chosen recipe
python structured/training/baseline_main_structured.py   # train a single network
```

**Figures and tables.** One notebook per thesis figure set, under `structured/notebooks/`:

| Notebook | Produces |
|---|---|
| `thesis_fig1_performance.ipynb` | accuracy on train / interpolation / extrapolation (Tables 2.1–2.3, Figs 2.1, 2.5) |
| `thesis_fig2_dynamics.ipynb` | example rank-2 solutions in the latent plane (Figs 2.2, 2.6, 2.7) |
| `thesis_fig3_saturation.ipynb` | end-of-delay state vs stimulus, and saturation (Figs 2.3, 2.4) |
| `thesis_fig4_subtraction.ipynb` | η² of the latent state: signed vs absolute difference (Tables 2.4, 2.5) |
| `thesis_fig5_shape_extrapolation.ipynb` | sameness and difference-resolution far out (Figs 2.8, 2.9) |

## Repository layout

```
shared/        models (ContinuousRNN, LowRankRNN) and loss/accuracy functions
structured/    the task, training and analysis
  config.py      all run settings (standalone)
  data.py        trial generation
  train_eval.py  training and evaluation loops
  training/      training scripts (full-rank pretrain -> SVD -> low-rank)
  analysis/      numerical core + per-figure modules (below)
  notebooks/     the five thesis-figure notebooks
```

### Analysis modules (`structured/analysis/`)

Shared foundation:

- **`dynamics.py`** — numpy/scipy numerical core, rank-agnostic: projection of states onto the
  recurrent modes, velocity and Jacobians, and fixed-point finding and classification.
- **`dynamics_plots.py`** — flow fields, fixed points and the readout decision boundary.
- **`thesis_common.py`** — shared helpers for the figures: checkpoint loaders, task accuracy,
  and the single-trial input builders.

One module per thesis figure set (each paired with its notebook):

- **`performance.py`** — accuracy across the stimulus sets (Tables 2.1–2.3, Figs 2.1, 2.5).
- **`fig_dynamics.py`** — example rank-2 solutions in the latent plane (Figs 2.2, 2.6, 2.7).
- **`saturation.py`** — end-of-delay state vs stimulus, and the saturation index (Figs 2.3, 2.4).
- **`subtraction.py`** — η² of the latent state, signed vs absolute difference (Tables 2.4, 2.5).
- **`shape_extrapolation.py`** — sameness and difference-resolution far out (Figs 2.8, 2.9).

## The model

`LowRankRNN` stores the connectivity modes `m, n` (each N × R) with `W_rec = m nᵀ / N`, and is
integrated as a continuous-time rate network:

```
h <- h + noise + alpha * (-h + phi(h) @ n @ mᵀ / N + x @ W_in)
```

The recurrent weight is constrained to rank R; the low-rank network is initialised from a
trained full-rank network via the SVD of its recurrent weight. `phi` is the neuron
nonlinearity (`tanh` or `softplus`).
