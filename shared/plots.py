import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# Note we didnt end up using gmm plots for the final product, number of neurons too small to fit gaussians. Larger networks too unstable

def gmm_palette(n_populations):
    """fixed {str(i): color} map so population colors stay the same across plots."""
    import seaborn as sns
    colors = sns.color_palette("tab10", n_populations)
    return {str(i): colors[i] for i in range(n_populations)}


def plot_gmm_pairplot(model, pop_labels, stack_vecs_fn, save_dir=None,
                      filename="gmm_pairplot.png",
                      title="GMM populations — pairwise connectivity",
                      palette=None):
    """
    pairplot of every pair of connectivity dimensions (m, n, W_in, W_out), colored by
    GMM population. pop_labels are the per-neuron cluster assignments, stack_vecs_fn is
    stack_vecs from clustering.py, and palette defaults to gmm_palette() if left None.
    """
    import pandas as pd
    import seaborn as sns

    rank        = model.rank
    input_size  = model.input_size
    output_size = model.output_size

    m_names    = [f"m{k+1}"    for k in range(rank)]
    n_names    = [f"n{k+1}"    for k in range(rank)]
    win_names  = [f"W_in{k+1}" for k in range(input_size)]
    wout_names = [f"W_out{k+1}" for k in range(output_size)]
    feature_names = m_names + n_names + win_names + wout_names

    X = np.vstack(stack_vecs_fn(model)).T          # (hidden_size, n_features)
    df = pd.DataFrame(X, columns=feature_names)
    df["population"] = pop_labels.astype(str)

    if palette is None:
        n_pops = int(pop_labels.max()) + 1
        palette = gmm_palette(n_pops)

    g = sns.pairplot(
        df, hue="population",
        hue_order=sorted(palette.keys(), key=int),
        palette=palette,
        diag_kind="kde",
        plot_kws={"alpha": 0.3, "s": 5},
        diag_kws={"fill": True},
    )
    g.fig.suptitle(title, y=1.02)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, filename)
        g.fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved pairplot to {save_path}")

    plt.close()


def plot_vocab(vocab_train, vocab_val, vocab_test, embed_dim, save_path=None):
    """
    stimulus embeddings in 2d/3d to eyeball train/val/test separation before training.
    each dot is one symbol vector; for higher dims it just scatters the first three.
    """
    def to_array(vocab):
        return np.stack([v.cpu().numpy() for v in vocab.values()])

    X_tr = to_array(vocab_train)
    X_va = to_array(vocab_val)
    X_te = to_array(vocab_test)

    if embed_dim == 2:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(X_tr[:, 0], X_tr[:, 1], c="steelblue",  label=f"train ({len(X_tr)})", s=80, zorder=3)
        ax.scatter(X_va[:, 0], X_va[:, 1], c="orange",     label=f"val   ({len(X_va)})", s=80, zorder=3)
        ax.scatter(X_te[:, 0], X_te[:, 1], c="tomato",     label=f"test  ({len(X_te)})", s=80, zorder=3)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set_xlabel("dim 0")
        ax.set_ylabel("dim 1")
        ax.set_title("Stimulus embeddings (2D)")
        ax.legend()

    elif embed_dim == 3:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(X_tr[:, 0], X_tr[:, 1], X_tr[:, 2], c="steelblue", label=f"train ({len(X_tr)})", s=60)
        ax.scatter(X_va[:, 0], X_va[:, 1], X_va[:, 2], c="orange",    label=f"val   ({len(X_va)})", s=60)
        ax.scatter(X_te[:, 0], X_te[:, 1], X_te[:, 2], c="tomato",    label=f"test  ({len(X_te)})", s=60)
        ax.set_xlabel("dim 0")
        ax.set_ylabel("dim 1")
        ax.set_zlabel("dim 2")
        ax.set_title("Stimulus embeddings (3D)")
        ax.legend()

    else:
        # higher dims: just scatter the first 3
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        pairs = [(0, 1), (0, 2), (1, 2)]
        for ax, (i, j) in zip(axes, pairs):
            ax.scatter(X_tr[:, i], X_tr[:, j], c="steelblue", label="train", s=60)
            ax.scatter(X_va[:, i], X_va[:, j], c="orange",    label="val",   s=60)
            ax.scatter(X_te[:, i], X_te[:, j], c="tomato",    label="test",  s=60)
            ax.set_xlabel(f"dim {i}")
            ax.set_ylabel(f"dim {j}")
            ax.legend(fontsize=7)
        fig.suptitle(f"Stimulus embeddings (embed_dim={embed_dim}, first 3 dims shown)")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved vocab plot to {save_path}")
    else:
        plt.savefig("vocab_embeddings.png", dpi=150)
        print("Saved vocab plot to vocab_embeddings.png")
    plt.close()


def plot_learning_curves(loss_hist, acc_hist):
    plt.figure(figsize=(10, 3))
    plt.subplot(1, 2, 1)
    plt.plot(loss_hist)
    plt.title("Training loss")
    plt.xlabel("step")
    plt.ylabel("loss")

    plt.subplot(1, 2, 2)
    plt.plot(acc_hist)
    plt.title("Training accuracy")
    plt.xlabel("step")
    plt.ylabel("accuracy")

    plt.tight_layout()
    plt.savefig("learning_curves.png", dpi=150)
    plt.close()
    print("Saved learning curves to learning_curves.png")


def plot_accuracy_by_start(
    starts_tr_train, accs_tr_train,
    starts_te_train, accs_te_train,
    starts_tr_test, accs_tr_test,
    starts_te_test, accs_te_test,
    train_starts=None,
    test_starts=None,
    total_dim=None,
    embed_dim=None,
    title_suffix="",
):
    plt.figure(figsize=(9, 3))
    plt.plot(starts_tr_train, accs_tr_train, label="train positions / train vocab")
    plt.plot(starts_tr_test,  accs_tr_test,  label="train positions / test vocab")
    plt.ylim(0.0, 1.0)
    plt.xlabel("start_idx")
    plt.ylabel("accuracy")
    plt.title(f"Accuracy on TRAINED start positions {title_suffix}".strip())
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"accuracy_trained_positions{title_suffix}.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 3))
    plt.plot(starts_te_train, accs_te_train, label="test positions / train vocab")
    plt.plot(starts_te_test,  accs_te_test,  label="test positions / test vocab")
    plt.ylim(0.0, 1.0)
    plt.xlabel("start_idx")
    plt.ylabel("accuracy")
    plt.title(f"Accuracy on UNSEEN start positions {title_suffix}".strip())
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"accuracy_unseen_positions{title_suffix}.png", dpi=150)
    plt.close()