import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_learning_curves(loss_hist, acc_hist):
    """Plot the training loss and accuracy histories side by side, saved to learning_curves.png."""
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