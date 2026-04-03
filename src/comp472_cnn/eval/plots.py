"""Plot confusion matrix and training curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(cm, class_names, save_path: str) -> None:
    """Save confusion matrix as seaborn heatmap PNG."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_curves(training_log: list, save_path: str) -> None:
    """Plot train/val loss and train/val accuracy vs epoch (2 panels)."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    epochs = [e["epoch"] for e in training_log]
    train_loss = [e["train_loss"] for e in training_log]
    val_loss = [e["val_loss"] for e in training_log]
    train_acc = [e["train_acc"] for e in training_log]
    val_acc = [e["val_acc"] for e in training_log]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, train_loss, label="Train")
    ax1.plot(epochs, val_loss, label="Val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax2.plot(epochs, train_acc, label="Train")
    ax2.plot(epochs, val_acc, label="Val")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
