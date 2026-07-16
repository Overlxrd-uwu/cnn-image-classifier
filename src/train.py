"""Train and evaluate the Fashion-MNIST CNN with a keras-tuner search.

Usage:
    python -m src.train             # full run: tuner search + final training
    python -m src.train --smoke     # tiny end-to-end run (seconds, for sanity checks)

The script runs a small RandomSearch over the hyperparameters exposed by
``src.model.build_model``, retrains the best configuration with early
stopping, evaluates on the held-out test set, and writes a confusion-matrix
figure and training curves to the figures directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe backend; must be set before pyplot import

import keras_tuner as kt
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from .data import CLASS_NAMES, load_data
from .model import build_model

# Figure style tokens (colour-blind-safe palette).
SERIES_TRAIN = "#2a78d6"
SERIES_VAL = "#008300"
INK_PRIMARY = "#0b0b0b"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CNN on Fashion-MNIST with keras-tuner hyperparameter search."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run on a tiny class-balanced subset with 1 epoch and 2 tuner trials "
        "to verify the pipeline end to end",
    )
    parser.add_argument("--trials", type=int, default=6, help="tuner trials (default: 6)")
    parser.add_argument(
        "--search-epochs", type=int, default=6, help="epochs per tuner trial (default: 6)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="max epochs for final training; early stopping may end sooner (default: 15)",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="batch size (default: 64)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument(
        "--figures-dir", type=Path, default=Path("figures"), help="output directory for figures"
    )
    parser.add_argument(
        "--tuner-dir",
        type=Path,
        default=Path("tuner_results"),
        help="working directory for keras-tuner trial logs",
    )
    args = parser.parse_args()
    if args.smoke:
        args.trials = min(args.trials, 2)
        args.search_epochs = 1
        args.epochs = 1
    return args


def _style_axes(ax) -> None:
    """Keep axes recessive so the data carries the figure."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRIDLINE)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK_PRIMARY)


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], path: Path) -> None:
    """Save a single-hue heatmap of the confusion matrix with per-cell counts."""
    fig, ax = plt.subplots(figsize=(8.0, 6.8))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    threshold = cm.max() / 2.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col,
                row,
                f"{cm[row, col]:d}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[row, col] > threshold else INK_PRIMARY,
            )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Fashion-MNIST test-set confusion matrix")
    for spine in ax.spines.values():
        spine.set_color(GRIDLINE)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK_PRIMARY)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Count")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_training_curves(history: keras.callbacks.History, path: Path) -> None:
    """Save accuracy and loss curves for the final training run."""
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, label in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        ax.plot(
            epochs,
            hist[metric],
            color=SERIES_TRAIN,
            linewidth=2,
            marker="o",
            markersize=4,
            label="Training",
        )
        ax.plot(
            epochs,
            hist[f"val_{metric}"],
            color=SERIES_VAL,
            linewidth=2,
            marker="o",
            markersize=4,
            label="Validation",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{label} per epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(color=GRIDLINE, linewidth=0.8)
        ax.set_axisbelow(True)
        _style_axes(ax)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    print("Loading Fashion-MNIST" + (" (smoke subset)" if args.smoke else "") + "...")
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data(
        seed=args.seed, smoke=args.smoke
    )
    print(
        f"Train: {x_train.shape[0]}  Val: {x_val.shape[0]}  Test: {x_test.shape[0]}"
    )

    # --- Hyperparameter search -------------------------------------------
    tuner = kt.RandomSearch(
        hypermodel=build_model,
        objective="val_accuracy",
        max_trials=args.trials,
        seed=args.seed,
        directory=str(args.tuner_dir),
        project_name="fashion_mnist_cnn",
        overwrite=True,
    )
    tuner.search_space_summary()
    search_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    )
    tuner.search(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.search_epochs,
        batch_size=args.batch_size,
        callbacks=[search_stop],
        verbose=2,
    )

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    print("\nBest hyperparameters found:")
    for name, value in best_hp.values.items():
        print(f"  {name}: {value}")

    # --- Final training with the best configuration ----------------------
    model = build_model(best_hp)
    final_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[final_stop],
        verbose=2,
    )

    # --- Evaluation -------------------------------------------------------
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)

    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}\n")
    print(
        classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
        )
    )

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    cm_path = args.figures_dir / "confusion_matrix.png"
    curves_path = args.figures_dir / "training_curves.png"
    save_confusion_matrix(cm, CLASS_NAMES, cm_path)
    save_training_curves(history, curves_path)
    print(f"Saved figures: {cm_path} and {curves_path}")


if __name__ == "__main__":
    main()
