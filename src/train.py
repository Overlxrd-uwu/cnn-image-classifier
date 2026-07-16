"""Benchmark Random Forest, MLP, and CNN classifiers on CIFAR-10.

Usage:
    python -m src.train                  # full benchmark: RF + MLP + CNN
    python -m src.train --model cnn      # train a single model
    python -m src.train --smoke          # tiny end-to-end run (sanity check)
    python -m src.train --tune           # optional keras-tuner search for the CNN

All models share the same stratified train/validation split and are evaluated
once on the untouched test set. The script prints a comparison table, writes
it to ``results/summary.json``, and saves up to three figures: a val/test
accuracy comparison chart, the CNN confusion matrix, and the CNN training
curves.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe backend; must be set before pyplot import

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras

from .data import CLASS_NAMES, flatten, load_data
from .models import build_cnn, build_mlp, build_rf

MODEL_ORDER = ["Random Forest", "MLP", "CNN"]

# Figure style tokens (validated colour-blind-safe palette, light surface).
SERIES_1 = "#2a78d6"  # validation / training series
SERIES_2 = "#008300"  # test / validation series
INK_PRIMARY = "#0b0b0b"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Random Forest, MLP, and CNN classifiers on CIFAR-10."
    )
    parser.add_argument(
        "--model",
        choices=["all", "rf", "mlp", "cnn"],
        default="all",
        help="which model(s) to train (default: all)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run on a tiny class-balanced subset with 1 epoch and 10 trees "
        "to verify the pipeline end to end",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="run a small keras-tuner RandomSearch for the CNN before the "
        "final training (default: fixed hyperparameters)",
    )
    parser.add_argument(
        "--trials", type=int, default=4, help="tuner trials when --tune is set (default: 4)"
    )
    parser.add_argument(
        "--search-epochs", type=int, default=6, help="epochs per tuner trial (default: 6)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=35,
        help="max epochs for the CNN; early stopping may end sooner (default: 35)",
    )
    parser.add_argument(
        "--mlp-epochs",
        type=int,
        default=25,
        help="max epochs for the MLP; early stopping may end sooner (default: 25)",
    )
    parser.add_argument(
        "--rf-trees", type=int, default=100, help="Random Forest tree count (default: 100)"
    )
    parser.add_argument("--batch-size", type=int, default=128, help="batch size (default: 128)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument(
        "--figures-dir", type=Path, default=Path("figures"), help="output directory for figures"
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="output directory for the summary JSON and classification report",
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
        args.mlp_epochs = 1
        args.rf_trees = 10
    return args


def _style_axes(ax) -> None:
    """Keep axes recessive so the data carries the figure."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRIDLINE)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK_PRIMARY)


def save_model_comparison(results: dict, path: Path) -> None:
    """Grouped bar chart of validation/test accuracy per model."""
    names = [name for name in MODEL_ORDER if name in results]
    val = [results[name]["val_accuracy"] for name in names]
    test = [results[name]["test_accuracy"] for name in names]

    x = np.arange(len(names))
    width = 0.33
    offset = width / 2 + 0.012  # small gap between adjacent fills
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars_val = ax.bar(x - offset, val, width, label="Validation", color=SERIES_1)
    bars_test = ax.bar(x + offset, test, width, label="Test", color=SERIES_2)
    ax.bar_label(bars_val, fmt="%.3f", padding=3, fontsize=9, color=INK_PRIMARY)
    ax.bar_label(bars_test, fmt="%.3f", padding=3, fontsize=9, color=INK_PRIMARY)

    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("CIFAR-10 accuracy by model")
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    _style_axes(ax)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    ax.set_title("CIFAR-10 test-set confusion matrix (CNN)")
    for spine in ax.spines.values():
        spine.set_color(GRIDLINE)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK_PRIMARY)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Count")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_training_curves(history: keras.callbacks.History, path: Path) -> None:
    """Save accuracy and loss curves for the final CNN training run."""
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, label in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        ax.plot(
            epochs,
            hist[metric],
            color=SERIES_1,
            linewidth=2,
            marker="o",
            markersize=4,
            label="Training",
        )
        ax.plot(
            epochs,
            hist[f"val_{metric}"],
            color=SERIES_2,
            linewidth=2,
            marker="o",
            markersize=4,
            label="Validation",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"CNN {label.lower()} per epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(color=GRIDLINE, linewidth=0.8)
        ax.set_axisbelow(True)
        _style_axes(ax)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_rf(args, splits) -> dict:
    """Fit the Random Forest baseline on flattened pixels."""
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = splits
    print(f"\n=== Random Forest ({args.rf_trees} trees, flattened pixels) ===")
    start = time.perf_counter()
    rf = build_rf(n_estimators=args.rf_trees, seed=args.seed)
    rf.fit(flatten(x_train), y_train)
    val_acc = accuracy_score(y_val, rf.predict(flatten(x_val)))
    test_acc = accuracy_score(y_test, rf.predict(flatten(x_test)))
    runtime = time.perf_counter() - start
    print(f"val_accuracy={val_acc:.4f}  test_accuracy={test_acc:.4f}  ({runtime:.1f}s)")
    return {"val_accuracy": val_acc, "test_accuracy": test_acc, "runtime_seconds": runtime}


def train_mlp(args, splits) -> dict:
    """Fit the MLP baseline on flattened pixels."""
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = splits
    print("\n=== MLP (flattened pixels) ===")
    start = time.perf_counter()
    mlp = build_mlp()
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )
    mlp.fit(
        flatten(x_train),
        y_train,
        validation_data=(flatten(x_val), y_val),
        epochs=args.mlp_epochs,
        batch_size=args.batch_size,
        callbacks=[stop],
        verbose=2,
    )
    _, val_acc = mlp.evaluate(flatten(x_val), y_val, verbose=0)
    _, test_acc = mlp.evaluate(flatten(x_test), y_test, verbose=0)
    runtime = time.perf_counter() - start
    print(f"val_accuracy={val_acc:.4f}  test_accuracy={test_acc:.4f}  ({runtime:.1f}s)")
    return {"val_accuracy": val_acc, "test_accuracy": test_acc, "runtime_seconds": runtime}


def train_cnn(args, splits):
    """Train the CNN (optionally tuner-searched) and evaluate on the test set."""
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = splits
    print("\n=== CNN (32x32x3 tensors) ===")
    start = time.perf_counter()

    if args.tune:
        import keras_tuner as kt

        tuner = kt.RandomSearch(
            hypermodel=build_cnn,
            objective="val_accuracy",
            max_trials=args.trials,
            seed=args.seed,
            directory=str(args.tuner_dir),
            project_name="cifar10_cnn",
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
        model = build_cnn(best_hp)
    else:
        model = build_cnn()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5
        ),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    _, val_acc = model.evaluate(x_val, y_val, verbose=0)
    _, test_acc = model.evaluate(x_test, y_test, verbose=0)
    runtime = time.perf_counter() - start
    print(f"val_accuracy={val_acc:.4f}  test_accuracy={test_acc:.4f}  ({runtime:.1f}s)")
    result = {
        "val_accuracy": val_acc,
        "test_accuracy": test_acc,
        "runtime_seconds": runtime,
    }
    return result, model, history


def main() -> None:
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    print("Loading CIFAR-10" + (" (smoke subset)" if args.smoke else "") + "...")
    splits = load_data(seed=args.seed, smoke=args.smoke)
    (x_train, _), (x_val, _), (x_test, y_test) = splits
    print(f"Train: {x_train.shape[0]}  Val: {x_val.shape[0]}  Test: {x_test.shape[0]}")

    results: dict[str, dict] = {}
    cnn_model = None
    cnn_history = None

    if args.model in ("all", "rf"):
        results["Random Forest"] = train_rf(args, splits)
    if args.model in ("all", "mlp"):
        results["MLP"] = train_mlp(args, splits)
    if args.model in ("all", "cnn"):
        results["CNN"], cnn_model, cnn_history = train_cnn(args, splits)

    # --- Comparison table ---------------------------------------------------
    print("\n=== Results ===")
    print(f"{'Model':<15}{'Val acc':>10}{'Test acc':>10}{'Runtime':>12}")
    for name in MODEL_ORDER:
        if name in results:
            r = results[name]
            print(
                f"{name:<15}{r['val_accuracy']:>10.4f}{r['test_accuracy']:>10.4f}"
                f"{r['runtime_seconds']:>11.1f}s"
            )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.results_dir / "summary.json"
    summary = {
        "dataset": "CIFAR-10",
        "seed": args.seed,
        "smoke": args.smoke,
        "results": results,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary: {summary_path}")

    # --- Figures --------------------------------------------------------------
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    if len(results) >= 2:
        comparison_path = args.figures_dir / "model_comparison.png"
        save_model_comparison(results, comparison_path)
        print(f"Saved figure: {comparison_path}")

    if cnn_model is not None:
        y_pred = np.argmax(cnn_model.predict(x_test, verbose=0), axis=1)
        report = classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
        )
        print(f"\nCNN per-class report:\n{report}")
        report_path = args.results_dir / "cnn_classification_report.txt"
        report_path.write_text(report)

        cm_path = args.figures_dir / "confusion_matrix.png"
        save_confusion_matrix(confusion_matrix(y_test, y_pred), CLASS_NAMES, cm_path)
        curves_path = args.figures_dir / "training_curves.png"
        save_training_curves(cnn_history, curves_path)
        print(f"Saved figures: {cm_path} and {curves_path}")


if __name__ == "__main__":
    main()
