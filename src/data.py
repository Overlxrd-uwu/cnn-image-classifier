"""Data loading and preprocessing for the CIFAR-10 benchmark.

CIFAR-10 (Krizhevsky, 2009) is a public benchmark dataset: 60,000 colour
32x32 images in 10 classes (50,000 train / 10,000 test). Keras downloads it
automatically on first use, so no manual data setup is needed.

The CNN consumes the images as (32, 32, 3) tensors, preserving spatial
structure; the Random Forest and MLP baselines consume the same images
flattened to 3,072-dimensional vectors (see ``flatten``).
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras

IMAGE_SHAPE = (32, 32, 3)
NUM_CLASSES = 10

CLASS_NAMES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
]


def _preprocess(images: np.ndarray) -> np.ndarray:
    """Scale pixel values to [0, 1]."""
    return images.astype("float32") / 255.0


def flatten(images: np.ndarray) -> np.ndarray:
    """Flatten (n, 32, 32, 3) image tensors to (n, 3072) feature vectors.

    Used for the models that cannot exploit spatial structure (Random
    Forest, MLP); the CNN keeps the original tensor layout.
    """
    return images.reshape(images.shape[0], -1)


def _stratified_subset(x: np.ndarray, y: np.ndarray, n: int, seed: int):
    """Return a class-balanced random subset of (x, y) with ``n`` examples."""
    x_subset, _, y_subset, _ = train_test_split(
        x, y, train_size=n, stratify=y, random_state=seed
    )
    return x_subset, y_subset


def load_data(
    val_fraction: float = 0.1,
    seed: int = 42,
    smoke: bool = False,
    smoke_train: int = 600,
    smoke_test: int = 200,
):
    """Load CIFAR-10 and return train / validation / test splits.

    Args:
        val_fraction: Fraction of the training data held out for validation
            (split is stratified by class).
        seed: Random seed for the validation split and smoke subsampling.
        smoke: If True, work on a tiny class-balanced subset so the whole
            pipeline runs in minutes (used by ``python -m src.train --smoke``).
        smoke_train: Training subset size when ``smoke`` is True.
        smoke_test: Test subset size when ``smoke`` is True.

    Returns:
        ``(x_train, y_train), (x_val, y_val), (x_test, y_test)`` where images
        are float32 arrays of shape (n, 32, 32, 3) scaled to [0, 1] and labels
        are integer arrays of shape (n,).
    """
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

    # CIFAR-10 labels arrive as (n, 1) column vectors; flatten to (n,).
    y_train = y_train.reshape(-1)
    y_test = y_test.reshape(-1)

    if smoke:
        x_train, y_train = _stratified_subset(x_train, y_train, smoke_train, seed)
        x_test, y_test = _stratified_subset(x_test, y_test, smoke_test, seed)

    x_train = _preprocess(x_train)
    x_test = _preprocess(x_test)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=val_fraction, stratify=y_train, random_state=seed
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
