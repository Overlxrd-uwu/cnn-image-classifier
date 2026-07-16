"""Data loading and preprocessing for the Fashion-MNIST classifier.

Fashion-MNIST (Xiao, Rasul & Vollgraf, 2017) is a public benchmark dataset
released by Zalando Research under the MIT licence: 70,000 grayscale 28x28
images of clothing items in 10 classes (60,000 train / 10,000 test). Keras
downloads it automatically on first use, so no manual data setup is needed.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras

IMAGE_SHAPE = (28, 28, 1)
NUM_CLASSES = 10

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def _preprocess(images: np.ndarray) -> np.ndarray:
    """Scale pixel values to [0, 1] and add the single channel axis."""
    images = images.astype("float32") / 255.0
    return np.expand_dims(images, axis=-1)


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
    """Load Fashion-MNIST and return train / validation / test splits.

    Args:
        val_fraction: Fraction of the training data held out for validation
            (split is stratified by class).
        seed: Random seed for the validation split and smoke subsampling.
        smoke: If True, work on a tiny class-balanced subset so the whole
            pipeline runs in seconds (used by ``python -m src.train --smoke``).
        smoke_train: Training subset size when ``smoke`` is True.
        smoke_test: Test subset size when ``smoke`` is True.

    Returns:
        ``(x_train, y_train), (x_val, y_val), (x_test, y_test)`` where images
        are float32 arrays of shape (n, 28, 28, 1) scaled to [0, 1] and labels
        are integer arrays of shape (n,).
    """
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    if smoke:
        x_train, y_train = _stratified_subset(x_train, y_train, smoke_train, seed)
        x_test, y_test = _stratified_subset(x_test, y_test, smoke_test, seed)

    x_train = _preprocess(x_train)
    x_test = _preprocess(x_test)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=val_fraction, stratify=y_train, random_state=seed
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
