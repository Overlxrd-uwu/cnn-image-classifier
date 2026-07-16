"""Model factories for the CIFAR-10 benchmark: Random Forest, MLP, and CNN.

The three models deliberately consume the data differently:

* ``build_rf`` and ``build_mlp`` operate on flattened 3,072-dimensional
  pixel vectors — no notion of spatial structure;
* ``build_cnn`` keeps the (32, 32, 3) tensor layout and learns local
  spatial filters, which is where the accuracy gap comes from.

``build_cnn`` doubles as a plain model factory and a keras-tuner hypermodel:
called with no argument it returns a model built with fixed defaults; called
with a ``keras_tuner.HyperParameters`` instance (as keras-tuner does during a
search) it registers and reads the search space instead.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from tensorflow import keras
from tensorflow.keras import layers

from .data import IMAGE_SHAPE, NUM_CLASSES

DEFAULT_CONV_BASE = 32
DEFAULT_DENSE_DROPOUT = 0.5
DEFAULT_LEARNING_RATE = 1e-3
DENSE_UNITS = 128


def build_rf(n_estimators: int = 100, seed: int = 42) -> RandomForestClassifier:
    """Random Forest baseline on flattened pixels (all CPU cores)."""
    return RandomForestClassifier(
        n_estimators=n_estimators, n_jobs=-1, random_state=seed
    )


def build_mlp(learning_rate: float = DEFAULT_LEARNING_RATE) -> keras.Model:
    """Fully-connected baseline on flattened pixels."""
    input_dim = IMAGE_SHAPE[0] * IMAGE_SHAPE[1] * IMAGE_SHAPE[2]
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,)),
            layers.Dense(512, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="cifar10_mlp",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _conv_block(filters: int, dropout_rate: float) -> list[layers.Layer]:
    """Two 3x3 conv layers (BN + ReLU) followed by pooling and dropout."""
    return [
        layers.Conv2D(filters, kernel_size=3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(filters, kernel_size=3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Dropout(dropout_rate),
    ]


def build_cnn(hp=None) -> keras.Model:
    """Build and compile the CNN.

    Args:
        hp: Optional ``keras_tuner.HyperParameters``. When provided, the
            tunable hyperparameters are drawn from it; when None, fixed
            defaults are used.

    Returns:
        A compiled ``keras.Model``.
    """
    if hp is None:
        conv_base = DEFAULT_CONV_BASE
        dense_dropout = DEFAULT_DENSE_DROPOUT
        learning_rate = DEFAULT_LEARNING_RATE
    else:
        conv_base = hp.Choice("conv_base", values=[32, 48, 64])
        dense_dropout = hp.Float(
            "dense_dropout", min_value=0.3, max_value=0.5, step=0.1
        )
        learning_rate = hp.Choice("learning_rate", values=[1e-3, 5e-4])

    model = keras.Sequential(
        [
            keras.Input(shape=IMAGE_SHAPE),
            # Light augmentation; active during training only.
            layers.RandomFlip("horizontal"),
            layers.RandomTranslation(0.1, 0.1),
            *_conv_block(conv_base, dropout_rate=0.2),
            *_conv_block(conv_base * 2, dropout_rate=0.3),
            *_conv_block(conv_base * 4, dropout_rate=0.4),
            layers.Flatten(),
            layers.Dense(DENSE_UNITS, activation="relu"),
            layers.Dropout(dense_dropout),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="cifar10_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
