"""CNN architecture for Fashion-MNIST.

``build_model`` doubles as a plain model factory and a keras-tuner hypermodel:

* called with no argument it returns a model built with fixed defaults;
* called with a ``keras_tuner.HyperParameters`` instance (as keras-tuner does
  during a search) it registers and reads the search space instead.

The search space exposes three hyperparameters: the number of convolutional
filters, the dropout rate, and the Adam learning rate.
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

from .data import IMAGE_SHAPE, NUM_CLASSES

DEFAULT_CONV_FILTERS = 32
DEFAULT_DROPOUT = 0.4
DEFAULT_LEARNING_RATE = 1e-3
DENSE_UNITS = 128


def build_model(hp=None) -> keras.Model:
    """Build and compile the CNN.

    Args:
        hp: Optional ``keras_tuner.HyperParameters``. When provided, the
            tunable hyperparameters are drawn from it; when None, fixed
            defaults are used.

    Returns:
        A compiled ``keras.Model``.
    """
    if hp is None:
        conv_filters = DEFAULT_CONV_FILTERS
        dropout_rate = DEFAULT_DROPOUT
        learning_rate = DEFAULT_LEARNING_RATE
    else:
        conv_filters = hp.Choice("conv_filters", values=[32, 64])
        dropout_rate = hp.Float("dropout", min_value=0.2, max_value=0.5, step=0.1)
        learning_rate = hp.Choice("learning_rate", values=[1e-2, 1e-3, 5e-4])

    model = keras.Sequential(
        [
            keras.Input(shape=IMAGE_SHAPE),
            layers.Conv2D(conv_filters, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(conv_filters * 2, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Flatten(),
            layers.Dense(DENSE_UNITS, activation="relu"),
            layers.Dropout(dropout_rate),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="fashion_mnist_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
