# CNN Image Classifier — Fashion-MNIST

A compact convolutional neural network for classifying clothing images, built
with Keras/TensorFlow. Hyperparameters (convolutional filters, dropout rate,
learning rate) are selected automatically with a keras-tuner random search,
and the best configuration is retrained with early stopping and evaluated on
the held-out test set with a full classification report and confusion matrix.

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) is a public
benchmark dataset released by Zalando Research under the MIT licence:
70,000 grayscale 28x28 images of clothing items in 10 classes (60,000
training / 10,000 test). It is a drop-in replacement for the classic MNIST
digits, but noticeably harder.

No manual download is needed — Keras fetches the dataset automatically on
first run (about 30 MB, cached under `~/.keras/datasets`).

Preprocessing (`src/data.py`): pixel values are scaled to [0, 1], images are
reshaped to `(28, 28, 1)`, and 10% of the training set is held out as a
stratified validation split for tuning and early stopping.

Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker,
Bag, Ankle boot.

## Model architecture

A small CNN (`src/model.py`) — two convolution/pooling blocks followed by a
dense classification head:

| Layer | Details |
| --- | --- |
| Input | 28 x 28 x 1 grayscale image |
| Conv2D | `F` filters, 3x3 kernel, same padding, ReLU |
| MaxPooling2D | 2x2 |
| Conv2D | `2F` filters, 3x3 kernel, same padding, ReLU |
| MaxPooling2D | 2x2 |
| Flatten | — |
| Dense | 128 units, ReLU |
| Dropout | rate `D` |
| Dense (output) | 10 units, softmax |

Compiled with the Adam optimizer (learning rate `LR`) and sparse categorical
cross-entropy loss.

## Hyperparameter tuning

`build_model(hp)` exposes three hyperparameters to
[keras-tuner](https://keras.io/keras_tuner/):

| Hyperparameter | Search space |
| --- | --- |
| `conv_filters` (`F`) | {32, 64} |
| `dropout` (`D`) | 0.2 – 0.5 (step 0.1) |
| `learning_rate` (`LR`) | {1e-2, 1e-3, 5e-4} |

`src/train.py` runs a **RandomSearch** over this space (6 trials by default),
maximising validation accuracy, with early stopping inside each trial. The
best configuration is then retrained from scratch with early stopping
(`restore_best_weights=True`) and evaluated once on the untouched test set.

## Project structure

```
cnn-image-classifier/
├── src/
│   ├── data.py      # load & preprocess Fashion-MNIST (normalise, reshape, splits)
│   ├── model.py     # CNN definition + keras-tuner search space
│   └── train.py     # tuner search, final training, evaluation, figures
├── figures/         # confusion matrix & training curves (written by train.py)
├── requirements.txt
└── README.md
```

## How to run

Requires Python 3.10+.

```bash
# 1. Install dependencies (ideally inside a virtual environment)
pip install -r requirements.txt

# 2. Full pipeline: tuner search + final training + evaluation
python -m src.train

# Quick sanity check (~1 minute: tiny subset, 1 epoch, 2 trials)
python -m src.train --smoke
```

Useful flags:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--trials` | 6 | number of random-search trials |
| `--search-epochs` | 6 | epochs per tuner trial |
| `--epochs` | 15 | max epochs for final training (early stopping may end sooner) |
| `--batch-size` | 64 | batch size |
| `--seed` | 42 | random seed |
| `--figures-dir` | `figures` | where figures are written |
| `--tuner-dir` | `tuner_results` | keras-tuner working directory (git-ignored) |

The script prints the best hyperparameters, test accuracy, and a per-class
precision/recall/F1 report, and saves `figures/confusion_matrix.png` and
`figures/training_curves.png`.

## Results

A CPU-only reference run reaches roughly **91% test accuracy**; expect about
90–92% depending on the sampled trials and hardware. The hardest class is
Shirt, which is easily confused with T-shirt/top, Pullover, and Coat — visible
in the confusion matrix below.

![Confusion matrix](figures/confusion_matrix.png)

![Training curves](figures/training_curves.png)

## Tech stack

- Python, NumPy
- TensorFlow / Keras (model, training)
- keras-tuner (hyperparameter search)
- scikit-learn (stratified splits, evaluation metrics)
- Matplotlib (figures)

## Author

Kuan-Hao (Jeff) Tseng

## References

- Han Xiao, Kashif Rasul, Roland Vollgraf (2017). *Fashion-MNIST: a Novel
  Image Dataset for Benchmarking Machine Learning Algorithms.*
  [arXiv:1708.07747](https://arxiv.org/abs/1708.07747). Dataset by Zalando
  Research, MIT licence.
- O'Malley et al. (2019). *KerasTuner.* https://github.com/keras-team/keras-tuner
