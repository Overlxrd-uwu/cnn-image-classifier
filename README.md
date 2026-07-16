# CIFAR-10 Image Classification — Random Forest vs MLP vs CNN

A three-way benchmark on CIFAR-10 that measures what convolutional structure
actually buys on image data. All three models train on identical stratified
splits; the Random Forest and MLP consume the images as flattened
3,072-dimensional pixel vectors, while a compact VGG-style CNN keeps the
`(32, 32, 3)` tensor layout — and wins by more than 33 percentage points.

## Results

Full CPU-only run (`python -m src.train`, seed 42):

| Model | Input format | Val accuracy | Test accuracy | Runtime |
| --- | --- | --- | --- | --- |
| Random Forest (100 trees) | flattened 3,072-dim vectors | 0.464 | 0.463 | ~21 s |
| MLP (512-256, BN + dropout) | flattened 3,072-dim vectors | 0.501 | 0.507 | ~93 s |
| CNN (VGG-style + augmentation) | 32 x 32 x 3 tensors | 0.858 | **0.842** | ~26 min |

![Model comparison](figures/model_comparison.png)

The gap is the point of the exercise: pixel-vector models can only treat each
pixel as an independent feature, so they top out around 50% here, while the
CNN's local filters and pooling exploit spatial structure directly. The
hardest classes for the CNN are the deformable animals — Cat (F1 0.70),
Dog (0.76), and Bird (0.78) — while rigid vehicles are nearly solved
(Automobile 0.93, Ship 0.92, Truck 0.91). The full per-class report is in
[`results/cnn_classification_report.txt`](results/cnn_classification_report.txt)
and the run summary in [`results/summary.json`](results/summary.json).

![Confusion matrix](figures/confusion_matrix.png)

![Training curves](figures/training_curves.png)

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009) is
a public benchmark of 60,000 colour 32x32 images in 10 classes (50,000
training / 10,000 test). No manual download is needed — Keras fetches the
dataset automatically on first run (about 170 MB, cached under
`~/.keras/datasets`).

Preprocessing (`src/data.py`): pixel values are scaled to [0, 1] and 10% of
the training set is held out as a stratified validation split shared by all
three models. A `flatten` helper reshapes image tensors to `(n, 3072)`
vectors for the models that cannot exploit spatial structure.

Classes: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck.

## Models

All factories live in `src/models.py`.

**Random Forest** — scikit-learn `RandomForestClassifier`, 100 trees, all CPU
cores. A strong classical baseline on tabular data, used here to show its
limits on raw pixels.

**MLP** — two fully-connected blocks (512 and 256 units, ReLU) with batch
normalization and dropout 0.3, softmax head, Adam. Early stopping on
validation loss.

**CNN** — a compact VGG-style network:

| Stage | Details |
| --- | --- |
| Augmentation | random horizontal flip + 10% translation (training only) |
| Block 1 | 2 x [Conv 3x3, 32 filters, BN, ReLU] → MaxPool → Dropout 0.2 |
| Block 2 | 2 x [Conv 3x3, 64 filters, BN, ReLU] → MaxPool → Dropout 0.3 |
| Block 3 | 2 x [Conv 3x3, 128 filters, BN, ReLU] → MaxPool → Dropout 0.4 |
| Head | Flatten → Dense 128 (ReLU) → Dropout 0.5 → Dense 10 (softmax) |

Compiled with Adam (1e-3) and sparse categorical cross-entropy; trained with
`ReduceLROnPlateau` and early stopping on validation loss.

### Optional hyperparameter search

`build_cnn(hp)` doubles as a [keras-tuner](https://keras.io/keras_tuner/)
hypermodel. `python -m src.train --tune` runs a small RandomSearch over the
convolutional base width {32, 48, 64}, the dense dropout rate (0.3–0.5), and
the learning rate {1e-3, 5e-4} before the final training.

## Project structure

```
cnn-image-classifier/
├── src/
│   ├── data.py      # load & preprocess CIFAR-10 (normalise, splits, flatten)
│   ├── models.py    # RF / MLP / CNN factories + keras-tuner search space
│   └── train.py     # trains all three, comparison table, figures, summary
├── figures/         # comparison chart, confusion matrix, training curves
├── results/         # summary.json + CNN per-class classification report
├── requirements.txt
└── README.md
```

## How to run

Requires Python 3.10+.

```bash
# 1. Install dependencies (ideally inside a virtual environment)
pip install -r requirements.txt

# 2. Full benchmark: RF + MLP + CNN (~30 min on CPU)
python -m src.train

# Train a single model
python -m src.train --model cnn

# Quick sanity check (~2 minutes: tiny subset, 1 epoch, 10 trees)
python -m src.train --smoke
```

Useful flags:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | `all` | which model(s) to train: `all`, `rf`, `mlp`, `cnn` |
| `--epochs` | 35 | max epochs for the CNN (early stopping may end sooner) |
| `--mlp-epochs` | 25 | max epochs for the MLP |
| `--rf-trees` | 100 | Random Forest tree count |
| `--batch-size` | 128 | batch size for the Keras models |
| `--tune` | off | keras-tuner RandomSearch for the CNN before final training |
| `--trials` | 4 | tuner trials when `--tune` is set |
| `--seed` | 42 | random seed |
| `--figures-dir` | `figures` | where figures are written |
| `--results-dir` | `results` | where the summary JSON and report are written |

The script prints the comparison table and the CNN's per-class
precision/recall/F1 report, and saves `figures/model_comparison.png`,
`figures/confusion_matrix.png`, and `figures/training_curves.png`.

## Tech stack

- Python, NumPy
- scikit-learn (Random Forest, splits, evaluation metrics)
- TensorFlow / Keras (MLP and CNN, training)
- keras-tuner (optional hyperparameter search)
- Matplotlib (figures)

## Author

Kuan-Hao (Jeff) Tseng

## References

- Alex Krizhevsky (2009). *Learning Multiple Layers of Features from Tiny
  Images.* [Technical report](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf),
  University of Toronto. (CIFAR-10 dataset.)
- O'Malley et al. (2019). *KerasTuner.* https://github.com/keras-team/keras-tuner
