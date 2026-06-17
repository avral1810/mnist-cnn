# MNIST CNN

A small PyTorch project for training and evaluating a convolutional neural
network on MNIST.

The goal is not only high MNIST accuracy. This repository is a clean ML
engineering exercise: data pipelines, model structure, training loops,
evaluation, reproducibility, and experiment organization.

## Current Status

- Dataset: MNIST
- Model: two-block CNN classifier
- Split: 54,000 training, 6,000 validation, 10,000 test samples
- Loss: cross-entropy
- Optimizer: Adam
- Current observed performance: about 99% test accuracy after a short run

## Project Structure

```text
.
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── outputs/
│   ├── figures/
│   └── metrics/
├── scripts/
│   └── train.py
├── src/
│   └── digit_classifier/
│       ├── data.py
│       ├── evaluate.py
│       ├── model.py
│       ├── train.py
│       └── utils.py
├── requirements.txt
└── pyproject.toml
```

The package code lives under `src/digit_classifier/`. The script in
`scripts/train.py` is the experiment entry point.

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the project in editable mode:

```bash
python -m pip install -e .
```

Editable installation lets scripts import the local package without setting
`PYTHONPATH`.

## Training

Run training from the repository root:

```bash
python scripts/train.py
```

The training script:

1. Builds MNIST train, validation, and test loaders.
2. Creates the CNN model.
3. Trains for the configured number of epochs.
4. Reports validation metrics during training.
5. Evaluates on the test set at the end.

Example output:

```text
Epoch 1/5 | train_loss=0.2416 | val_loss=0.0891 | val_accuracy=97.10%
Epoch 5/5 | train_loss=0.0271 | val_loss=0.0402 | val_accuracy=98.73%
TEST
test_loss=0.0300 | test_accuracy=98.93%
```

## Model

The model is a compact CNN:

```text
Input:  B x 1 x 28 x 28
CNN:    Conv/ReLU/Pool -> Conv/ReLU/Pool
Flatten
Head:   Linear/ReLU -> Linear
Output: B x 10 logits
```

See [src/digit_classifier/README.md](src/digit_classifier/README.md) for the
architecture diagram.

## Notes

- `data/`, `outputs/`, and `checkpoints/` are ignored by Git.
- The test set should be used only for final evaluation.
- The next project-quality steps are checkpointing the best validation model,
  adding reproducibility seeds, and writing focused tests.
