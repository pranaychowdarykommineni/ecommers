# CNN Image Classification

A complete image classification system built with PyTorch — from data loading to model training to a live web app that serves predictions.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## What This Project Does

This project takes an image as input and predicts which category it belongs to. It can learn to tell apart cats and dogs, different types of flowers, medical scans, or any set of image categories you provide.

The system handles everything from start to finish — loading your images, training a neural network to recognize them, measuring how well it performs, and serving predictions through a web interface where you can upload photos and get instant results.

---

## Features

- **Train from Scratch** — Custom-built SimpleCNN (VGG-style architecture with 4 convolutional stages)
- **Transfer Learning** — Use pretrained ImageNet backbones (ResNet18, ResNet34, ResNet50, EfficientNet_B0, MobileNet_V3)
- **YAML-Driven Configuration** — Every setting lives in a config file with CLI overrides
- **Self-Describing Checkpoints** — Class names, image size, and normalization stats are embedded in the saved model
- **Stratified Splits** — Training, validation, and test sets maintain class balance
- **Data Augmentation** — Random flips, crops, and color shifts for better generalization
- **Comprehensive Metrics** — Accuracy, precision, recall, F1 score, and confusion matrix
- **Mixed Precision Training** — Automatic Mixed Precision (AMP) for faster GPU training
- **Early Stopping** — Stops training when the model stops improving
- **Web Interface** — Drag-and-drop image upload with real-time predictions
- **Full Test Suite** — 21 pytest tests covering data, model, training, inference, and API

---

## Project Structure

```
CNN_Image_Classification/
│
├── src/                          # Core ML Pipeline
│   ├── __init__.py               # Package init and version
│   ├── config.py                 # Typed config objects, YAML loading, CLI overrides
│   ├── data.py                   # Datasets, transforms, stratified splits, dataloaders
│   ├── models.py                 # SimpleCNN + torchvision backbones behind one factory
│   ├── engine.py                 # Train/eval loops with metric computation
│   ├── train.py                  # Training entry point
│   ├── evaluate.py               # Checkpoint evaluation, confusion matrix, per-class report
│   ├── predict.py                # Predictor class for CLI and web app
│   ├── metrics.py                # Metric calculations (accuracy, F1, confusion matrix)
│   └── utils.py                  # Logging, seeding, device selection, checkpoint I/O
│
├── app/                          # Web Application
│   ├── __init__.py               # Package init
│   ├── app.py                    # Flask application factory
│   ├── templates/
│   │   └── index.html            # Upload UI with drag, drop, and paste
│   └── static/
│       ├── style.css             # Application styles
│       └── app.js                # Frontend JavaScript
│
├── configs/                      # YAML Configuration Files
│   ├── cifar10_scratch.yaml      # CIFAR-10 training from scratch
│   ├── cifar10_resnet18.yaml     # CIFAR-10 with ResNet18 transfer learning
│   ├── custom_transfer.yaml      # Custom dataset with pretrained backbone
│   ├── custom_folder.yaml        # Custom folder-based dataset
│   └── smoke_test.yaml           # Quick validation (synthetic data)
│
├── scripts/                      # Utility Scripts
│   ├── make_synthetic_dataset.py # Generate synthetic shape images for testing
│   └── smoke_test.sh             # End-to-end pipeline smoke test
│
├── tests/                        # Test Suite
│   ├── __init__.py
│   └── test_pipeline.py          # 21 tests covering the full pipeline
│
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/CNN_Image_Classification.git
cd CNN_Image_Classification

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

> **Note:** PyTorch installs a CPU build by default. For CUDA/GPU support, visit [pytorch.org](https://pytorch.org) and install torch/torchvision first, then install the rest of the requirements.

---

## Usage

### Quick Test (Smoke Test)

Trains a small model on generated shapes in about a minute on CPU — confirms the entire pipeline works:

```bash
python scripts/make_synthetic_dataset.py --root data/synthetic --per-class 60
python -m src.train --config configs/smoke_test.yaml --set train.epochs=15
```

### Train on CIFAR-10

```bash
python -m src.train --config configs/cifar10_scratch.yaml
```

### Train on Your Own Images

Organize your images in folders by class:

```
data/custom/
├── train/
│   ├── cats/
│   │   ├── img001.jpg
│   │   └── ...
│   └── dogs/
│       ├── img001.jpg
│       └── ...
└── test/
    ├── cats/
    └── dogs/
```

Then run:

```bash
python -m src.train --config configs/custom_transfer.yaml
```

### Override Any Setting from the Command Line

```bash
python -m src.train --config configs/custom_transfer.yaml \
  --set model.arch=efficientnet_b0 train.lr=3e-4 train.epochs=40 data.batch_size=16
```

---

## Training Output

Each training run saves to `train.output_dir`:

| File | Description |
|------|-------------|
| `best.pt` / `last.pt` | Model checkpoints with weights and inference metadata |
| `history.csv` | Per-epoch loss, accuracy, macro F1, learning rate, wall time |
| `training_curves.png` | Loss and score curves |
| `test_metrics.json` | Full metric dump including the confusion matrix |
| `config.yaml` | Resolved config for reproducibility |
| `run.log` | Console output log |

---

## Evaluation

```bash
python -m src.evaluate --checkpoint runs/cifar10_scratch/best.pt
```

Prints a per-class precision/recall/F1 table and writes `confusion_matrix.png` plus `test_metrics.json`.

---

## Prediction

### Command Line

```bash
# Single image
python -m src.predict --checkpoint runs/cifar10_scratch/best.pt --image photo.jpg

# Entire directory with top-3 predictions in JSON
python -m src.predict --checkpoint runs/cifar10_scratch/best.pt --dir samples/ --topk 3 --json
```

### Web Application

```bash
# Development server
CHECKPOINT_PATH=runs/cifar10_scratch/best.pt python -m app.app

# Production with Gunicorn
CHECKPOINT_PATH=runs/cifar10_scratch/best.pt \
  gunicorn -w 2 -b 0.0.0.0:8000 "app.app:create_app()"
```

### API Endpoints

| Route | Method | Purpose |
|-------|--------|---------|
| `/` | GET | Upload UI with drag, drop, and paste |
| `/health` | GET | Liveness check and model status |
| `/api/model` | GET | Architecture, classes, input size, validation scores |
| `/api/predict` | POST | Multipart image upload, returns ranked predictions |

### Example API Call

```bash
curl -F "image=@photo.jpg" -F "topk=3" http://localhost:8000/api/predict
```

```json
{
  "filename": "photo.jpg",
  "predictions": [
    {"label": "cat", "confidence": 0.9412, "index": 3},
    {"label": "dog", "confidence": 0.0388, "index": 5}
  ],
  "elapsed_ms": 18.4
}
```

---

## Running Tests

```bash
pytest -q
```

The test suite trains a real two-epoch model on generated data and exercises the checkpoint, CLI, and HTTP API against it.

---

## Two Training Approaches

### 1. Training from Scratch (SimpleCNN)

A custom-built CNN with four stages of convolutional layers that extract visual features, followed by global average pooling and a classification head. Best when you have enough data and want full control.

### 2. Transfer Learning (Pretrained Backbones)

Uses models pretrained on millions of ImageNet images (ResNet18, ResNet34, ResNet50, EfficientNet_B0, MobileNet_V3). Only the final classification layer is replaced and retrained for your categories. The pretrained backbone is initially frozen so the new head can stabilize, then gradually unfrozen with a smaller learning rate.

---

## Key Design Decisions

- **Self-describing checkpoints** — Class names, input size, channel statistics, and architecture are all stored inside the `.pt` file. The web app loads a checkpoint and nothing else.
- **Validation never sees augmentation** — Train and validation splits use separate transform pipelines to ensure honest evaluation.
- **Macro F1 as primary metric** — Accuracy hides classes the model never predicts; macro F1 treats every class equally.
- **Stratified and seeded splits** — Ensures every class is represented in every split, with reproducible results.
- **Channel statistics from data** — ImageNet means are wrong for X-rays, satellite images, or synthetic renders. Set `data.mean`/`data.std` to `null` to compute them from your training data.
- **Freeze-then-unfreeze transfer learning** — Prevents random head gradients from damaging pretrained features in early training steps.

---

## Known Limitations

- Single-label classification only (no multi-label support)
- Single GPU only (no distributed training)
- Flask app has no authentication or rate limiting — use a reverse proxy in production
- Softmax scores are not calibrated probabilities
- `load_checkpoint` uses `weights_only=False` — only load checkpoints you trust

---

## Tech Stack

- **Python 3.8+** — Core language
- **PyTorch** — Deep learning framework
- **torchvision** — Pretrained models and image transforms
- **Flask** — Web application framework
- **NumPy** — Numerical computing
- **Pillow** — Image processing
- **scikit-learn** — Metrics and stratified splitting
- **matplotlib** — Training curves and confusion matrix plots
- **PyYAML** — Configuration file parsing

---

## License

This project is available under the MIT License.
