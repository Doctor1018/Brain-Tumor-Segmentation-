# 🧠 Brain Tumor Segmentation using Deep Learning

A semantic segmentation model that detects and segments brain tumors from MRI scans using U-Net architecture.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

## 📋 Overview

This project implements a **U-Net** based deep learning model for automatic brain tumor segmentation. Given an MRI scan as input, the model produces a pixel-wise mask highlighting tumor regions.

**Key Features:**
- 🎯 Binary segmentation (Tumor vs Healthy tissue)
- 🏗️ U-Net architecture with skip connections
- 📊 Dice + BCE combined loss for handling class imbalance
- 📈 Comprehensive evaluation metrics (Dice, IoU, Precision, Recall)
- 🖼️ Visualization utilities for predictions

## 🗂️ Project Structure

```
Brain-Tumor-Segmentation/
├── src/
│   ├── __init__.py
│   ├── config.py      # Configuration and hyperparameters
│   ├── dataset.py     # Data loading and augmentation
│   ├── model.py       # U-Net architecture
│   ├── losses.py      # Loss functions (Dice, BCE)
│   ├── metrics.py     # Evaluation metrics
│   ├── train.py       # Training script
│   └── predict.py     # Inference and visualization
├── outputs/
│   ├── models/        # Saved model checkpoints
│   └── predictions/   # Output visualizations
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Doctor1018/Brain-Tumor-Segmentation-.git
cd Brain-Tumor-Segmentation-

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
python src/train.py --epochs 50 --batch_size 16 --lr 1e-4
```

### Inference

```bash
python src/predict.py --model_path outputs/models/best_model.pth --input path/to/scan.h5
```

## 📊 Model Architecture

The model uses **U-Net**, a convolutional neural network designed for biomedical image segmentation:

```
Input (3, 240, 240)
    │
    ▼
┌─────────────────────────────────────────────┐
│           ENCODER (Contracting Path)        │
├─────────────────────────────────────────────┤
│  Conv Block 1 → 64 channels                 │
│       ↓ MaxPool                             │
│  Conv Block 2 → 128 channels                │
│       ↓ MaxPool                             │
│  Conv Block 3 → 256 channels                │
│       ↓ MaxPool                             │
│  Conv Block 4 → 512 channels                │
│       ↓ MaxPool                             │
├─────────────────────────────────────────────┤
│           BOTTLENECK (1024 channels)        │
├─────────────────────────────────────────────┤
│           DECODER (Expanding Path)          │
├─────────────────────────────────────────────┤
│  Up Block 1 + Skip → 512 channels           │
│  Up Block 2 + Skip → 256 channels           │
│  Up Block 3 + Skip → 128 channels           │
│  Up Block 4 + Skip → 64 channels            │
└─────────────────────────────────────────────┘
    │
    ▼
Output (1, 240, 240) + Sigmoid
```

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Dice Coefficient** | 2×\|A∩B\| / (\|A\| + \|B\|) - Measures overlap |
| **IoU (Jaccard)** | \|A∩B\| / \|A∪B\| - Intersection over Union |
| **Pixel Accuracy** | Correct pixels / Total pixels |
| **Precision** | TP / (TP + FP) |
| **Recall** | TP / (TP + FN) |

## 📁 Dataset

This project uses the **BraTS 2020 Dataset**:
- 57,000+ 2D MRI slices in H5 format
- Multiple MRI modalities (T1, T1ce, T2, FLAIR)
- Ground truth segmentation masks

**Dataset Download:** [Kaggle BraTS 2020](https://www.kaggle.com/datasets/awsaf49/brats2020-training-data)

## ⚙️ Configuration

Modify `src/config.py` to adjust:

```python
# Training
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50

# Data Split
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Loss Weights
DICE_WEIGHT = 0.5
BCE_WEIGHT = 0.5
```

## 📝 Usage Examples

### Load and Predict

```python
from src.model import UNet
from src.predict import load_model, predict, visualize_overlay

# Load trained model
model = load_model("outputs/models/best_model.pth")

# Run prediction
pred_mask, prob_map = predict(model, mri_image)

# Visualize result
visualize_overlay(mri_image, pred_mask, save_path="result.png")
```

### Custom Training

```python
from src.train import Trainer
from src.model import UNet
from src.dataset import get_data_loaders

# Create data loaders
train_loader, val_loader, _ = get_data_loaders()

# Initialize model and trainer
model = UNet()
trainer = Trainer(model, train_loader, val_loader, ...)

# Train
trainer.train(num_epochs=50)
```

## 📜 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- BraTS Challenge for the dataset
- U-Net paper: [Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597)
