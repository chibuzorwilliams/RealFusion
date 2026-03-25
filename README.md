# RealFusion: Dual-Encoder Deepfake Detection

A hybrid deep learning approach combining ResNet-18 and CLIP for detecting AI-manipulated images.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## Project Overview

RealFusion uses a dual-encoder architecture to detect deepfakes by analyzing both low-level artifacts and high-level semantic inconsistencies. The model combines:

- **ResNet-18**: Detects texture artifacts and manipulation traces (trainable)
- **CLIP ViT-Large**: Captures semantic and contextual anomalies (frozen)
- **Fusion Network**: Integrates both feature spaces for classification

---

## Results

### Test Set Performance
| Metric | Score | Interpretation |
|--------|-------|----------------|
| **Accuracy** | 99.95% | 1,984/1,985 correct |
| **F1 Score** | 0.9995 | Near-perfect balance |
| **Precision** | 99.90% | 1 false positive (conservative detection) |
| **Recall** | 100.0% | Zero missed deepfakes |

### Validation Performance (Best Model - Epoch 4)
| Metric | Score |
|--------|-------|
| **Val Accuracy** | 100.0% |
| **Val F1 Score** | 1.000 |
| **Val Precision** | 100.0% |
| **Val Recall** | 100.0% |

### Training Details
- **Dataset**: 7,937 training images (50% real, 50% fake)
- **Validation**: 1,588 images (20% split)
- **Test**: 1,985 images (held-out)
- **Training Time**: ~1.3 hours on M3 Mac
- **Best Epoch**: 4/10

---

## Architecture

```
Input Image (224×224×3)
        │
        ├──────────────────┬─────────────────┐
        │                  │                 │
        ▼                  ▼                 │
   ResNet-18          CLIP ViT-L/14         │
   (Trainable)         (Frozen)             │
   11.2M params        303.2M params        │
        │                  │                 │
        ▼                  ▼                 │
   512-dim             768-dim              │
        │                  │                 │
        └────────┬─────────┘                 │
                 │                           │
                 ▼                           │
          Concatenate                        │
           (1280-dim)                        │
                 │                           │
                 ▼                           │
          Fusion Network                     │
       (1280 → 512 → 2)                     │
         362K params                         │
                 │                           │
                 ▼                           │
           [Real, Fake]                      │
```

### Model Statistics
- **Total Parameters**: 314.7M
- **Trainable Parameters**: 11.5M (ResNet + Fusion)
- **Frozen Parameters**: 303.2M (CLIP)

---

## Quick Start

### Prerequisites
- Python 3.8+
- 8GB+ RAM
- GPU recommended (works on CPU/MPS)

### Installation

```bash
# Clone repository
git clone https://github.com/chibuzorwilliams/RealFusion.git
cd RealFusion

# Create virtual environment
python -m venv venv
source venv/bin/activate 
# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

1. Download the COCO-based deepfake dataset
2. Organize as follows:
```
data/
├── train.csv
├── test.csv
├── Train/
│   ├── Original/
│   └── Manipulated/
└── Test/
    ├── Original/
    └── Manipulated/
```

### Training

```bash
# Run training script
python train.py

# Or use Jupyter notebook
jupyter notebook train.ipynb
```

### Inference

```python
import torch
from src.model import RealFusionModel
from PIL import Image
from torchvision import transforms

# Load model
model = RealFusionModel()
checkpoint = torch.load('checkpoints/best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Predict
with torch.no_grad():
    logits = model(img_tensor, clip_tensor)
    prediction = torch.argmax(logits, dim=1)
    print(f"Prediction: {'FAKE' if prediction == 1 else 'REAL'}")
```

---

## Model Analysis & Dataset Characteristics

### Data Integrity Validation

We conducted comprehensive checks for data leakage:

| Test | Result | Status |
|------|--------|--------|
| Duplicate images | 0 overlaps |
| Base image ID overlap | 0 overlaps |
| Label distribution | 49.6% fake (both) |
| Adversarial validation | AUC = 0.489 |

**Conclusion**: No data leakage detected. Train/test split is valid.

### What the Model Learned

Analysis revealed the model exploits multiple signal types:

#### 1. Low-Level Artifacts (Primary Signal)
Manipulated images have systematically different JPEG compression characteristics:
- **Real images**: Block variance = 1845.02
- **Fake images**: Block variance = 1617.56
- **Difference**: 12% lower variance in fakes

This is a legitimate signal - real-world manipulations introduce compression artifacts.

#### 2. Semantic Features (Secondary Signal)
The CLIP encoder captures high-level semantic inconsistencies from manipulation types:
- **S**: Semantic manipulation (object addition/removal)
- **E**: Enhancement (color/brightness)
- **C**: Copy-move forgery
- **I**: Inpainting

### Real-World Implications

**Strengths:**
- Dual-signal approach (texture + semantics) is robust
- 100% recall means zero missed deepfakes
- Architecture generalizes to multiple manipulation types

**Limitations:**
- Performance on adversarial deepfakes (GANs, diffusion) would likely be lower
- Model tuned to COCO-based manipulations
- Compression dependence may not apply to uncompressed sources

---

## Project Structure

```
RealFusion/
├── README.md                  # This file
├── requirements.txt           # Dependencies
├── train.py                   # Training script
├── .gitignore                # Git ignore rules
│
├── src/
│   ├── __init__.py
│   ├── dataset.py            # Dataset loader
│   └── model.py              # Model architecture
│
├── data/
│   └── README.md             # Dataset instructions
│
├── checkpoints/
│   └── best.pth              # Best model
│
└── results/
    ├── training_curves.png
    └── confusion_matrix.png
```

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| **Optimizer** | AdamW |
| **Learning Rate** | 1e-4 |
| **Weight Decay** | 1e-5 |
| **Batch Size** | 32 |
| **Epochs** | 10 |
| **LR Schedule** | Cosine Annealing |
| **Gradient Clipping** | 1.0 |
| **Dropout** | 0.3 |

---