# Dataset Information

## Overview

This project uses a COCO-based deepfake dataset with 9,922 total images.

## Dataset Statistics

### Training Set (`train.csv`)
- **Total samples**: 7,937
- **Real images**: 4,000 (50.4%)
- **Fake images**: 3,937 (49.6%)

### Test Set (`test.csv`)
- **Total samples**: 1,985
- **Real images**: 1,000 (50.4%)
- **Fake images**: 985 (49.6%)

## Manipulation Types

| Code | Type | Description |
|------|------|-------------|
| **S** | Semantic | Object addition/removal |
| **E** | Enhancement | Color, brightness adjustments |
| **C** | Copy-move | Duplicated regions |
| **I** | Inpainting | Filled/removed areas |

## Required Directory Structure

```
data/
├── train.csv
├── test.csv
├── Train/
│   ├── Original/       # ~4,000 real images
│   └── Manipulated/    # ~3,937 fake images
└── Test/
    ├── Original/       # ~1,000 real images
    └── Manipulated/    # ~985 fake images
```

## CSV Format

| Column | Description |
|--------|-------------|
| `Image` | Filename (e.g., `COCO_DF_S000B00000_00231947.jpg`) |
| `Caption` | Image description |
| `Manipulation Type` | S, E, C, I, or empty |
| `Label` | **0 = Real**, **1 = Fake** |

## File Naming

**Fake images**: `COCO_DF_[TYPE][PARAMS]_[ID].jpg`
- Example: `COCO_DF_S000B00000_00231947.jpg`

**Real images**: `[NUMERIC_ID].jpg`
- Example: `2148982.jpg`

## Download

The dataset is not included due to size (~5GB). Place your files following the structure above.
