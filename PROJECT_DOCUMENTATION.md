# 🦽 Disabled Person Detection System
### Project Documentation

---

## 📋 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [System Architecture](#3-system-architecture)
4. [Dataset](#4-dataset)
5. [Model Training](#5-model-training)
6. [Training Results & Performance](#6-training-results--performance)
7. [Project Structure](#7-project-structure)
8. [Installation & Setup](#8-installation--setup)
9. [Usage Guide](#9-usage-guide)
10. [Detection Classes](#10-detection-classes)
11. [Technical Specifications](#11-technical-specifications)
12. [Dependencies](#12-dependencies)
13. [File Descriptions](#13-file-descriptions)
14. [Limitations & Future Work](#14-limitations--future-work)

---

## 1. Project Overview

The **Disabled Person Detection System** is a real-time computer vision application that uses deep learning to detect and identify individuals with mobility disabilities and mobility aids in video streams and images. The system leverages **YOLOv11** (You Only Look Once), a state-of-the-art object detection architecture, fine-tuned on a custom dataset of disabled persons and mobility-assist devices.

This system can be used in:
- Smart surveillance systems for accessibility monitoring
- Public infrastructure management (prioritizing elevators, ramps, etc.)
- Assistive technology pipelines
- Research and analytics on accessibility usage

---

## 2. Objectives

- ✅ Detect people with mobility disabilities in real time using webcam feeds
- ✅ Detect disabilities from static images
- ✅ Classify 6 distinct mobility aid categories with bounding boxes and confidence scores
- ✅ Support both built-in and external webcam input
- ✅ Provide an easy-to-use terminal-based menu interface

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────┐
│               Disabled Detection System              │
├─────────────────────────────────────────────────────┤
│  Input Sources                                       │
│  ┌────────────────┐   ┌────────────────────────┐    │
│  │  Default Webcam│   │  External Webcam (USB) │    │
│  └────────┬───────┘   └───────────┬────────────┘    │
│           │                       │                  │
│           └──────────┬────────────┘                  │
│                      │                               │
│              ┌───────▼────────┐                      │
│              │  OpenCV Frame  │                      │
│              │  Capture (cv2) │                      │
│              └───────┬────────┘                      │
│                      │                               │
│              ┌───────▼────────┐                      │
│              │  YOLOv11 Model │  ← best.pt           │
│              │  (Ultralytics) │                      │
│              └───────┬────────┘                      │
│                      │                               │
│         ┌────────────▼────────────────┐              │
│         │  Bounding Box + Label Draw  │              │
│         │  (Class Name + Confidence)  │              │
│         └────────────┬────────────────┘              │
│                      │                               │
│              ┌───────▼────────┐                      │
│              │  Output Window │                      │
│              │  (cv2.imshow)  │                      │
│              └────────────────┘                      │
│                                                      │
│  Also supports: Static Image Input (via Tkinter)     │
└─────────────────────────────────────────────────────┘
```

---

## 4. Dataset

### Split Summary

| Split       | Location             | Approximate Size |
|-------------|----------------------|-----------------|
| Training    | `train/images/`      | ~6,976 files     |
| Validation  | `valid/images/`      | ~1,529 files     |
| Test        | `test/images/`       | ~1,494 files     |

### Dataset Configuration (`data.yaml`)

```yaml
path: D:/robotrix/disabled detection

train: train/images
val:   valid/images
test:  test/images

nc: 6
names:
  0: bicycle
  1: person_cane
  2: person_crutches
  3: person_walking_frame
  4: person_wheelchair
  5: stroller
```

- **nc**: 6 (number of classes)
- All images are annotated in YOLO format (`.txt` label files alongside images)

---

## 5. Model Training

### Base Model
- **Architecture**: YOLOv11n (nano) — `yolo11n.pt`
- **Framework**: Ultralytics YOLOv11 (v8.0.227 API)
- **Training Mode**: Transfer learning (pretrained weights fine-tuned on custom dataset)

### Training Configuration (`args.yaml`)

| Parameter         | Value       |
|-------------------|-------------|
| Model             | YOLOv11     |
| Epochs            | 5           |
| Batch Size        | 8           |
| Image Size        | 640×640     |
| Device            | GPU (CUDA)  |
| Optimizer         | Auto        |
| Learning Rate     | 0.01        |
| LR Final          | 0.01        |
| Momentum          | 0.937       |
| Weight Decay      | 0.0005      |
| Warmup Epochs     | 3           |
| IOU Threshold     | 0.70        |
| AMP (Mixed Prec.) | Enabled     |
| Mosaic Augment    | Enabled     |
| Flip LR           | 0.5         |

### Output Artifacts
- **Best Weights**: `best.pt`
- **Last Weights**: `last.pt`
- **Training Curves**: `runs/detect/train/results.png`
- **Confusion Matrix**: `runs/detect/train/confusion_matrix.png`

---

## 6. Training Results & Performance

### Epoch-by-Epoch Metrics

| Epoch | Train Box Loss | Train Cls Loss | Precision | Recall  | mAP@50  | mAP@50-95 |
|-------|---------------|---------------|-----------|---------|---------|-----------|
| 1     | 1.0612        | 1.2484        | 73.28%    | 38.21%  | 45.14%  | 34.71%    |
| 2     | 1.0817        | 1.2441        | 71.64%    | 41.61%  | 42.83%  | 31.62%    |
| 3     | 1.0541        | 1.2202        | 49.39%    | 41.18%  | 47.29%  | 35.12%    |
| 4     | 1.0136        | 1.1285        | 82.29%    | 48.79%  | 51.41%  | 39.80%    |
| **5** | **0.9471**    | **1.0204**    | **86.99%**| **50.10%** | **56.18%** | **44.59%** |

### Final Model Performance (Epoch 5 — `best.pt`)

| Metric             | Value     |
|--------------------|-----------|
| **Precision**      | **86.99%** |
| **Recall**         | **50.10%** |
| **mAP@50**         | **56.18%** |
| **mAP@50-95**      | **44.59%** |
| Training Time      | ~1022 sec |
| Inference Confidence Threshold | 0.40 |

> **Note**: The model shows a strong precision of ~87%, meaning most detections are correct. The recall of ~50% indicates room for improvement — increasing training epochs would likely capture more true positives.

---

## 7. Project Structure

```
disabled_detection/
│
├── disability_detection.py        # Main application (menu + detection logic)
├── realtime_detection.py          # Standalone bare-bones webcam detection script
├── data.yaml                      # YOLO dataset configuration
├── requirements.txt               # Python dependencies
├── run.bat                        # Windows launcher script
├── best.pt                        # Best trained model weights (~22.5 MB)
├── last.pt                        # Last epoch model weights (~22.5 MB)
├── yolo11n.pt                     # Base YOLOv11 nano model
│
├── train/                         # Training images + labels
│   └── images/
├── valid/                         # Validation images + labels
│   └── images/
├── test/                          # Test images + labels
│   └── images/
│
├── runs/
│   └── detect/
│       └── train/
│           ├── results.csv               # Epoch-wise metrics
│           ├── results.png               # Training curves graph
│           ├── confusion_matrix.png      # Class confusion matrix
│           ├── confusion_matrix_normalized.png
│           ├── BoxF1_curve.png           # F1-Confidence curve
│           ├── BoxPR_curve.png           # Precision-Recall curve
│           ├── BoxP_curve.png            # Precision curve
│           ├── BoxR_curve.png            # Recall curve
│           ├── labels.jpg               # Dataset label distribution
│           ├── train_batch0.jpg         # Sample training batch
│           ├── val_batch0_labels.jpg    # Validation ground truth
│           ├── val_batch0_pred.jpg      # Validation predictions
│           └── weights/
│               ├── best.pt
│               └── last.pt
│
└── venv/                          # Python virtual environment
```

---

## 8. Installation & Setup

### Prerequisites
- Windows OS
- Python 3.9 or newer
- CUDA-compatible GPU (recommended for real-time inference)
- Webcam (for live detection)

### Step 1: Clone / Navigate to Project

```bash
cd D:\robotrix\disabled_detection
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate Virtual Environment

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Verify Model File

Ensure `best.pt` is present in the project root:

```
disabled_detection/
└── best.pt   ✅
```

---

## 9. Usage Guide

### Option A: Quick Launch (Recommended)

Simply double-click or run:

```bash
run.bat
```

### Option B: Manual Launch

```bash
cd D:\robotrix\disabled_detection
venv\Scripts\activate
python disability_detection.py
```

### Main Menu

```
==== Disabled Detection System ====
1. Default Webcam       → Uses built-in webcam (index 0)
2. External Webcam      → Uses USB webcam (enter index 1 or 2)
3. Select Image         → Opens file dialog to pick an image
4. Exit                 → Quit the program
```

### Controls

| Key         | Action                        |
|-------------|-------------------------------|
| `Q` / `ESC` | Exit webcam feed              |
| Mouse click | (Image mode) Close after view |

### Image Mode
- A file dialog will open for you to select `.jpg`, `.png`, or `.jpeg`
- Detection results are shown in a popup window
- You can process multiple images in sequence

---

## 10. Detection Classes

The system detects **6 classes** of mobility disabilities and aids:

| ID | Class Name                  | Display Label                |
|----|-----------------------------|------------------------------|
| 0  | `bicycle`                   | Bicycle                      |
| 1  | `person_cane`               | Person with Cane             |
| 2  | `person_crutches`           | Person with Crutches         |
| 3  | `person_walking_frame`      | Person with Walking Frame    |
| 4  | `person_wheelchair`         | Person with Wheelchair       |
| 5  | `stroller`                  | Stroller                     |

- Detected objects are outlined with a **green bounding box**
- Label text shows: `Class Name + Confidence Score` (e.g., `Person with Wheelchair 0.87`)

---

## 11. Technical Specifications

| Component               | Detail                                 |
|-------------------------|----------------------------------------|
| Object Detection Model  | YOLOv11 (nano)                         |
| ML Framework            | Ultralytics 8.0.227                    |
| Deep Learning Backend   | PyTorch (CUDA GPU)                     |
| Image Processing        | OpenCV (cv2)                           |
| GUI / File Dialog       | Tkinter                                |
| Input Resolution        | 640×640 (model input size)             |
| Webcam Capture API      | `cv2.CAP_DSHOW` (DirectShow, Windows)  |
| Output Window Size      | 900×600 pixels                         |
| Confidence Threshold    | 0.40 (40%)                             |
| Inference Device        | GPU (CUDA) / CPU fallback              |
| Language                | Python 3.x                             |
| OS Support              | Windows (primary), Linux (compatible)  |

---

## 12. Dependencies

Listed in `requirements.txt`:

| Package              | Version      | Purpose                          |
|----------------------|--------------|----------------------------------|
| `ultralytics`        | 8.0.227      | YOLOv11 model loading & inference|
| `torch`              | latest       | Deep learning backend (PyTorch)  |
| `torchvision`        | latest       | Vision utilities for PyTorch     |
| `torchaudio`         | latest       | Audio utilities (PyTorch bundle) |
| `opencv-python`      | latest       | Image/video capture & rendering  |
| `numpy`              | 1.26.4       | Numerical computations           |
| `pillow`             | latest       | Image format support             |

---

## 13. File Descriptions

### `disability_detection.py` — Main Application
The primary entry point. Contains:
- `detect_from_camera(cam_index)` — Reads frames from a webcam, runs YOLO inference per frame, draws green bounding boxes with labels, exits on Q/ESC
- `detect_from_image()` — Opens a Tkinter file dialog, runs YOLO on a selected static image, displays results
- `main()` — Displays the 4-option menu and routes user choices

### `realtime_detection.py` — Standalone Script
A simpler, script-style real-time detector without the menu. Uses GPU (CUDA device 0), stricter class filtering, and a lower confidence threshold of 0.25.

### `data.yaml` — Dataset Config
Defines the paths to train/val/test splits and the 6 class names used during training.

### `best.pt` — Trained Model Weights
The best-performing checkpoint from training (Epoch 5). ~22.5 MB. Used by the application for inference.

### `run.bat` — Windows Launch Script
Activates the virtual environment and starts `disability_detection.py` automatically with a single double-click.

### `requirements.txt` — Dependencies List
All Python packages required to run the project.

---

## 14. Limitations & Future Work

### Current Limitations

| Limitation                     | Detail                                                           |
|-------------------------------|------------------------------------------------------------------|
| Low Recall (~50%)             | Model misses ~50% of real instances; more training data/epochs needed |
| 5 Epochs Only                 | Short training; mAP would improve significantly with 50–100 epochs   |
| No GPU Auto-detect             | `realtime_detection.py` hard-codes CUDA device 0                |
| Windows-specific               | `cv2.CAP_DSHOW` is Windows-only; Linux/Mac requires adjustment   |
| No multi-person tracking       | Detects but doesn't track individuals across frames (no IDs)     |

### Suggested Future Improvements

- [ ] Increase training to 50–100 epochs for better recall and mAP
- [ ] Add **ByteTrack / DeepSORT** for persistent person tracking with unique IDs
- [ ] Add alert/notification system when a disabled person is detected
- [ ] Export model to **ONNX** or **TensorRT** for faster inference
- [ ] Add a **GUI dashboard** (e.g., PyQt5 or Streamlit) for a better user experience
- [ ] Support **RTSP IP camera streams**
- [ ] Add **detection logging** (timestamps, class counts, saved screenshots)
- [ ] Deploy as a **Docker container** for portability

---

## 📅 Project Info

| Field         | Detail                          |
|---------------|---------------------------------|
| Project Name  | Disabled Person Detection System|
| Model Used    | YOLOv11n (Custom Fine-Tuned)    |
| Dataset Size  | ~10,000 images (train+val+test) |
| Classes       | 6                               |
| Best mAP@50   | 56.18%                          |
| Best Precision| 86.99%                          |
| Date          | March 2026                      |
| Platform      | Windows + Python + PyTorch      |

---

*Documentation generated for the Disabled Person Detection System — Robotrix Project*
