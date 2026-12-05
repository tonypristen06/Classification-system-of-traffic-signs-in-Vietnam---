# Vietnamese Traffic Sign Detection and Classification (YOLOv8s, SVM & Enhanced LeNet-5)

## Overview
This project presents an end-to-end **two-stage deep learning and machine learning pipeline** for detecting and classifying Vietnamese traffic signs from street-level images. It was developed as the final project for the course **Introduction to Computer Vision (CS231)** at the **University of Information Technology (UIT) – VNUHCM**.

Instead of relying on manual bounding box inputs, our system automatically locates traffic signs in full scene images and classifies them into 5 standard categories according to **QCVN 41:2019**:
- **Stage 1 – Object Detection (BT1):** Single-class **YOLOv8s** (`traffic_sign`) with Agnostic NMS and geometric post-processing.
- **Stage 2 – Fine-Grained Classification (BT2):** Comparative evaluation between traditional feature engineering (**HOG + Color Features + SVM**) and deep convolutional networks (**Enhanced LeNet-5**).

---

## Problem Statement
- **Goal:** Automatically localize all traffic signs in an input street scene image and classify each detected Region of Interest (ROI) into its corresponding traffic sign group.
- **Input:** A full street-view RGB image (resized via Letterbox to `640x640` for detection).
- **Output:** Bounding box coordinates `(x1, y1, x2, y2)`, detection confidence scores, and predicted traffic sign categories (`P`, `W`, `R`, `I`, `S`).

---

## Dataset
The dataset is constructed from Vietnamese street traffic sign imagery (including *Street Traffic Signs in Vietnam – COCO* and Roboflow annotations), evaluated across **3,855 validation/test images** containing **5,667 annotated sign instances**:

- **Traffic Sign Categories (QCVN 41:2019):**
  - `P` – Prohibition signs (*Biển báo cấm*)
  - `W` – Warning signs (*Biển báo nguy hiểm*)
  - `R` – Regulatory / Mandatory signs (*Biển hiệu lệnh*)
  - `I` – Instruction / Guide signs (*Biển chỉ dẫn*)
  - `S` – Supplementary signs (*Biển phụ*)

To address severe class imbalance during localization, all 5 classes are merged into a single class (`traffic_sign`) in **Stage 1**, while **Stage 2** performs 5-class classification on cropped ROIs.

---

## Methodology & Data Preprocessing

### Stage 1: Traffic Sign Localization (BT1)
- **Model Architecture:** `YOLOv8s` Anchor-Free (`11.1M` parameters, `28.4` GFLOPs), trained for `50` epochs at `imgsz=640`.
- **Training Configuration:**
  - Single-class formulation (`classes=[0]: traffic_sign`)
  - Disabled horizontal flip (`fliplr=0.0`) to preserve directional arrow semantics
  - Increased box regression loss weight (`box=8.5`) for tight boundary localization
- **Post-Processing Pipeline:**
  - **Confidence Thresholding:** $\tau_{\text{det}}^* = 0.4204$ (selected via 1,000-point grid search maximizing $F_1$-score)
  - **Agnostic NMS:** $\text{IoU} > 0.45$ (validated against 2,565 ground-truth co-occurring sign pairs where $\text{Max GT IoU} = 0.1412$)
  - **Geometric Filtering:** Aspect ratio $0.2 \le w/h \le 4.0$ and relative area $\text{Area}_{\text{ratio}} \le 0.45$
  - **ROI Padding:** `+8%` border expansion before resizing ROIs to `64x64` to preserve outer red/white sign rims

### Stage 2: Traffic Sign Classification (BT2)
- **Image Preprocessing:** ROI cropping with `+8%` padding, resizing to `64x64`, and normalization (`dl_norm_stats.json`).
- **Branch A – Feature Engineering + SVM:**
  - Handcrafted feature extraction (`features.py` & `feature_transformer.pkl`) combining shape/gradient descriptors (HOG) and color representations.
  - Classifier: Support Vector Classifier (`SVC`) tuned via `hyperparameter_tuning.py`.
- **Branch B – Deep Learning (Enhanced LeNet-5):**
  - Customized Convolutional Neural Network (`best_Enhanced_LeNet5.pth`) trained directly on `64x64` RGB sign ROIs.

---

## Evaluation Metrics & Experimental Results

### Stage 1: Detection Performance (YOLOv8s 1-Class)
Evaluated on **3,855 images (5,667 instances)**:

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Optimal Confidence ($\tau_{\text{det}}^*$)** | **0.4204** | Maximizes validation $F_1$-score |
| **Max $F_1$-Score** | **96.37%** | Balanced precision-recall operating point |
| **Precision / Recall** | **95.94% / 96.81%** | Evaluated at $\tau_{\text{det}}^* = 0.4204$, $\text{IoU}_{\text{NMS}} = 0.45$ |
| **mAP@50** | **98.39%** | Standard detection accuracy at $\text{IoU} = 0.50$ |
| **mAP@50-95** | **85.07%** | High localization tightness across $\text{IoU} \in [0.50, 0.95]$ |

### Stage 2: Classification Performance (SVM vs. Enhanced LeNet-5)
*(Update your exact Validation / Test accuracy numbers from `evaluate.py` below)*

| Model | Validation Accuracy | Test Accuracy | Macro F1-Score |
| :--- | :---: | :---: | :---: |
| **SVM (Handcrafted Features)** | `XX.XX%` | `XX.XX%` | `XX.XX%` |
| **Enhanced LeNet-5 (CNN)** | `XX.XX%` | `XX.XX%` | `XX.XX%` |

---

## Repository Structure

```text
├── models/                         # Saved classification weights and scalers
│   ├── best_Enhanced_LeNet5.pth    # Trained Enhanced LeNet-5 checkpoint
│   ├── dl_norm_stats.json          # Channel mean/std normalization statistics
│   └── feature_transformer.pkl     # Feature scaler/transformer for SVM
├── runs/                           # YOLOv8s training logs and best.pt weights
├── outputs/                        # EDA charts, confusion matrices, and error visuals
├── data_preprocessing.py           # Dataset preparation, ROI extraction, and augmentation
├── features.py                     # Feature extraction pipeline for SVM
├── hyperparameter_tuning.py        # Hyperparameter optimization script
├── ablation_study.py               # Ablation experiments across pipeline components
├── IoU.py                          # Ground-truth IoU analysis & NMS threshold sweep
├── evaluate.py                     # Classification evaluation metrics & confusion matrices
├── error_analysis.py               # Quantitative error breakdown
├── find_error_pics.py              # Visual export of misclassified samples
├── end_to_end.py                   # Full two-stage inference pipeline (BT1 + BT2)
├── inference.py                    # Single-image / batch inference script
├── app.py                          # Interactive web demo application
├── data.yaml                       # YOLO dataset configuration
└── requirements.txt                # Python dependencies
