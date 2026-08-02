# Handwritten Digit Recognition with Convolutional Neural Networks

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Evaluation-blueviolet?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

An end-to-end deep learning pipeline that trains a Convolutional Neural Network (CNN) to classify handwritten digits from the MNIST benchmark dataset. The project covers the full machine learning lifecycle — exploratory data analysis, preprocessing, baseline modeling, CNN architecture design, regularization, evaluation, and error analysis — and is structured to reflect production-ready engineering practices.

---

## Table of Contents

- [Business Problem](#business-problem)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Neural Network Architecture](#neural-network-architecture)
- [Evaluation Metrics](#evaluation-metrics)
- [Visualizations](#visualizations)
- [Results](#results)
- [Future Improvements](#future-improvements)
- [Technologies](#technologies)

---

## Business Problem

Automated handwritten digit recognition is a foundational task in computer vision with direct, high-value applications across industries:

| Industry | Use Case |
|---|---|
| **Postal & Logistics** | Sorting mail and packages by reading ZIP codes and address numerals on envelopes |
| **Banking & Finance** | Digitizing check amounts, account numbers, and routing numbers for fraud detection and processing |
| **Healthcare** | Extracting numeric values from handwritten prescriptions, lab forms, and patient records |
| **Document Processing** | Converting scanned paper documents into structured, machine-readable data (OCR pipelines) |
| **Retail & Inventory** | Reading handwritten order forms, invoices, and stock-count sheets at scale |

The ability to reliably classify digits is a core building block for optical character recognition (OCR) engines, intelligent document processing (IDP) platforms, and any computer vision system that must interpret human-written content. Even a marginal improvement in classification accuracy — from 98% to 99% — translates to thousands of fewer errors per million processed documents.

---

## Objectives

The primary deep learning goals of this project are to:

1. **Establish a baseline** by training a fully connected (dense) neural network and measuring its performance ceiling.
2. **Design and train a CNN** that exploits the spatial structure of image data using convolutional and pooling layers.
3. **Apply regularization techniques** (Dropout, Batch Normalization) to minimize overfitting and improve generalization.
4. **Evaluate model performance** rigorously with accuracy, precision, recall, F1 score, and a confusion matrix.
5. **Conduct error analysis** to understand which digit classes the model confuses most frequently and why.
6. **Produce publication-quality visualizations** suitable for a professional portfolio.

---

## Dataset

The project uses the **MNIST** (Modified National Institute of Standards and Technology) dataset, the most widely used benchmark in machine learning for image classification.

| Property | Detail |
|---|---|
| **Total Images** | 70,000 |
| **Training Set** | 60,000 images |
| **Test Set** | 10,000 images |
| **Image Dimensions** | 28 × 28 pixels |
| **Color Format** | Grayscale (single channel) |
| **Pixel Value Range** | 0 – 255 (normalized to 0.0 – 1.0) |
| **Target Classes** | 10 (digits 0 through 9) |
| **Class Distribution** | Approximately balanced (~10% per class) |
| **Source** | [`tensorflow.keras.datasets.mnist`](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist) |

The dataset was originally compiled by Yann LeCun, Corinna Cortes, and Christopher Burges from NIST's original datasets of handwritten digits. It has been a standard machine learning benchmark since 1998.

---

## Project Structure

```
MNIST-Postmarked/
│
├── data/                        # Raw and processed dataset artifacts
│   ├── raw/                     # Original MNIST arrays (downloaded on first run)
│   └── processed/               # Normalized, reshaped arrays ready for model input
│
├── models/                      # Serialized trained models
│   ├── baseline_dense.keras     # Fully connected baseline model
│   └── cnn_final.keras          # Best-performing CNN checkpoint
│
├── notebooks/                   # Ordered, narrative Jupyter notebooks
│   ├── 01_eda.ipynb             # Exploratory data analysis and dataset profiling
│   └── 02_modeling.ipynb        # Model training, evaluation, and error analysis
│
├── src/                         # Reusable Python modules
│   ├── data.py                  # Data loading, normalization, and reshaping utilities
│   ├── models.py                # Model architecture definitions (baseline + CNN)
│   ├── training.py              # Training loops, callbacks, and history logging
│   ├── plots.py                 # All visualization functions (figures, confusion matrix)
│   └── utils.py                 # Shared helpers (seeding, directory setup, formatting)
│
├── results/                     # Saved figures and evaluation outputs
│   ├── figures/                 # PNG plots exported from notebooks
│   └── metrics/                 # JSON files with final evaluation scores
│
├── README.md
└── LICENSE
```

**Folder descriptions:**

- **`data/`** — Stores dataset files so notebooks never re-download unnecessarily. Kept out of version control via `.gitignore` for large array files.
- **`models/`** — Contains serialized Keras model files in the native `.keras` format. Enables inference without retraining.
- **`notebooks/`** — The primary narrative layer of the project. `01_eda.ipynb` explores and visualizes the raw data; `02_modeling.ipynb` documents the full training and evaluation pipeline.
- **`src/`** — A lightweight Python package containing all reusable logic extracted from notebooks. Promotes clean, DRY code and makes the project testable and maintainable.
- **`results/`** — The artifact store for all output — plots, confusion matrices, and metric snapshots — so findings are reproducible and shareable without re-running training.

---

## Methodology

The project follows a structured, iterative machine learning workflow:

```
EDA
 │
 ▼
Preprocessing
 │
 ▼
Baseline Neural Network  ──▶  Establish performance floor
 │
 ▼
CNN Architecture  ──▶  Exploit spatial structure of image data
 │
 ▼
Regularization  ──▶  Dropout + Batch Normalization to reduce overfitting
 │
 ▼
Training  ──▶  Adam optimizer, categorical cross-entropy loss, callbacks
 │
 ▼
Evaluation  ──▶  Accuracy, precision, recall, F1, confusion matrix
 │
 ▼
Error Analysis  ──▶  Identify systematic misclassifications by class
 │
 ▼
Visualization  ──▶  Publication-quality plots and performance summaries
```

**Key decisions at each stage:**

- **EDA:** Verify class balance, inspect pixel intensity distributions, and visualize random samples to confirm data integrity before any modeling.
- **Preprocessing:** Normalize pixel values to `[0, 1]`, reshape arrays to `(N, 28, 28, 1)` for convolutional input, and one-hot encode labels.
- **Baseline:** A two-layer dense network provides a performance floor against which the CNN is directly compared.
- **CNN:** Progressive convolutional blocks with increasing filter depth capture low-level (edges, curves) and high-level (digit shapes) features hierarchically.
- **Regularization:** Dropout layers after dense blocks and Batch Normalization after convolutional layers stabilize training and reduce the gap between training and validation accuracy.
- **Training:** `ModelCheckpoint` saves the best validation-accuracy epoch; `EarlyStopping` prevents wasted computation; `ReduceLROnPlateau` adapts the learning rate dynamically.
- **Error Analysis:** A per-class breakdown and visual inspection of the most-confused samples reveals systematic failure modes (e.g., 4/9 confusion, 3/8 confusion).

---

## Neural Network Architecture

The final model is a sequential Convolutional Neural Network organized into three stages:

**1. Feature Extraction (Convolutional Blocks)**

Each block applies a 2D convolution that scans the image with a set of learned filters, detecting local patterns such as edges, curves, and corners. The ReLU activation introduces non-linearity, allowing the network to learn complex representations. Max Pooling halves the spatial dimensions at each stage, progressively increasing the receptive field while reducing computational cost.

```
Input (28×28×1)
    │
    ▼
Conv2D(32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
    │
    ▼
Conv2D(64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
    │
    ▼
Conv2D(128, 3×3) → BatchNorm → ReLU
```

**2. Classification Head (Dense Layers)**

The spatial feature maps are flattened into a 1D vector and passed through fully connected layers. Dropout randomly deactivates neurons during training, preventing co-adaptation and reducing overfitting.

```
Flatten
    │
    ▼
Dense(256) → ReLU → Dropout(0.5)
    │
    ▼
Dense(128) → ReLU → Dropout(0.3)
```

**3. Output Layer**

A Dense layer with 10 units and a Softmax activation produces a probability distribution over the 10 digit classes. The predicted class is the index of the highest probability.

```
Dense(10) → Softmax
    │
    ▼
Predicted Class (0–9)
```

**Training configuration:**

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss | Categorical Cross-Entropy |
| Batch Size | 128 |
| Max Epochs | 50 |
| Early Stopping Patience | 5 epochs |
| Validation Split | 10% of training set |

---

## Evaluation Metrics

Model performance is assessed using the full suite of classification metrics rather than accuracy alone, which can be misleading on imbalanced datasets.

**Accuracy**
The proportion of correctly classified samples out of all samples. A useful overall measure on a balanced dataset like MNIST, but insufficient on its own.

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

**Precision**
Of all samples the model predicted as class *k*, what fraction were actually class *k*? High precision means fewer false positives — the model does not over-trigger on a digit it is uncertain about.

$$\text{Precision}_k = \frac{TP_k}{TP_k + FP_k}$$

**Recall (Sensitivity)**
Of all samples that truly belong to class *k*, what fraction did the model correctly identify? High recall means fewer misses — critical in applications where failing to detect a digit has downstream consequences.

$$\text{Recall}_k = \frac{TP_k}{TP_k + FN_k}$$

**F1 Score**
The harmonic mean of precision and recall. Provides a single balanced score per class, and the macro-averaged F1 gives a fair aggregate across all 10 classes regardless of support.

$$F1_k = 2 \cdot \frac{\text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$$

**Confusion Matrix**
A 10×10 grid where row *i* represents the true class and column *j* represents the predicted class. Off-diagonal cells reveal systematic misclassification patterns — for example, whether the model frequently confuses digit 4 with digit 9, which share similar structural features.

---

## Visualizations

The following figures are produced and saved to `results/figures/`:

| Figure | Description |
|---|---|
| `sample_grid.png` | 5×10 grid showing two random samples per digit class from the training set |
| `pixel_intensity_dist.png` | Histogram of pixel value distributions before and after normalization |
| `class_distribution.png` | Bar chart of training and test set class frequencies confirming balance |
| `training_history_accuracy.png` | Line plot of training vs. validation accuracy over epochs with early-stopping marker |
| `training_history_loss.png` | Line plot of training vs. validation loss over epochs |
| `baseline_vs_cnn.png` | Side-by-side bar comparison of baseline dense model vs. CNN on all metrics |
| `confusion_matrix.png` | Normalized 10×10 confusion matrix heatmap with per-class color intensity |
| `misclassified_samples.png` | Grid of the 25 most-confidently misclassified test images with true and predicted labels |
| `per_class_f1.png` | Horizontal bar chart of per-class F1 score ranked from lowest to highest |
| `feature_maps.png` | Activation maps from the first convolutional layer for a selected test image, visualizing what features each filter detects |

---

## Results

> **Note:** Model training is in progress. Results will be updated upon completion.

| Metric | Baseline (Dense) | CNN |
|---|---|---|
| Test Accuracy | — | — |
| Macro Precision | — | — |
| Macro Recall | — | — |
| Macro F1 Score | — | — |
| Training Time | — | — |

**Per-class F1 Score (CNN):**

| Digit | F1 Score |
|---|---|
| 0 | — |
| 1 | — |
| 2 | — |
| 3 | — |
| 4 | — |
| 5 | — |
| 6 | — |
| 7 | — |
| 8 | — |
| 9 | — |

---

## Future Improvements

The following enhancements are scoped and prioritized for subsequent iterations:

1. **Data Augmentation** — Apply random rotations, shifts, and zoom via `ImageDataGenerator` or `tf.keras.layers.RandomRotation` to artificially expand the training set and improve robustness to handwriting variation.
2. **Learning Rate Scheduling** — Replace `ReduceLROnPlateau` with a cosine annealing or warm-restart schedule for smoother convergence behavior.
3. **Deeper Architectures** — Experiment with residual connections (ResNet-style skip connections) to enable training of deeper networks without gradient degradation.
4. **Hyperparameter Optimization** — Conduct a systematic search over filter sizes, layer depths, dropout rates, and batch sizes using Keras Tuner or Optuna.
5. **Transfer Learning** — Adapt a pre-trained model (e.g., MobileNetV2) by upsampling MNIST images to the required input resolution and fine-tuning the classification head.
6. **Ensemble Methods** — Train multiple CNN variants with different seeds and architectures, then combine predictions via majority voting or probability averaging to reduce variance.
7. **Quantization & Model Compression** — Apply post-training quantization to reduce model size and inference latency, enabling deployment on edge or mobile devices.
8. **Grad-CAM Explainability** — Implement Gradient-weighted Class Activation Mapping to produce heatmaps showing which pixels drove each classification decision, improving model interpretability.
9. **REST API Deployment** — Wrap the trained model in a FastAPI service with a `/predict` endpoint accepting base64-encoded images, containerized with Docker.
10. **Interactive Demo** — Build a Gradio or Streamlit web interface that allows users to draw a digit on a canvas and receive a real-time classification with confidence scores.

---

## Technologies

| Technology | Role |
|---|---|
| **Python 3.10+** | Core programming language |
| **TensorFlow 2.x / Keras** | Neural network definition, training, and serialization |
| **NumPy** | Array manipulation, normalization, and numerical operations |
| **Matplotlib** | All static visualizations and figure export |
| **scikit-learn** | Classification report, confusion matrix, and metric computation |
| **Jupyter Notebook** | Interactive, narrative development environment |

---

## About This Project

This repository demonstrates the ability to take a computer vision problem from raw data to a trained, evaluated, and documented deep learning model. The project reflects skills directly relevant to data analyst and junior data scientist roles:

- **End-to-end ownership** of a machine learning pipeline from EDA through deployment-ready artifacts
- **Software engineering discipline** — modular `src/` package, clean notebook organization, reproducible results
- **Scientific communication** — thorough metric interpretation, error analysis, and publication-quality visualization
- **Deep learning fundamentals** — CNN architecture design, regularization, optimizer selection, and training callbacks
- **Business context awareness** — connecting model performance to real-world document processing and OCR applications

> Built as part of a data analytics and machine learning portfolio.
> Feedback and suggestions are welcome via [GitHub Issues](../../issues).

