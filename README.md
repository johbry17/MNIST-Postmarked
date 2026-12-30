# MNIST — Postmarked
## Handwritten Digit Recognition with Convolutional Neural Networks

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Evaluation-blueviolet?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A convolutional neural network trained on 70,000 handwritten digit images. The regularized CNN achieves **99.48% test accuracy** (macro F1: 99.48%) with per-class F1 scores that span a range of less than half a percentage point from worst to best — meaning no single digit is a systematic failure mode. 52 errors in 10,000 test images.

**[Published report](https://johbry17.github.io/MNIST-Postmarked/)** · [EDA notebook](https://johbry17.github.io/MNIST-Postmarked/01_eda.html) · [Modeling notebook](https://johbry17.github.io/MNIST-Postmarked/02_modeling.html)

One of three projects in the [Machine Learning Trilogy](https://informedwanderer.com) portfolio.

---

## Table of Contents

- [Results](#results)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Data](#data)
- [Reproduce](#reproduce)
- [Technologies](#technologies)

---

## Results

| Metric | Baseline (Dense) | CNN |
|---|---|---|
| Test Accuracy | 98.3% | **99.48%** |
| Macro Precision | — | 99.49% |
| Macro Recall | — | 99.47% |
| Macro F1 Score | — | **99.48%** |
| Epochs trained | 30 | 19 (early stopping) |

**Per-class F1 (CNN):**

| Digit | F1 | Digit | F1 |
|---|---|---|---|
| 0 | 99.59% | 5 | 99.33% |
| 1 | 99.60% | 6 | 99.48% |
| 2 | 99.61% | **7** | **99.22%** (lowest) |
| 3 | 99.56% | 8 | 99.43% |
| **4** | **99.69%** (highest) | 9 | 99.26% |

The model's most common confusion: 5 → 3 and 9 → 7 (5 errors each). The EDA predicted 5 ↔ 6 and 1 ↔ 7 as dominant confusable pairs; 4 ↔ 9 held as predicted, while 5 → 3 was the surprise.

---

## Project Structure

```
MNIST-Postmarked/
│
├── notebooks/                   # Narrative Jupyter notebooks
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   └── 02_modeling.ipynb        # Training, evaluation, error analysis
│
├── src/                         # Reusable Python modules
│   ├── data.py                  # Data loading, normalization, preprocessing
│   ├── models.py                # Model architecture factories (dense + CNN)
│   ├── training.py              # Training loops, callbacks, evaluation
│   ├── plots.py                 # Visualization library
│   └── utils.py                 # Reproducibility, serialization, metrics
│
├── models/                      # Saved Keras models
│   ├── baseline_best.keras
│   └── cnn_final.keras
│
├── results/
│   ├── figures/                 # Saved figures (PNG)
│   └── metrics/                 # Training histories and evaluation JSON
│
├── docs/                        # Published HTML output (GitHub Pages)
│   ├── index.html               # Quarto report
│   ├── 01_eda.html              # Rendered EDA notebook
│   └── 02_modeling.html         # Rendered modeling notebook
│
├── css/                         # Observatory visual theme (Quarto)
├── templates/observatory/       # nbconvert HTML theme
├── scripts/
│   ├── site.js                  # Footer copyright year helper
│   └── convert_notebooks.py     # nbconvert post-render script
│
├── _quarto.yml
├── index.qmd                    # Single-page Quarto publication
└── README.md
```

---

## Methodology

The project follows a structured workflow:

1. **EDA** — verify class balance, inspect pixel distributions, visualize samples, analyze within-class variance, identify confusable pairs
2. **Preprocessing** — normalize to `[0, 1]`, reshape to `(N, 28, 28, 1)`, one-hot encode labels, stratified 90/10 train/validation split
3. **Baseline** — fully connected network (512 → 256 → 128) establishes a performance floor (~98.3% accuracy)
4. **CNN** — three convolutional blocks (32 → 64 → 128 filters) with Batch Normalization, Dropout, and L2 regularization; two-layer dense head
5. **Training** — Adam optimizer, EarlyStopping (patience=5) with weight restoration, ReduceLROnPlateau (patience=3), ModelCheckpoint
6. **Evaluation** — test set used exactly once; full classification report, confusion matrix, error analysis, feature map visualization

Random seed fixed at 42 across Python, NumPy, and TensorFlow.

---

## Data

**Source:** [`tensorflow.keras.datasets.mnist`](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist)

The MNIST dataset (70,000 28×28 grayscale images) is downloaded on first run to `~/.keras/datasets/mnist.npz` and cached automatically. No data files are stored in this repository.

The dataset was originally assembled by Yann LeCun, Corinna Cortes, and Christopher Burges from NIST handwriting samples collected from Census Bureau employees (training) and high-school students (test).

---

## Reproduce

```bash
git clone https://github.com/johbry17/MNIST-Postmarked.git
cd MNIST-Postmarked
pip install tensorflow numpy pandas matplotlib scikit-learn
```

Then run the notebooks in order from the `notebooks/` directory:

1. `01_eda.ipynb` — downloads data, runs EDA
2. `02_modeling.ipynb` — trains models (saves to `models/`), generates figures

To re-render the Quarto publication (requires [Quarto](https://quarto.org)):

```bash
quarto render index.qmd
```

This renders `docs/index.html` and automatically converts both notebooks to `docs/01_eda.html` and `docs/02_modeling.html` via the post-render script.

**Note:** Model training (~19 epochs on CPU) takes several minutes. Pre-trained models are saved in `models/` so the evaluation sections of `02_modeling.ipynb` can be run by loading the saved models without retraining.

**Limitations:** MNIST is a controlled benchmark. Performance on real-world OCR tasks — arbitrary orientations, mixed character sets, non-uniform backgrounds — will differ.

---

## Technologies

| Technology | Role |
|---|---|
| **Python 3.10+** | Core language |
| **TensorFlow 2.x / Keras** | Model definition, training, serialization |
| **NumPy** | Array operations |
| **Matplotlib** | Visualization |
| **scikit-learn** | Metrics, confusion matrix, train/test splitting |
| **Quarto** | Single-page HTML publication |
| **nbconvert** | Standalone notebook HTML |
| **Jupyter Notebook** | Narrative development environment |

---

## License

Original written content, documentation, and visualizations: [CC BY 4.0](LICENSE.md).  
Source code: [MIT License](LICENSE-CODE.md).  
Third-party data subject to their respective licenses.

## Author

Bryan C. Johns, January 2027  
[bryan.johns@informedwanderer.com](mailto:bryan.johns@informedwanderer.com) | [LinkedIn](https://www.linkedin.com/in/b-johns/) | [GitHub](https://github.com/johbry17) | [Portfolio](https://informedwanderer.com)
