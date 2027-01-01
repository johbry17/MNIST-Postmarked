# MNIST — Postmarked

**Handwritten digit recognition with convolutional neural networks**

A regularized CNN trained on 70,000 handwritten images achieves 99.48% test accuracy — 52 errors in 10,000 test digits — with per-class F1 scores that span less than half a percentage point from worst to best.

---

## Links

| | |
|---|---|
| **[Published Report](https://johbry17.github.io/MNIST-Postmarked/)** | Single-page Quarto publication — the place to start |
| [EDA Notebook](https://johbry17.github.io/MNIST-Postmarked/01_eda.html) | Rendered exploratory data analysis |
| [Modeling Notebook](https://johbry17.github.io/MNIST-Postmarked/02_modeling.html) | Rendered training, evaluation, and error analysis |
| [GitHub Repository](https://github.com/johbry17/MNIST-Postmarked) | Source code, notebooks, and saved models |

---

## Overview

MNIST has been a machine learning benchmark since 1998, when Yann LeCun and colleagues used it to demonstrate the first practical convolutional neural network. The dataset is small and well-understood — which makes it ideal for isolating the contribution of specific architectural choices without confounding variables.

This project works through the full pipeline: exploratory data analysis, preprocessing decisions, a fully connected baseline, a regularized CNN, complete evaluation, and error analysis. The EDA doesn't just describe the data — it makes a testable prediction about which digit pairs the model will confuse most. The confusion matrix then confirms or contradicts that prediction.

The CNN (three convolutional blocks, batch normalization, dropout, L2 regularization) achieves 99.48% test accuracy, correctly classifying 9,948 of 10,000 held-out digits. The per-class F1 range from 99.22% (digit 7, lowest) to 99.69% (digit 4, highest) reflects a model with no systematic failure mode — the remaining 52 errors are distributed across the natural ambiguity in the handwriting samples themselves.

The interesting finding from the error analysis: the EDA predicted 5 ↔ 6 and 1 ↔ 7 as dominant confusion pairs. The model confirmed 4 ↔ 9, but the actual largest off-diagonal cells were 5 → 3 (5 errors) and 9 → 7 (5 errors). The curved upper arc shared between 5 and 3 proved more confusing than the loop structure separating 5 from 6 — a small but genuine divergence between structural prediction and learned behavior worth documenting.

This project is part of the [Machine Learning Trilogy](https://informedwanderer.com) alongside *Ames Appraised* (regression) and *Titanic: A Matter of Class* (classification).

---

## Gallery

**Suggested figures from the project:**

1. **`results/figures/sample_grid.png`**
   *Sample handwriting from each digit class.*
   Shows the within-class variation — different writers, stroke styles, and orientations — that motivates the CNN's spatial inductive bias over a dense baseline.

2. **`results/figures/average_digit.png`**
   *Average pixel intensity per digit class.*
   The prototypes reveal which digit pairs share structural features (3/8, 4/9), grounding the EDA's confusion-pair prediction before any model is trained.

3. **`results/figures/confusion_matrix.png`**
   *Row-normalized confusion matrix on 10,000 test images.*
   The diagonal is nearly pure; the off-diagonal structure confirms and partially surprises the EDA prediction.

4. **`results/figures/cnn_history.png`**
   *Training and validation accuracy/loss over 19 epochs.*
   The narrow train/validation gap throughout confirms effective regularization.

5. **`results/figures/feature_maps.png`**
   *First convolutional layer activation maps for a test image.*
   Each of the 32 filters has learned to detect a different local pattern — edge orientations, stroke thicknesses, contrast transitions.

---

## References

- **MNIST Dataset:** [tensorflow.keras.datasets.mnist](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist) — Yann LeCun, Corinna Cortes, Christopher Burges
- **Foundational paper:** LeCun et al. (1998), *Gradient-Based Learning Applied to Document Recognition*, Proceedings of the IEEE. [IEEE](https://ieeexplore.ieee.org/document/726791)
- **TensorFlow / Keras:** [tensorflow.org](https://www.tensorflow.org/)
- **scikit-learn:** [scikit-learn.org](https://scikit-learn.org/)
