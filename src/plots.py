"""
plots.py — Publication-quality visualization library for image classification projects.

Every public function:
- returns ``(Figure, Axes)`` for single-panel plots or ``(Figure, ndarray of Axes)``
  for multi-panel plots
- accepts an optional ``ax`` / ``axes`` parameter to embed into an existing figure
- accepts an optional ``save_path`` that writes the figure to disk if provided

Private helpers keep shared logic (label decoding, figure creation, saving) in
one place so the public functions stay concise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

NDArray = np.ndarray

# Applied via rc_context so global rcParams are never mutated
_STYLE: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
}


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _decode_labels(labels: NDArray) -> NDArray:
    """Return integer labels, decoding one-hot vectors when ndim == 2."""
    arr = np.asarray(labels)
    return np.argmax(arr, axis=1) if arr.ndim == 2 else arr


def _to_display(images: NDArray) -> NDArray:
    """Strip the trailing channel dimension from (N, H, W, 1) arrays."""
    return images[..., 0] if images.ndim == 4 else images


def _get_fig_ax(
    ax: Axes | None,
    figsize: tuple[float, float],
) -> tuple[Figure, Axes]:
    """Return (fig, ax), creating a new figure only when ax is None."""
    if ax is None:
        fig, new_ax = plt.subplots(figsize=figsize)
        return fig, new_ax
    return ax.get_figure(), ax  # type: ignore[return-value]


def _save_fig(fig: Figure, save_path: str | Path | None, dpi: int = 150) -> None:
    """Write the figure to disk at save_path when it is not None."""
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")


def _grid_dims(n: int) -> tuple[int, int]:
    """Return (nrows, ncols) for the most square grid that fits n cells."""
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    return nrows, ncols


# ---------------------------------------------------------------------------
# 1. Class distribution
# ---------------------------------------------------------------------------


def plot_class_distribution(
    labels: NDArray,
    class_names: list[str] | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (10, 4),
    title: str = "Class Distribution",
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot a bar chart of sample counts per class.

    Parameters
    ----------
    labels : ndarray of shape (N,) or (N, num_classes)
        Integer class labels or one-hot encoded vectors.
    class_names : list of str or None, optional
        Tick labels for the x-axis. If ``None``, integer class indices are used.
    ax : Axes or None, optional
        Existing Axes to draw into. A new figure is created when ``None``.
    figsize : tuple of float, optional
        Figure size in inches ``(width, height)``. Defaults to ``(10, 4)``.
    title : str, optional
        Plot title. Defaults to ``"Class Distribution"``.
    save_path : str, Path, or None, optional
        If provided, the figure is saved to this path at 150 dpi.

    Returns
    -------
    fig : Figure
    ax : Axes

    Examples
    --------
    >>> fig, ax = plot_class_distribution(y_train, save_path="results/figures/class_dist.png")
    """
    with plt.rc_context(_STYLE):
        int_labels = _decode_labels(labels)
        classes, counts = np.unique(int_labels, return_counts=True)

        if class_names is None:
            class_names = [str(c) for c in classes]

        colors = plt.cm.tab10(np.linspace(0, 0.9, len(classes)))  # type: ignore[attr-defined]

        fig, ax = _get_fig_ax(ax, figsize)
        bars = ax.bar(class_names, counts, color=colors, edgecolor="white", linewidth=0.8)

        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + counts.max() * 0.01,
                f"{count:,}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_xlabel("Digit Class")
        ax.set_ylabel("Sample Count")
        ax.set_title(title, fontweight="bold", pad=12)
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{int(x):,}")
        )
        ax.axhline(counts.mean(), color="gray", linewidth=0.8, linestyle="--", label="Mean")
        ax.legend(fontsize=9)

        fig.tight_layout()
        _save_fig(fig, save_path)
        return fig, ax


# ---------------------------------------------------------------------------
# 2. Sample images grid
# ---------------------------------------------------------------------------


def plot_sample_images(
    images: NDArray,
    labels: NDArray,
    num_classes: int = 10,
    samples_per_class: int = 5,
    figsize: tuple[float, float] | None = None,
    title: str = "Sample Images by Class",
    save_path: str | Path | None = None,
) -> tuple[Figure, NDArray]:
    """Display a grid of sample images organised by class.

    Rows correspond to classes; columns are randomly selected samples.
    Row labels show the integer class index on the left margin.

    Parameters
    ----------
    images : ndarray of shape (N, H, W) or (N, H, W, 1)
        Grayscale images. Pixel values may be in ``[0, 255]`` or ``[0, 1]``.
    labels : ndarray of shape (N,) or (N, num_classes)
        Class labels as integers or one-hot vectors.
    num_classes : int, optional
        Number of digit classes to include. Defaults to 10.
    samples_per_class : int, optional
        Columns per row. Defaults to 5.
    figsize : tuple of float or None, optional
        Figure size. Computed automatically when ``None``.
    title : str, optional
        Figure-level suptitle.
    save_path : str, Path, or None, optional
        Save destination.

    Returns
    -------
    fig : Figure
    axes : ndarray of Axes, shape (num_classes, samples_per_class)

    Examples
    --------
    >>> fig, axes = plot_sample_images(x_train, y_train,
    ...                                save_path="results/figures/samples.png")
    """
    with plt.rc_context(_STYLE):
        int_labels = _decode_labels(labels)
        display = _to_display(images)

        if figsize is None:
            figsize = (samples_per_class * 1.8, num_classes * 1.8)

        fig, axes = plt.subplots(
            num_classes, samples_per_class, figsize=figsize, squeeze=False
        )
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)

        rng = np.random.default_rng(seed=0)

        for digit in range(num_classes):
            indices = np.where(int_labels == digit)[0]
            chosen = rng.choice(
                indices,
                size=min(samples_per_class, len(indices)),
                replace=False,
            )
            for col, idx in enumerate(chosen):
                ax = axes[digit, col]
                ax.imshow(display[idx], cmap="gray", interpolation="nearest")
                ax.axis("off")
            axes[digit, 0].set_ylabel(
                str(digit), fontsize=11, rotation=0, labelpad=16, va="center"
            )

        fig.tight_layout()
        _save_fig(fig, save_path)
        return fig, axes


# ---------------------------------------------------------------------------
# 3. Training history
# ---------------------------------------------------------------------------


def plot_training_history(
    history_dict: dict[str, list[float]],
    metrics: list[str] | None = None,
    figsize: tuple[float, float] | None = None,
    title: str = "Training History",
    save_path: str | Path | None = None,
) -> tuple[Figure, NDArray]:
    """Plot training and validation curves for one or more metrics.

    Automatically pairs each base metric (e.g. ``"accuracy"``) with its
    validation counterpart (``"val_accuracy"``) when both are present in
    *history_dict*. A vertical dashed line marks the epoch with the best
    validation value for each metric.

    Parameters
    ----------
    history_dict : dict mapping str to list of float
        The ``.history`` attribute of a ``keras.callbacks.History`` object.
    metrics : list of str or None, optional
        Base metric names to plot (e.g. ``["accuracy", "loss"]``). When
        ``None``, all metrics that do not start with ``"val_"`` are used.
    figsize : tuple of float or None, optional
        Figure size. Computed automatically when ``None``.
    title : str, optional
        Figure-level suptitle.
    save_path : str, Path, or None, optional
        Save destination.

    Returns
    -------
    fig : Figure
    axes : ndarray of Axes, shape (1, n_metrics)

    Examples
    --------
    >>> fig, axes = plot_training_history(history.history,
    ...                                   save_path="results/figures/history.png")
    """
    with plt.rc_context(_STYLE):
        if metrics is None:
            metrics = [k for k in history_dict if not k.startswith("val_")]

        n = len(metrics)
        if figsize is None:
            figsize = (n * 5.5, 4)

        fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)
        fig.suptitle(title, fontsize=13, fontweight="bold")

        epochs = np.arange(1, len(next(iter(history_dict.values()))) + 1)

        for col, metric in enumerate(metrics):
            ax = axes[0, col]
            train_vals = history_dict.get(metric, [])
            val_vals = history_dict.get(f"val_{metric}", [])

            if train_vals:
                ax.plot(epochs, train_vals, label="Train", linewidth=2, color="#2196F3")
            if val_vals:
                ax.plot(
                    epochs,
                    val_vals,
                    label="Validation",
                    linewidth=2,
                    linestyle="--",
                    color="#FF9800",
                )
                # Mark best validation epoch
                fn = np.argmax if "acc" in metric else np.argmin
                best_epoch = int(fn(val_vals)) + 1
                ax.axvline(
                    best_epoch,
                    color="gray",
                    linewidth=0.8,
                    linestyle=":",
                    label=f"Best (epoch {best_epoch})",
                )

            ax.set_xlabel("Epoch")
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.set_title(metric.replace("_", " ").title(), fontweight="bold")
            ax.legend(fontsize=9)
            ax.set_xlim(1, len(epochs))

        fig.tight_layout()
        _save_fig(fig, save_path)
        return fig, axes


# ---------------------------------------------------------------------------
# 4. Confusion matrix
# ---------------------------------------------------------------------------


def plot_confusion_matrix(
    y_true: NDArray,
    y_pred: NDArray,
    class_names: list[str] | None = None,
    normalize: bool = True,
    cmap: str = "Blues",
    ax: Axes | None = None,
    figsize: tuple[float, float] = (9, 7),
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot a labelled confusion matrix heatmap.

    Parameters
    ----------
    y_true : ndarray of shape (N,) or (N, num_classes)
        Ground-truth labels.
    y_pred : ndarray of shape (N,) or (N, num_classes)
        Predicted labels.
    class_names : list of str or None, optional
        Tick labels for both axes. Defaults to string integers.
    normalize : bool, optional
        When ``True`` (default), each row is divided by its true-class total
        so cells show recall per class as a proportion in ``[0, 1]``.
    cmap : str, optional
        Matplotlib colormap name. Defaults to ``"Blues"``.
    ax : Axes or None, optional
        Existing Axes to draw into.
    figsize : tuple of float, optional
        Defaults to ``(9, 7)``.
    title : str, optional
        Plot title.
    save_path : str, Path, or None, optional
        Save destination.

    Returns
    -------
    fig : Figure
    ax : Axes

    Examples
    --------
    >>> fig, ax = plot_confusion_matrix(y_test, predicted_classes,
    ...                                 save_path="results/figures/confusion_matrix.png")
    """
    with plt.rc_context(_STYLE):
        true_int = _decode_labels(y_true)
        pred_int = _decode_labels(y_pred)

        cm = sk_confusion_matrix(true_int, pred_int)
        if normalize:
            cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        num_classes = cm.shape[0]
        if class_names is None:
            class_names = [str(i) for i in range(num_classes)]

        fig, ax = _get_fig_ax(ax, figsize)
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fmt = ".2f" if normalize else "d"
        thresh = cm.max() / 2.0
        for i in range(num_classes):
            for j in range(num_classes):
                ax.text(
                    j,
                    i,
                    format(cm[i, j], fmt),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if cm[i, j] > thresh else "black",
                )

        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title, fontweight="bold", pad=12)

        # Restore spines removed by _STYLE for the heatmap border
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)
            spine.set_color("lightgray")

        fig.tight_layout()
        _save_fig(fig, save_path)
        return fig, ax


# ---------------------------------------------------------------------------
# 5. Misclassified images
# ---------------------------------------------------------------------------


def plot_misclassified_images(
    images: NDArray,
    true_labels: NDArray,
    pred_labels: NDArray,
    probabilities: NDArray,
    n: int = 25,
    figsize: tuple[float, float] | None = None,
    title: str = "Most Confidently Misclassified Images",
    save_path: str | Path | None = None,
) -> tuple[Figure, NDArray]:
    """Display the most confidently wrong predictions in a grid.

    Samples are sorted by descending confidence so the model's most
    egregious errors appear first. Each cell is titled
    ``True: X | Pred: Y (confidence%)``.

    Parameters
    ----------
    images : ndarray of shape (N, H, W) or (N, H, W, 1)
        Full test-set image array.
    true_labels : ndarray of shape (N,) or (N, num_classes)
        Ground-truth labels.
    pred_labels : ndarray of shape (N,)
        Predicted integer class labels from ``predict_images``.
    probabilities : ndarray of shape (N, num_classes)
        Full softmax probability distributions.
    n : int, optional
        Number of images to display. Defaults to 25.
    figsize : tuple of float or None, optional
        Figure size. Computed automatically when ``None``.
    title : str, optional
        Figure-level suptitle.
    save_path : str, Path, or None, optional
        Save destination.

    Returns
    -------
    fig : Figure
    axes : ndarray of Axes

    Examples
    --------
    >>> fig, axes = plot_misclassified_images(x_test, y_test, classes, probs,
    ...                                       save_path="results/figures/errors.png")
    """
    with plt.rc_context(_STYLE):
        true_int = _decode_labels(true_labels)
        pred_int = np.asarray(pred_labels)
        display = _to_display(images)

        wrong_mask = pred_int != true_int
        wrong_indices = np.where(wrong_mask)[0]
        confidences = probabilities[wrong_indices, pred_int[wrong_indices]]
        # Highest confidence wrong predictions first
        order = np.argsort(confidences)[::-1]
        selected = wrong_indices[order[:n]]

        nrows, ncols = _grid_dims(len(selected))
        if figsize is None:
            figsize = (ncols * 2.2, nrows * 2.4)

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)

        for idx, sample_idx in enumerate(selected):
            row, col = divmod(idx, ncols)
            ax = axes[row, col]
            conf = probabilities[sample_idx, pred_int[sample_idx]]
            ax.imshow(display[sample_idx], cmap="gray", interpolation="nearest")
            ax.set_title(
                f"True: {true_int[sample_idx]}  Pred: {pred_int[sample_idx]}\n{conf:.1%}",
                fontsize=8,
                color="#D32F2F",
            )
            ax.axis("off")

        # Hide unused cells
        for idx in range(len(selected), nrows * ncols):
            row, col = divmod(idx, ncols)
            axes[row, col].axis("off")

        fig.tight_layout()
        _save_fig(fig, save_path)
        return fig, axes


# ---------------------------------------------------------------------------
# 6. Feature maps
# ---------------------------------------------------------------------------


def plot_feature_maps(
    model: Any,
    image: NDArray,
    layer_name: str | None = None,
    max_filters: int = 32,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> tuple[Figure, NDArray]:
    """Visualise the activation maps of a convolutional layer for one image.

    Builds a single-sample intermediate Keras model that outputs the
    specified layer's activations, then plots each filter channel as a
    heatmap. When *layer_name* is ``None``, the first ``Conv2D`` layer in
    the model is used automatically.

    Parameters
    ----------
    model : keras.Model
        A trained model with at least one ``Conv2D`` layer.
    image : ndarray of shape (H, W), (H, W, 1), or (1, H, W, 1)
        A single input image. A batch dimension is added if absent.
    layer_name : str or None, optional
        Name of the ``Conv2D`` layer to visualise. Uses the first Conv2D
        layer when ``None``.
    max_filters : int, optional
        Maximum number of filter maps to display. Defaults to 32.
    figsize : tuple of float or None, optional
        Figure size. Computed automatically when ``None``.
    title : str or None, optional
        Figure-level suptitle. Auto-generated when ``None``.
    save_path : str, Path, or None, optional
        Save destination.

    Returns
    -------
    fig : Figure
    axes : ndarray of Axes

    Raises
    ------
    ValueError
        If *layer_name* is ``None`` and no ``Conv2D`` layer is found.

    Examples
    --------
    >>> fig, axes = plot_feature_maps(model, x_test[0],
    ...                               save_path="results/figures/feature_maps.png")
    """
    import tensorflow as tf  # lazy import keeps module usable without TF

    if layer_name is None:
        layer_name = next(
            (
                layer.name
                for layer in model.layers
                if isinstance(layer, tf.keras.layers.Conv2D)
            ),
            None,
        )
        if layer_name is None:
            raise ValueError("No Conv2D layer found in the model.")

    # Add batch dimension if not already present
    img = np.asarray(image)
    if img.ndim == 2:
        img = img[np.newaxis, ..., np.newaxis]
    elif img.ndim == 3:
        img = img[np.newaxis, ...]

    intermediate = tf.keras.Model(
        inputs=model.input,
        outputs=model.get_layer(layer_name).output,
    )
    # shape: (1, H, W, num_filters)
    feature_maps = intermediate.predict(img, verbose=0)[0]

    num_filters = min(feature_maps.shape[-1], max_filters)
    nrows, ncols = _grid_dims(num_filters)

    if figsize is None:
        figsize = (ncols * 1.8, nrows * 1.8)
    if title is None:
        title = f"Feature Maps — Layer: {layer_name} ({num_filters} filters)"

    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        fig.suptitle(title, fontsize=12, fontweight="bold", y=1.01)

        for idx in range(nrows * ncols):
            row, col = divmod(idx, ncols)
            ax = axes[row, col]
            if idx < num_filters:
                ax.imshow(feature_maps[..., idx], cmap="viridis", interpolation="nearest")
            ax.axis("off")

        fig.tight_layout()
        _save_fig(fig, save_path)
        return fig, axes


# ---------------------------------------------------------------------------
# 7. Prediction examples
# ---------------------------------------------------------------------------


def plot_prediction_examples(
    images: NDArray,
    true_labels: NDArray,
    pred_labels: NDArray,
    probabilities: NDArray,
    n: int = 20,
    figsize: tuple[float, float] | None = None,
    title: str = "Prediction Examples",
    save_path: str | Path | None = None,
) -> tuple[Figure, NDArray]:
    """Display a random grid of predictions with confidence annotations.

    Each cell shows the image and a two-line title:
    ``True: X | Pred: Y`` followed by the predicted class probability.
    Correct predictions are annotated in green; incorrect ones in red.

    Parameters
    ----------
    images : ndarray of shape (N, H, W) or (N, H, W, 1)
        Test-set images.
    true_labels : ndarray of shape (N,) or (N, num_classes)
        Ground-truth labels.
    pred_labels : ndarray of shape (N,)
        Predicted integer class labels.
    probabilities : ndarray of shape (N, num_classes)
        Softmax probability distributions.
    n : int, optional
        Number of samples to show. Defaults to 20.
    figsize : tuple of float or None, optional
        Figure size. Computed automatically when ``None``.
    title : str, optional
        Figure-level suptitle.
    save_path : str, Path, or None, optional
        Save destination.

    Returns
    -------
    fig : Figure
    axes : ndarray of Axes

    Examples
    --------
    >>> fig, axes = plot_prediction_examples(x_test, y_test, classes, probs,
    ...                                      save_path="results/figures/predictions.png")
    """
    with plt.rc_context(_STYLE):
        true_int = _decode_labels(true_labels)
        pred_int = np.asarray(pred_labels)
        display = _to_display(images)

        rng = np.random.default_rng(seed=1)
        indices = rng.choice(len(images), size=min(n, len(images)), replace=False)

        nrows, ncols = _grid_dims(len(indices))
        if figsize is None:
            figsize = (ncols * 2.0, nrows * 2.4)

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)

        for pos, idx in enumerate(indices):
            row, col = divmod(pos, ncols)
            ax = axes[row, col]
            correct = true_int[idx] == pred_int[idx]
            conf = probabilities[idx, pred_int[idx]]
            color = "#388E3C" if correct else "#D32F2F"  # green / red

            ax.imshow(display[idx], cmap="gray", interpolation="nearest")
            ax.set_title(
                f"T: {true_int[idx]}  P: {pred_int[idx]}\n{conf:.1%}",
                fontsize=8,
                color=color,
                fontweight="bold",
            )
            ax.axis("off")

        for pos in range(len(indices), nrows * ncols):
            row, col = divmod(pos, ncols)
            axes[row, col].axis("off")

        fig.tight_layout()
        _save_fig(fig, save_path)
        return fig, axes


# ---------------------------------------------------------------------------
# 8. Average digit
# ---------------------------------------------------------------------------


def plot_average_digit(
    images: NDArray,
    labels: NDArray,
    num_classes: int = 10,
    figsize: tuple[float, float] = (12, 3),
    title: str = "Average Pixel Intensity per Class",
    save_path: str | Path | None = None,
) -> tuple[Figure, NDArray]:
    """Display the mean image for each digit class.

    Averaging across all training samples of a class reveals the canonical
    shape the model learns to associate with each digit and highlights
    structural overlap between visually similar classes (e.g. 3 and 8).

    Parameters
    ----------
    images : ndarray of shape (N, H, W) or (N, H, W, 1)
        Image array with pixel values in ``[0, 1]`` (normalized).
    labels : ndarray of shape (N,) or (N, num_classes)
        Class labels.
    num_classes : int, optional
        Number of digit classes. Defaults to 10.
    figsize : tuple of float, optional
        Defaults to ``(12, 3)``.
    title : str, optional
        Figure-level suptitle.
    save_path : str, Path, or None, optional
        Save destination.

    Returns
    -------
    fig : Figure
    axes : ndarray of Axes, shape (1, num_classes)

    Examples
    --------
    >>> fig, axes = plot_average_digit(x_train, y_train,
    ...                                save_path="results/figures/avg_digit.png")
    """
    with plt.rc_context(_STYLE):
        int_labels = _decode_labels(labels)
        display = _to_display(images)

        fig, axes = plt.subplots(1, num_classes, figsize=figsize, squeeze=False)
        fig.suptitle(title, fontsize=13, fontweight="bold")

        for digit in range(num_classes):
            ax = axes[0, digit]
            mask = int_labels == digit
            avg = display[mask].mean(axis=0)
            ax.imshow(avg, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
            ax.set_title(str(digit), fontsize=11)
            ax.axis("off")

        fig.tight_layout()
        _save_fig(fig, save_path)
        return fig, axes


# ---------------------------------------------------------------------------
# 9. Pixel distribution
# ---------------------------------------------------------------------------


def plot_pixel_distribution(
    images: NDArray,
    ax: Axes | None = None,
    bins: int = 50,
    figsize: tuple[float, float] = (8, 4),
    title: str = "Pixel Intensity Distribution",
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot a histogram of pixel intensity values across all images.

    Call twice — once with raw ``uint8`` images and once with normalized
    ``float32`` images — to visually verify the normalization step.

    Parameters
    ----------
    images : ndarray of any shape
        Image array. The entire array is flattened before histogramming.
    ax : Axes or None, optional
        Existing Axes to draw into.
    bins : int, optional
        Number of histogram bins. Defaults to 50.
    figsize : tuple of float, optional
        Defaults to ``(8, 4)``.
    title : str, optional
        Plot title.
    save_path : str, Path, or None, optional
        Save destination.

    Returns
    -------
    fig : Figure
    ax : Axes

    Examples
    --------
    >>> fig, ax = plot_pixel_distribution(x_train, title="Raw pixel values")
    >>> fig, ax = plot_pixel_distribution(x_train_norm, title="Normalised [0, 1]",
    ...                                   save_path="results/figures/pixel_dist.png")
    """
    with plt.rc_context(_STYLE):
        fig, ax = _get_fig_ax(ax, figsize)

        flat = np.asarray(images).ravel()
        ax.hist(flat, bins=bins, color="#1565C0", alpha=0.85, edgecolor="none")

        ax.set_xlabel("Pixel Value")
        ax.set_ylabel("Frequency")
        ax.set_title(title, fontweight="bold", pad=12)
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{int(x):,}")
        )
        ax.axvline(flat.mean(), color="#FF6F00", linewidth=1.5, linestyle="--",
                   label=f"Mean = {flat.mean():.3f}")
        ax.axvline(float(np.median(flat)), color="#7B1FA2", linewidth=1.5,
                   linestyle=":", label=f"Median = {float(np.median(flat)):.3f}")
        ax.legend(fontsize=9)

        fig.tight_layout()
        _save_fig(fig, save_path)
        return fig, ax
