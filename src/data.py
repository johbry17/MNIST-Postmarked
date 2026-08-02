"""
data.py — MNIST data loading, preprocessing, and visualization utilities.

All functions are stateless and composable. A typical pipeline:

    (x_train, y_train), (x_test, y_test) = load_mnist()
    x_train, x_test = normalize_images(x_train), normalize_images(x_test)
    x_train, x_test = reshape_images(x_train), reshape_images(x_test)
    y_train, y_test = one_hot_encode_labels(y_train), one_hot_encode_labels(y_test)
    x_train, y_train, x_val, y_val = create_validation_split(x_train, y_train)
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

NDArray = np.ndarray


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_mnist() -> tuple[tuple[NDArray, NDArray], tuple[NDArray, NDArray]]:
    """Load the MNIST dataset via Keras and return raw arrays.

    Downloads the dataset on first call and caches it locally at
    ``~/.keras/datasets/mnist.npz``. Subsequent calls use the cache.

    Returns
    -------
    (x_train, y_train), (x_test, y_test)
        x_train : ndarray of shape (60000, 28, 28), dtype uint8
            Raw pixel values in [0, 255] for 60 000 training images.
        y_train : ndarray of shape (60000,), dtype uint8
            Integer class labels in [0, 9] for training images.
        x_test : ndarray of shape (10000, 28, 28), dtype uint8
            Raw pixel values for 10 000 test images.
        y_test : ndarray of shape (10000,), dtype uint8
            Integer class labels for test images.

    Examples
    --------
    >>> (x_train, y_train), (x_test, y_test) = load_mnist()
    >>> x_train.shape
    (60000, 28, 28)
    """
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    return (x_train, y_train), (x_test, y_test)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def normalize_images(images: NDArray) -> NDArray:
    """Scale pixel values from [0, 255] to [0.0, 1.0].

    Converts the array to ``float32`` before dividing to avoid integer
    truncation. The operation is performed out-of-place and does not
    modify the input array.

    Parameters
    ----------
    images : ndarray
        Array of pixel values with any shape, dtype uint8 or numeric.

    Returns
    -------
    ndarray
        Float32 array of the same shape with values in [0.0, 1.0].

    Examples
    --------
    >>> x_norm = normalize_images(x_train)
    >>> x_norm.dtype
    dtype('float32')
    >>> x_norm.max()
    1.0
    """
    return images.astype("float32") / 255.0


def reshape_images(images: NDArray) -> NDArray:
    """Add a channel dimension to grayscale image arrays.

    Reshapes ``(N, H, W)`` arrays to ``(N, H, W, 1)`` so they are
    compatible with Keras ``Conv2D`` layers, which expect 4-D input of
    shape ``(batch, height, width, channels)``.

    Parameters
    ----------
    images : ndarray of shape (N, H, W)
        Batch of 2-D grayscale images.

    Returns
    -------
    ndarray of shape (N, H, W, 1)
        Same data with an explicit single channel dimension appended.

    Raises
    ------
    ValueError
        If ``images`` does not have exactly 3 dimensions.

    Examples
    --------
    >>> x_reshaped = reshape_images(x_train)
    >>> x_reshaped.shape
    (60000, 28, 28, 1)
    """
    if images.ndim != 3:
        raise ValueError(
            f"Expected a 3-D array (N, H, W), got shape {images.shape}."
        )
    return images[..., np.newaxis]


def one_hot_encode_labels(
    labels: NDArray,
    num_classes: int = 10,
) -> NDArray:
    """Convert integer class labels to one-hot encoded vectors.

    Wraps ``tf.keras.utils.to_categorical`` with an explicit ``num_classes``
    argument to prevent silent shape mismatches when a batch does not
    contain all classes.

    Parameters
    ----------
    labels : ndarray of shape (N,)
        Integer class labels in [0, ``num_classes`` - 1].
    num_classes : int, optional
        Total number of classes. Defaults to 10 for MNIST.

    Returns
    -------
    ndarray of shape (N, num_classes), dtype float32
        Binary matrix where row *i* has a 1 at position ``labels[i]``
        and 0 elsewhere.

    Examples
    --------
    >>> y_train_ohe = one_hot_encode_labels(y_train)
    >>> y_train_ohe.shape
    (60000, 10)
    >>> y_train_ohe[0]          # e.g. label 5
    array([0., 0., 0., 0., 0., 1., 0., 0., 0., 0.], dtype=float32)
    """
    return to_categorical(labels, num_classes=num_classes)


def create_validation_split(
    x: NDArray,
    y: NDArray,
    val_size: float = 0.1,
    random_state: int = 42,
    stratify: bool = True,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Split a training set into training and validation subsets.

    Uses ``sklearn.model_selection.train_test_split`` with optional
    stratification so each split retains the original class distribution.

    When ``y`` is one-hot encoded, stratification is applied on the
    decoded integer labels and the returned ``y_train`` / ``y_val`` arrays
    remain one-hot encoded.

    Parameters
    ----------
    x : ndarray of shape (N, ...)
        Feature array (images).
    y : ndarray of shape (N,) or (N, num_classes)
        Labels as integers or one-hot vectors.
    val_size : float, optional
        Fraction of ``x`` to reserve for validation. Defaults to 0.10.
    random_state : int, optional
        Seed for reproducible splits. Defaults to 42.
    stratify : bool, optional
        If ``True`` (default), preserve class proportions in each split.

    Returns
    -------
    x_train, y_train, x_val, y_val : tuple of ndarray
        Four arrays with shapes ``(N*(1-val_size), ...)``,
        ``(N*val_size, ...)``.

    Raises
    ------
    ValueError
        If ``val_size`` is not in the open interval (0.0, 1.0).

    Examples
    --------
    >>> x_tr, y_tr, x_val, y_val = create_validation_split(x_train, y_train)
    >>> x_tr.shape[0], x_val.shape[0]
    (54000, 6000)
    """
    if not (0.0 < val_size < 1.0):
        raise ValueError(f"val_size must be in (0, 1), got {val_size}.")

    # Decode one-hot to integers for stratification if needed
    is_one_hot = y.ndim == 2
    stratify_labels = np.argmax(y, axis=1) if is_one_hot else y

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=val_size,
        random_state=random_state,
        stratify=stratify_labels if stratify else None,
    )
    return x_train, y_train, x_val, y_val


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def display_sample_images(
    images: NDArray,
    labels: NDArray,
    num_classes: int = 10,
    samples_per_class: int = 5,
    figsize: tuple[int, int] | None = None,
    title: str = "MNIST — Sample Images by Class",
    save_path: str | None = None,
) -> plt.Figure:
    """Display a grid of sample images organized by class label.

    Selects ``samples_per_class`` random examples from each digit class
    and arranges them in a ``num_classes × samples_per_class`` grid.
    Works with both raw (H, W) and channel-last (H, W, 1) image arrays,
    and with both integer and one-hot encoded label arrays.

    Parameters
    ----------
    images : ndarray of shape (N, H, W) or (N, H, W, 1)
        Batch of grayscale images. Pixel values may be in [0, 255] or
        [0.0, 1.0]; Matplotlib handles both automatically.
    labels : ndarray of shape (N,) or (N, num_classes)
        Class labels as integers or one-hot vectors.
    num_classes : int, optional
        Number of digit classes to display. Defaults to 10.
    samples_per_class : int, optional
        Number of examples to show per class. Defaults to 5.
    figsize : tuple of (int, int), optional
        Figure size in inches ``(width, height)``. If ``None``, computed
        automatically as ``(samples_per_class * 2, num_classes * 2)``.
    title : str, optional
        Figure-level title rendered above the grid.
    save_path : str or None, optional
        If provided, saves the figure to this path before returning.
        Supports any format recognized by Matplotlib (e.g. ``".png"``).

    Returns
    -------
    matplotlib.figure.Figure
        The completed figure object for further customization or display.

    Examples
    --------
    >>> fig = display_sample_images(x_train, y_train)
    >>> fig.savefig("results/figures/sample_grid.png", dpi=150)
    """
    # Decode one-hot labels to integers if needed
    int_labels = np.argmax(labels, axis=1) if labels.ndim == 2 else labels

    # Remove channel dimension for display
    display_images = images[..., 0] if images.ndim == 4 else images

    if figsize is None:
        figsize = (samples_per_class * 2, num_classes * 2)

    fig, axes = plt.subplots(num_classes, samples_per_class, figsize=figsize)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    rng = np.random.default_rng(seed=0)

    for digit in range(num_classes):
        class_indices = np.where(int_labels == digit)[0]
        chosen = rng.choice(
            class_indices,
            size=min(samples_per_class, len(class_indices)),
            replace=False,
        )
        for col, idx in enumerate(chosen):
            ax = axes[digit, col]
            ax.imshow(display_images[idx], cmap="gray", interpolation="nearest")
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(str(digit), fontsize=11, rotation=0, labelpad=16)

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
