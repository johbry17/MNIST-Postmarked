"""
training.py — Model training, evaluation, prediction, and persistence utilities.

Typical workflow:

    callbacks = create_callbacks("models/cnn_best.keras")
    history   = train_model(model, x_train, y_train, x_val, y_val,
                            callbacks=callbacks)
    metrics   = evaluate_model(model, x_test, y_test)
    classes, probs = predict_images(model, x_test)
    save_model(model, "models/cnn_final.keras")
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

NDArray = np.ndarray


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


def create_callbacks(
    checkpoint_path: str | Path,
    monitor: str = "val_accuracy",
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 3,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 1,
) -> list[keras.callbacks.Callback]:
    """Build a standard set of training callbacks.

    Creates three callbacks that together manage training duration, model
    persistence, and adaptive learning rate:

    - **EarlyStopping** — halts training when the monitored metric stops
      improving and restores the best weights seen during training.
    - **ModelCheckpoint** — saves the model to *checkpoint_path* whenever
      the monitored metric improves. Only the best checkpoint is kept.
    - **ReduceLROnPlateau** — reduces the learning rate by *reduce_lr_factor*
      when the monitored metric plateaus, enabling finer convergence.

    Parameters
    ----------
    checkpoint_path : str or Path
        File path for the ``ModelCheckpoint`` callback. The parent directory
        is created automatically if it does not exist. Use the ``.keras``
        extension to save in the native Keras format.
    monitor : str, optional
        Metric to watch across all three callbacks. Defaults to
        ``"val_accuracy"``.
    early_stopping_patience : int, optional
        Number of epochs with no improvement before training is stopped.
        Defaults to 5.
    reduce_lr_patience : int, optional
        Number of epochs with no improvement before the learning rate is
        reduced. Should be less than *early_stopping_patience*. Defaults to 3.
    reduce_lr_factor : float, optional
        Factor by which the learning rate is multiplied on a plateau.
        Defaults to 0.5.
    min_lr : float, optional
        Lower bound on the learning rate. Defaults to ``1e-6``.
    verbose : int, optional
        Verbosity level passed to each callback. ``1`` logs triggered
        events; ``0`` is silent. Defaults to 1.

    Returns
    -------
    list of keras.callbacks.Callback
        ``[EarlyStopping, ModelCheckpoint, ReduceLROnPlateau]`` in that order.

    Examples
    --------
    >>> callbacks = create_callbacks("models/best.keras", monitor="val_loss")
    >>> history = model.fit(..., callbacks=callbacks)
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    early_stopping = keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=early_stopping_patience,
        restore_best_weights=True,
        verbose=verbose,
    )
    checkpoint = keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor=monitor,
        save_best_only=True,
        verbose=verbose,
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor=monitor,
        factor=reduce_lr_factor,
        patience=reduce_lr_patience,
        min_lr=min_lr,
        verbose=verbose,
    )
    return [early_stopping, checkpoint, reduce_lr]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_model(
    model: keras.Model,
    x_train: NDArray,
    y_train: NDArray,
    x_val: NDArray,
    y_val: NDArray,
    epochs: int = 50,
    batch_size: int = 128,
    callbacks: list[keras.callbacks.Callback] | None = None,
    verbose: int = 1,
) -> keras.callbacks.History:
    """Train a compiled Keras model and return the History object.

    Wraps ``model.fit`` with explicit validation data so training and
    validation curves are recorded at every epoch. The returned ``History``
    object is the primary input to the plotting utilities in ``plots.py``.

    Parameters
    ----------
    model : keras.Model
        A compiled Keras model (output of any ``build_*`` factory in
        ``models.py``).
    x_train : ndarray of shape (N, ...)
        Training feature array.
    y_train : ndarray of shape (N, num_classes)
        One-hot encoded training labels.
    x_val : ndarray of shape (M, ...)
        Validation feature array.
    y_val : ndarray of shape (M, num_classes)
        One-hot encoded validation labels.
    epochs : int, optional
        Maximum number of training epochs. Actual training may stop earlier
        if an ``EarlyStopping`` callback is provided. Defaults to 50.
    batch_size : int, optional
        Number of samples per gradient update. Defaults to 128.
    callbacks : list of keras.callbacks.Callback or None, optional
        Callbacks passed directly to ``model.fit``. Use ``create_callbacks``
        to construct a standard set. If ``None``, no callbacks are used.
    verbose : int, optional
        Keras verbosity level (0 = silent, 1 = progress bar, 2 = one line
        per epoch). Defaults to 1.

    Returns
    -------
    keras.callbacks.History
        History object whose ``.history`` dict contains per-epoch values
        for all metrics recorded during training (e.g. ``"accuracy"``,
        ``"val_accuracy"``, ``"loss"``, ``"val_loss"``).

    Examples
    --------
    >>> callbacks = create_callbacks("models/best.keras")
    >>> history = train_model(model, x_train, y_train, x_val, y_val,
    ...                       epochs=50, callbacks=callbacks)
    >>> history.history.keys()
    dict_keys(['loss', 'accuracy', 'val_loss', 'val_accuracy', 'learning_rate'])
    """
    return model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=verbose,
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_model(
    model: keras.Model,
    x_test: NDArray,
    y_test: NDArray,
    batch_size: int = 128,
    verbose: int = 0,
) -> dict[str, float]:
    """Evaluate a trained model on the test set and return a metrics dict.

    Calls ``model.evaluate`` and maps each metric name from
    ``model.metrics_names`` to its corresponding scalar value. This is more
    ergonomic than indexing into a raw list when multiple metrics are
    present.

    Parameters
    ----------
    model : keras.Model
        A trained, compiled Keras model.
    x_test : ndarray of shape (N, ...)
        Test feature array.
    y_test : ndarray of shape (N, num_classes)
        One-hot encoded test labels.
    batch_size : int, optional
        Batch size used during evaluation. Defaults to 128.
    verbose : int, optional
        Keras verbosity during evaluation. Defaults to 0 (silent).

    Returns
    -------
    dict mapping str to float
        Keys are the model's metric names (e.g. ``"loss"``, ``"accuracy"``);
        values are the corresponding scalar results on the test set.

    Examples
    --------
    >>> metrics = evaluate_model(model, x_test, y_test)
    >>> print(f"Test accuracy: {metrics['accuracy']:.4f}")
    """
    values = model.evaluate(x_test, y_test, batch_size=batch_size, verbose=verbose)
    # model.evaluate returns a scalar when there is one metric, otherwise a list
    if not isinstance(values, (list, tuple)):
        values = [values]
    return dict(zip(model.metrics_names, values))


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def predict_images(
    model: keras.Model,
    images: NDArray,
    batch_size: int = 128,
) -> tuple[NDArray, NDArray]:
    """Run inference and return predicted classes and class probabilities.

    Parameters
    ----------
    model : keras.Model
        A trained Keras model whose output layer uses ``softmax`` activation.
    images : ndarray of shape (N, ...)
        Preprocessed input images. Must match the input shape the model
        was trained on.
    batch_size : int, optional
        Number of samples per inference batch. Defaults to 128.

    Returns
    -------
    predicted_classes : ndarray of shape (N,), dtype int
        Argmax of the softmax output — the single most probable class label
        for each image.
    probabilities : ndarray of shape (N, num_classes), dtype float32
        Full softmax probability distribution over all classes for each image.
        Use these for confidence thresholding or ensemble averaging.

    Examples
    --------
    >>> classes, probs = predict_images(model, x_test)
    >>> print(f"Predicted: {classes[0]}, confidence: {probs[0].max():.2%}")
    """
    probabilities = model.predict(images, batch_size=batch_size, verbose=0)
    predicted_classes = np.argmax(probabilities, axis=1)
    return predicted_classes, probabilities


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_model(model: keras.Model, path: str | Path) -> Path:
    """Serialize a trained model to disk in the native Keras format.

    Saves the full model — architecture, weights, and compile configuration —
    to a single ``.keras`` file. The parent directory is created if it does
    not already exist.

    Parameters
    ----------
    model : keras.Model
        The trained model to persist.
    path : str or Path
        Destination file path. Use the ``.keras`` extension (recommended
        over the legacy ``.h5`` format for TensorFlow 2.12+).

    Returns
    -------
    Path
        Resolved absolute path of the saved file.

    Examples
    --------
    >>> saved_at = save_model(model, "models/cnn_final.keras")
    >>> print(f"Model saved to {saved_at}")
    """
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    return path


def load_saved_model(path: str | Path) -> keras.Model:
    """Load a previously saved Keras model from disk.

    Reconstructs the model from a ``.keras`` (or legacy ``.h5``) file,
    restoring the architecture, weights, and compile state so the model
    is immediately ready for evaluation, prediction, or continued training.

    Parameters
    ----------
    path : str or Path
        Path to the saved model file produced by ``save_model`` or
        ``ModelCheckpoint``.

    Returns
    -------
    keras.Model
        Fully restored, compiled Keras model.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.

    Examples
    --------
    >>> model = load_saved_model("models/cnn_final.keras")
    >>> metrics = evaluate_model(model, x_test, y_test)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No saved model found at '{path}'.")
    return keras.models.load_model(str(path))
