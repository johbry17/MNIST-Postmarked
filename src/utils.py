"""
utils.py — General-purpose helpers for reproducibility, serialization, and reporting.

All functions are stateless, architecture-independent, and free of assumptions
about any specific model or dataset. They form the supporting infrastructure
used by the notebooks and the other src modules.
"""

from __future__ import annotations

import io
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_random_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow for reproducibility.

    Sets seeds at four levels so that weight initialization, data shuffling,
    and dropout masks are fully deterministic across runs with the same seed.

    .. note::
        GPU operations may remain non-deterministic unless
        ``tf.config.experimental.enable_op_determinism()`` is also called.
        That API is available from TensorFlow 2.9 onward and may reduce
        GPU throughput.

    Parameters
    ----------
    seed : int, optional
        The integer seed to use for all random number generators.
        Defaults to 42.

    Examples
    --------
    >>> set_random_seed(0)
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    # Import TensorFlow lazily so this module stays importable without it
    import tensorflow as tf
    tf.random.set_seed(seed)


# ---------------------------------------------------------------------------
# History serialization
# ---------------------------------------------------------------------------


def save_history(history_dict: dict[str, list[float]], path: str | Path) -> Path:
    """Serialize a training history dictionary to a JSON file.

    Accepts the ``.history`` attribute of a ``keras.callbacks.History``
    object (a plain ``dict`` mapping metric names to per-epoch value lists),
    not the ``History`` object itself. This keeps the function decoupled from
    Keras internals.

    Parameters
    ----------
    history_dict : dict mapping str to list of float
        Per-epoch metric values, e.g. ``{"loss": [...], "val_loss": [...]}``.
    path : str or Path
        Destination JSON file path. The parent directory is created if absent.

    Returns
    -------
    Path
        Resolved absolute path of the written file.

    Examples
    --------
    >>> history = model.fit(...)
    >>> save_history(history.history, "results/metrics/history.json")
    """
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    serializable_history = {
        key: [float(value) for value in values]
        for key, values in history_dict.items()
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(serializable_history, f, indent=2)
    return path


def load_history(path: str | Path) -> dict[str, list[float]]:
    """Deserialize a training history dictionary from a JSON file.

    Parameters
    ----------
    path : str or Path
        Path to a JSON file previously written by :func:`save_history`.

    Returns
    -------
    dict mapping str to list of float
        Per-epoch metric values keyed by metric name.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.

    Examples
    --------
    >>> history_dict = load_history("results/metrics/history.json")
    >>> history_dict["val_accuracy"][-1]   # best validation accuracy
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"History file not found: '{path}'.")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Prediction serialization
# ---------------------------------------------------------------------------


def save_predictions(
    predicted_classes: np.ndarray,
    probabilities: np.ndarray,
    true_labels: np.ndarray,
    path: str | Path,
) -> Path:
    """Save per-sample predictions, true labels, and class probabilities to CSV.

    Produces a tidy DataFrame with one row per sample and columns:
    ``true_label``, ``predicted_class``, ``correct``, and one
    ``prob_class_{k}`` column for every class in the probability matrix.

    Parameters
    ----------
    predicted_classes : ndarray of shape (N,)
        Predicted integer class index for each sample.
    probabilities : ndarray of shape (N, num_classes)
        Full softmax probability distribution from :func:`training.predict_images`.
    true_labels : ndarray of shape (N,) or (N, num_classes)
        Ground-truth labels as integers or one-hot vectors.
    path : str or Path
        Destination CSV file path. Parent directory is created if absent.

    Returns
    -------
    Path
        Resolved absolute path of the written CSV file.

    Examples
    --------
    >>> classes, probs = predict_images(model, x_test)
    >>> save_predictions(classes, probs, y_test_int, "results/metrics/predictions.csv")
    """
    # Decode one-hot labels if needed
    true_int = np.argmax(true_labels, axis=1) if true_labels.ndim == 2 else true_labels

    num_classes = probabilities.shape[1]
    prob_cols = {f"prob_class_{k}": probabilities[:, k] for k in range(num_classes)}

    df = pd.DataFrame(
        {
            "true_label": true_int,
            "predicted_class": predicted_classes,
            "correct": (predicted_classes == true_int).astype(int),
            **prob_cols,
        }
    )
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute a comprehensive set of classification metrics.

    Accepts integer or one-hot encoded arrays for both arguments and decodes
    them automatically. Returns a structured dict containing scalar aggregate
    metrics, a per-class breakdown, and the confusion matrix as a nested list
    so the result is directly JSON-serializable.

    Parameters
    ----------
    y_true : ndarray of shape (N,) or (N, num_classes)
        Ground-truth labels as integers or one-hot vectors.
    y_pred : ndarray of shape (N,) or (N, num_classes)
        Predicted labels as integers or one-hot vectors.
    class_names : list of str or None, optional
        Human-readable class labels used in the per-class report. If
        ``None``, classes are represented as ``"0"``, ``"1"``, etc.

    Returns
    -------
    dict with the following keys
        ``"accuracy"`` : float
        ``"macro_precision"`` : float
        ``"macro_recall"`` : float
        ``"macro_f1"`` : float
        ``"weighted_f1"`` : float
        ``"per_class"`` : dict mapping class name to precision/recall/f1/support
        ``"confusion_matrix"`` : list of list of int (num_classes × num_classes)

    Examples
    --------
    >>> metrics = classification_metrics(y_test, predicted_classes,
    ...                                  class_names=[str(i) for i in range(10)])
    >>> print(f"Macro F1: {metrics['macro_f1']:.4f}")
    """
    true_int = np.argmax(y_true, axis=1) if np.asarray(y_true).ndim == 2 else y_true
    pred_int = np.argmax(y_pred, axis=1) if np.asarray(y_pred).ndim == 2 else y_pred

    num_classes = len(np.unique(true_int))
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    report: dict[str, Any] = classification_report(
        true_int, pred_int, target_names=class_names, output_dict=True
    )
    # Extract per-class rows only (classification_report also returns aggregate rows)
    per_class = {name: report[name] for name in class_names if name in report}

    return {
        "accuracy": float(accuracy_score(true_int, pred_int)),
        "macro_precision": float(precision_score(true_int, pred_int, average="macro")),
        "macro_recall": float(recall_score(true_int, pred_int, average="macro")),
        "macro_f1": float(f1_score(true_int, pred_int, average="macro")),
        "weighted_f1": float(f1_score(true_int, pred_int, average="weighted")),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(true_int, pred_int).tolist(),
    }


# ---------------------------------------------------------------------------
# Model summary
# ---------------------------------------------------------------------------


def print_model_summary(model: Any, save_path: str | Path | None = None) -> str:
    """Capture and print a Keras model summary, optionally saving it to a file.

    Captures the output of ``model.summary()`` via a string buffer so it can
    be stored persistently without relying on stdout redirection.

    Parameters
    ----------
    model : keras.Model
        Any compiled or uncompiled Keras model.
    save_path : str, Path, or None, optional
        If provided, writes the summary text to this plain-text file.
        The parent directory is created if absent. Defaults to ``None``.

    Returns
    -------
    str
        The full summary text as a single string.

    Examples
    --------
    >>> summary = print_model_summary(model, "results/model_summary.txt")
    >>> print(summary)
    """
    buffer = io.StringIO()
    model.summary(print_fn=lambda line: buffer.write(line + "\n"))
    summary_text = buffer.getvalue()
    print(summary_text)

    if save_path is not None:
        save_path = Path(save_path).resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(summary_text, encoding="utf-8")

    return summary_text


# ---------------------------------------------------------------------------
# Consolidated results export
# ---------------------------------------------------------------------------


def export_training_results(
    metrics: dict[str, Any],
    history_dict: dict[str, list[float]],
    path: str | Path,
) -> Path:
    """Export evaluation metrics and training history to a single JSON file.

    Combines the test-set metrics from :func:`classification_metrics`, the
    per-epoch history dict, a timestamp, and a summary of the final-epoch
    training values into one file that fully documents a training run.

    Parameters
    ----------
    metrics : dict
        Output of :func:`classification_metrics`.
    history_dict : dict mapping str to list of float
        The ``.history`` dict from a ``keras.callbacks.History`` object.
    path : str or Path
        Destination JSON file. Parent directory is created if absent.

    Returns
    -------
    Path
        Resolved absolute path of the written file.

    Examples
    --------
    >>> export_training_results(
    ...     metrics=classification_metrics(y_true, y_pred),
    ...     history_dict=history.history,
    ...     path="results/metrics/run_results.json",
    ... )
    """
    final_epoch = {k: v[-1] for k, v in history_dict.items()}
    epochs_trained = max(len(v) for v in history_dict.values())

    payload = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "epochs_trained": epochs_trained,
        "final_epoch_metrics": final_epoch,
        "test_metrics": metrics,
        "history": history_dict,
    }

    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    return path


def _json_default(obj: Any) -> Any:
    """Coerce numpy scalar types to native Python types for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable.")


# ---------------------------------------------------------------------------
# DataFrame I/O
# ---------------------------------------------------------------------------


def save_dataframe(df: pd.DataFrame, path: str | Path, **kwargs: Any) -> Path:
    """Write a DataFrame to a CSV file.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame to serialize.
    path : str or Path
        Destination file path. The parent directory is created if absent.
    **kwargs
        Additional keyword arguments forwarded to ``DataFrame.to_csv``
        (e.g. ``sep``, ``float_format``, ``encoding``).

    Returns
    -------
    Path
        Resolved absolute path of the written file.

    Examples
    --------
    >>> save_dataframe(results_df, "results/metrics/results.csv",
    ...                float_format="%.4f")
    """
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, **kwargs)
    return path


def load_dataframe(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV file into a DataFrame.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file previously written by :func:`save_dataframe`.
    **kwargs
        Additional keyword arguments forwarded to ``pandas.read_csv``
        (e.g. ``dtype``, ``parse_dates``, ``usecols``).

    Returns
    -------
    pandas.DataFrame

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.

    Examples
    --------
    >>> df = load_dataframe("results/metrics/predictions.csv")
    >>> df[df["correct"] == 0]   # filter misclassified samples
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: '{path}'.")
    return pd.read_csv(path, **kwargs)
