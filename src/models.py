"""
models.py — Compiled Keras model factories for MNIST digit classification.

Three architectures are provided in order of complexity:

    build_dense_model()       — Fully connected baseline (no convolutions)
    build_simple_cnn()        — Two convolutional blocks, no regularization
    build_regularized_cnn()   — Three convolutional blocks with Batch
                                Normalization, Dropout, and L2 weight decay

Every public function returns a *compiled* ``tf.keras.Model`` ready for
``model.fit()``. All share the same optimizer (Adam), loss function
(categorical cross-entropy), and metric (accuracy), configured via the
private ``_compile`` helper to avoid repetition.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _compile(
    model: keras.Model,
    learning_rate: float,
) -> keras.Model:
    """Compile *model* in-place with Adam, cross-entropy loss, and accuracy.

    Extracted so all three public factories share identical compilation
    settings without duplicating the ``model.compile`` call.

    Parameters
    ----------
    model : keras.Model
        An uncompiled Keras model.
    learning_rate : float
        Initial learning rate passed to ``tf.keras.optimizers.Adam``.

    Returns
    -------
    keras.Model
        The same model object, now compiled.
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------


def build_dense_model(
    input_shape: tuple[int, ...] = (28, 28, 1),
    hidden_units: tuple[int, ...] = (512, 256, 128),
    dropout_rate: float = 0.3,
    num_classes: int = 10,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a fully connected (dense) baseline model.

    Serves as a performance floor against which the CNN architectures are
    compared. The input is flattened from its spatial representation into a
    1-D vector; no spatial structure is exploited.

    Architecture
    ------------
    Flatten → [Dense(u, relu) → Dropout] × len(hidden_units) → Dense(10, softmax)

    Parameters
    ----------
    input_shape : tuple of int, optional
        Shape of a single input sample, excluding the batch dimension.
        Defaults to ``(28, 28, 1)`` for MNIST.
    hidden_units : tuple of int, optional
        Number of units in each hidden ``Dense`` layer. Adding or removing
        elements changes the network depth. Defaults to ``(512, 256, 128)``.
    dropout_rate : float, optional
        Fraction of units to randomly drop after each hidden layer.
        Applied uniformly across all hidden layers. Defaults to 0.3.
    num_classes : int, optional
        Number of output classes. Defaults to 10 for MNIST digits.
    learning_rate : float, optional
        Initial Adam learning rate. Defaults to ``1e-3``.

    Returns
    -------
    keras.Model
        Compiled Keras model.

    Examples
    --------
    >>> model = build_dense_model()
    >>> model.summary()
    >>> history = model.fit(x_train, y_train, epochs=20)
    """
    model = keras.Sequential(name="dense_baseline")
    model.add(keras.Input(shape=input_shape))
    model.add(layers.Flatten())

    for units in hidden_units:
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.Dropout(dropout_rate))

    model.add(layers.Dense(num_classes, activation="softmax"))

    return _compile(model, learning_rate)


def build_simple_cnn(
    input_shape: tuple[int, ...] = (28, 28, 1),
    filters: tuple[int, ...] = (32, 64),
    kernel_size: tuple[int, int] = (3, 3),
    pool_size: tuple[int, int] = (2, 2),
    dense_units: int = 128,
    num_classes: int = 10,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a simple CNN without explicit regularization.

    Two convolutional blocks extract hierarchical spatial features before a
    dense classification head. Intended as an intermediate step between the
    dense baseline and the regularized CNN, isolating the contribution of
    the convolutional layers.

    Architecture
    ------------
    [Conv2D(f, relu) → MaxPool] × len(filters) → Flatten → Dense(dense_units, relu) → Dense(10, softmax)

    Parameters
    ----------
    input_shape : tuple of int, optional
        Shape of a single input sample. Defaults to ``(28, 28, 1)``.
    filters : tuple of int, optional
        Number of filters for each ``Conv2D`` block. The length of this
        tuple determines the number of convolutional blocks. Defaults to
        ``(32, 64)``.
    kernel_size : tuple of int, optional
        Height and width of each convolutional kernel. Defaults to ``(3, 3)``.
    pool_size : tuple of int, optional
        Spatial downsampling factor for each ``MaxPooling2D`` layer.
        Defaults to ``(2, 2)``.
    dense_units : int, optional
        Units in the single hidden ``Dense`` layer. Defaults to 128.
    num_classes : int, optional
        Number of output classes. Defaults to 10.
    learning_rate : float, optional
        Initial Adam learning rate. Defaults to ``1e-3``.

    Returns
    -------
    keras.Model
        Compiled Keras model.

    Examples
    --------
    >>> model = build_simple_cnn(filters=(32, 64), dense_units=128)
    >>> history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=15)
    """
    model = keras.Sequential(name="simple_cnn")
    model.add(keras.Input(shape=input_shape))

    for f in filters:
        model.add(layers.Conv2D(f, kernel_size, activation="relu", padding="same"))
        model.add(layers.MaxPooling2D(pool_size=pool_size))

    model.add(layers.Flatten())
    model.add(layers.Dense(dense_units, activation="relu"))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return _compile(model, learning_rate)


def build_regularized_cnn(
    input_shape: tuple[int, ...] = (28, 28, 1),
    filters: tuple[int, ...] = (32, 64, 128),
    kernel_size: tuple[int, int] = (3, 3),
    pool_size: tuple[int, int] = (2, 2),
    dense_units: tuple[int, ...] = (256, 128),
    conv_dropout: float = 0.25,
    dense_dropout: float = 0.5,
    l2_factor: float = 1e-4,
    num_classes: int = 10,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a regularized CNN with Batch Normalization and Dropout.

    Three convolutional blocks progressively increase filter depth while
    Batch Normalization stabilizes activations after each convolution.
    Dropout is applied after the convolutional stack and between dense
    layers. L2 weight regularization is applied to all ``Conv2D`` and
    ``Dense`` kernels to penalize large weights and reduce overfitting.

    Architecture
    ------------
    [Conv2D(f, relu) → BatchNorm → MaxPool → Dropout(conv_dropout)] × len(filters)
    → Flatten
    → [Dense(u, relu) → BatchNorm → Dropout(dense_dropout)] × len(dense_units)
    → Dense(10, softmax)

    Parameters
    ----------
    input_shape : tuple of int, optional
        Shape of a single input sample. Defaults to ``(28, 28, 1)``.
    filters : tuple of int, optional
        Filters per convolutional block. Increasing depth captures more
        abstract features. Defaults to ``(32, 64, 128)``.
    kernel_size : tuple of int, optional
        Convolutional kernel size. Defaults to ``(3, 3)``.
    pool_size : tuple of int, optional
        Max-pooling window size. Defaults to ``(2, 2)``.
    dense_units : tuple of int, optional
        Units in each hidden ``Dense`` layer of the classification head.
        Defaults to ``(256, 128)``.
    conv_dropout : float, optional
        Dropout rate applied after each convolutional block. Defaults to 0.25.
    dense_dropout : float, optional
        Dropout rate applied after each hidden ``Dense`` layer. Defaults to 0.5.
    l2_factor : float, optional
        L2 regularization coefficient applied to all learnable kernels.
        Defaults to ``1e-4``.
    num_classes : int, optional
        Number of output classes. Defaults to 10.
    learning_rate : float, optional
        Initial Adam learning rate. Defaults to ``1e-3``.

    Returns
    -------
    keras.Model
        Compiled Keras model.

    Examples
    --------
    >>> model = build_regularized_cnn(conv_dropout=0.25, dense_dropout=0.5)
    >>> callbacks = [
    ...     keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    ...     keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
    ... ]
    >>> history = model.fit(x_train, y_train, callbacks=callbacks, epochs=50)
    """
    l2 = regularizers.L2(l2_factor)

    model = keras.Sequential(name="regularized_cnn")
    model.add(keras.Input(shape=input_shape))

    for f in filters:
        model.add(layers.Conv2D(f, kernel_size, padding="same", kernel_regularizer=l2))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling2D(pool_size=pool_size))
        model.add(layers.Dropout(conv_dropout))

    model.add(layers.Flatten())

    for units in dense_units:
        model.add(layers.Dense(units, kernel_regularizer=l2))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        model.add(layers.Dropout(dense_dropout))

    model.add(layers.Dense(num_classes, activation="softmax"))

    return _compile(model, learning_rate)
