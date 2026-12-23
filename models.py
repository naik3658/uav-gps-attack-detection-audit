"""The two models exactly as described in the manuscript (Section IV), plus cost accounting."""
from __future__ import annotations

import time

import numpy as np
import keras
from keras import layers


def build_classifier(window: int, n_features: int, lr: float) -> keras.Model:
    """Stacked LSTM binary classifier: LSTM 64-64-32-32, dropout 0.2 after each, sigmoid head."""
    inp = keras.Input(shape=(window, n_features))
    x = inp
    for units, seq in ((64, True), (64, True), (32, True), (32, False)):
        x = layers.LSTM(units, return_sequences=seq)(x)
        x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out, name="lstm_classifier")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


def build_autoencoder(window: int, n_features: int, lr: float) -> keras.Model:
    """LSTM autoencoder: encoder 128-64, RepeatVector, decoder 64-128, TimeDistributed Dense, MAE loss."""
    inp = keras.Input(shape=(window, n_features))
    x = layers.LSTM(128, return_sequences=True)(inp)
    z = layers.LSTM(64, return_sequences=False)(x)
    x = layers.RepeatVector(window)(z)
    x = layers.LSTM(64, return_sequences=True)(x)
    x = layers.LSTM(128, return_sequences=True)(x)
    out = layers.TimeDistributed(layers.Dense(n_features))(x)
    model = keras.Model(inp, out, name="lstm_autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mae")
    return model


def reconstruction_mae(model: keras.Model, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Per-window anomaly score: mean |X - X_hat| over time-steps and features."""
    rec = model.predict(x, batch_size=batch_size, verbose=0)
    return np.abs(x - rec).mean(axis=(1, 2))


def per_feature_mae(model: keras.Model, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
    rec = model.predict(x, batch_size=batch_size, verbose=0)
    return np.abs(x - rec).mean(axis=1)  # (n_windows, n_features)


def count_flops(model: keras.Model) -> dict:
    """Analytic forward-pass FLOPs for one window (1 multiply-add = 2 FLOPs).

    LSTM per time-step: 4 gates x (d_in*d_h + d_h*d_h + d_h) multiply-adds, plus ~
    elementwise gate/cell ops (counted as 10*d_h). Dense: d_in*d_out multiply-adds.
    """
    total = 0
    for layer in model.layers:
        if isinstance(layer, layers.LSTM):
            d_in = layer.input.shape[-1]
            steps = layer.input.shape[1]
            d_h = layer.units
            per_step = 2 * 4 * (d_in * d_h + d_h * d_h + d_h) + 10 * d_h
            total += per_step * steps
        elif isinstance(layer, layers.TimeDistributed):
            inner = layer.layer
            d_in = layer.input.shape[-1]
            total += 2 * d_in * inner.units * layer.input.shape[1]
        elif isinstance(layer, layers.Dense):
            total += 2 * layer.input.shape[-1] * layer.units
    return {"flops": int(total), "mflops": total / 1e6, "params": int(model.count_params())}


def measure_latency_ms(model: keras.Model, window: int, n_features: int, repeats: int) -> dict:
    """Median single-window CPU inference latency on THIS machine (not an edge device)."""
    import tensorflow as tf
    x = tf.constant(np.random.default_rng(0).standard_normal((1, window, n_features)).astype(np.float32))
    fn = tf.function(lambda t: model(t, training=False), reduce_retracing=True)
    for _ in range(10):  # warm-up and graph tracing
        fn(x).numpy()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x).numpy()
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}
