"""Model definition: embedding + bidirectional LSTM + dense head."""

from __future__ import annotations

import tensorflow as tf


def build_model(
    vocab_size: int,
    max_len: int,
    embedding_dim: int = 64,
    lstm_units: int = 64,
    dropout: float = 0.4,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Binary sentiment classifier over a padded token sequence."""
    inputs = tf.keras.Input(shape=(max_len,), dtype="int32")
    x = tf.keras.layers.Embedding(
        vocab_size, embedding_dim, mask_zero=True, name="embedding"
    )(inputs)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(lstm_units), name="bi_lstm"
    )(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="sentiment")(x)

    model = tf.keras.Model(inputs, outputs, name="arabic_sentiment_lstm")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
