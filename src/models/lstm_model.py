from __future__ import annotations

def build_lstm_model(
    lookback: int,
    n_features: int,
    output_dim: int = 1,
    dropout: float = 0.0,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    import tensorflow as tf

    layers: list[tf.keras.layers.Layer] = [
        tf.keras.layers.Input(shape=(lookback, n_features)),
        tf.keras.layers.LSTM(50, return_sequences=True),
    ]

    if dropout > 0.0:
        layers.append(tf.keras.layers.Dropout(dropout))

    layers.extend(
        [
            tf.keras.layers.LSTM(30, return_sequences=False),
        ]
    )

    if dropout > 0.0:
        layers.append(tf.keras.layers.Dropout(dropout))

    layers.extend(
        [
            tf.keras.layers.Dense(60),
            tf.keras.layers.Dense(30),
            tf.keras.layers.Dense(output_dim),
        ]
    )

    model = tf.keras.Sequential(layers)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model
