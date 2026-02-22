def test_imports_smoke() -> None:
    import src.data.load_data  # noqa: F401
    import src.data.preprocess  # noqa: F401
    import src.data.windows  # noqa: F401
    import src.eval.evaluate  # noqa: F401
    import src.infer.predict  # noqa: F401
    import src.models.lstm_model  # noqa: F401
    import src.train.train_lstm  # noqa: F401
    import src.utils.config  # noqa: F401
    import src.utils.paths  # noqa: F401

