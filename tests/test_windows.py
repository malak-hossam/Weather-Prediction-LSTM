import numpy as np

from src.data.windows import make_windows


def test_univariate_window_shapes_and_values() -> None:
    data = np.arange(10, dtype=float).reshape(-1, 1)
    X, y = make_windows(data, lookback=3, horizon=1, target_col_idx=0)

    assert X.shape == (7, 3, 1)
    assert y.shape == (7, 1)
    assert np.allclose(X[0].reshape(-1), [0.0, 1.0, 2.0])
    assert np.allclose(y[0].reshape(-1), [3.0])
    assert np.allclose(y[-1].reshape(-1), [9.0])


def test_multivariate_window_shapes() -> None:
    data = np.arange(8 * 4, dtype=float).reshape(8, 4)
    X, y = make_windows(data, lookback=2, horizon=2, target_col_idx=0)

    assert X.shape == (5, 2, 4)
    assert y.shape == (5, 2)


def test_no_off_by_one_for_horizon() -> None:
    data = np.arange(12, dtype=float).reshape(-1, 1)
    X, y = make_windows(data, lookback=4, horizon=2, target_col_idx=0)

    # n_samples = 12 - 4 - 2 + 1 = 7
    assert X.shape[0] == 7
    assert np.allclose(X[-1].reshape(-1), [6.0, 7.0, 8.0, 9.0])
    assert np.allclose(y[-1].reshape(-1), [10.0, 11.0])

