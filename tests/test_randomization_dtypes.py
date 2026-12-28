"""X-shuffle retains mixed descriptor dtypes on the supported Pandas runtime."""

import numpy as np
import pandas as pd
import pytest

from robert._internal._randomization import RANDOMIZATION_SEEDS, randomized_data


@pytest.mark.parametrize('seed', RANDOMIZATION_SEEDS)
def test_x_shuffle_preserves_column_dtypes_values_and_row_alignment(seed):
    raw = pd.DataFrame({
        'integer': np.arange(16, dtype=np.int64),
        'continuous': np.linspace(-1., 1., 16),
        'onehot': np.arange(16) % 2 == 0,
        'nullable_integer': pd.array(np.arange(16), dtype='Int64'),
    }, index=np.arange(100, 116))
    scaled = raw.astype(float) / 3
    holdout = raw.iloc[:3].copy(deep=True)
    data = dict(X_train=raw, X_train_scaled=scaled, X_test=holdout,
                y_train=pd.Series(np.arange(16), index=raw.index))
    original = raw.copy(deep=True)
    original_scaled = scaled.copy(deep=True)

    result = randomized_data(data, 'x_shuffle', seed)
    rng = np.random.default_rng(seed)
    for column in range(raw.shape[1]):
        order = rng.permutation(len(raw))
        for key in ('X_train', 'X_train_scaled'):
            expected = data[key].iloc[order, column].set_axis(raw.index)
            pd.testing.assert_series_equal(result[key].iloc[:, column], expected)
    pd.testing.assert_frame_equal(data['X_train'], original)
    pd.testing.assert_frame_equal(data['X_train_scaled'], original_scaled)
    pd.testing.assert_frame_equal(result['X_test'], holdout)
    pd.testing.assert_series_equal(result['y_train'], data['y_train'])
