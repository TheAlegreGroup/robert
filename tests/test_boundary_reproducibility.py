"""Boundary membership and predictions must not inherit the interpolation split."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from robert._internal._boundary import boundary_data, classical_leverage
from robert.utils import applicability_domain_plot, boundary_plot, sort_n_load


def _partition(seed, names=True, duplicate_names=False):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 4))
    # Redundant columns and repeated target values exercise both original defects.
    X = np.column_stack([X, X[:, 0] + X[:, 1], np.ones(30)])
    y = np.round(2*X[:, 0] - X[:, 1])
    ids = np.array([f'point-{i:03d}' for i in range(len(y))])
    if duplicate_names:
        ids[:] = 'duplicate'
    order = np.random.default_rng(seed).permutation(len(y))
    train, test = order[6:], order[:6]
    # Deliberately fit different primary scalers; boundary geometry uses raw X.
    scaled = StandardScaler().fit(X[train]).transform(X)
    data = {}
    for label, rows in [('train', train), ('test', test)]:
        data[f'X_{label}'] = pd.DataFrame(X[rows])
        data[f'X_{label}_scaled'] = pd.DataFrame(scaled[rows])
        data[f'y_{label}'] = pd.Series(y[rows])
        if names:
            data[f'names_{label}'] = ids[rows]
    data['X_external'] = np.full((2, X.shape[1]), 1e6)
    data['y_external'] = np.array([1e6, -1e6])
    return data


@pytest.mark.parametrize('names,duplicate_names', [(True, False), (False, False), (True, True)])
def test_canonical_boundary_rows_ignore_primary_split_and_row_order(names, duplicate_names):
    expected = boundary_data(_partition(0, names, duplicate_names))
    for seed in range(1, 5):
        actual = boundary_data(_partition(seed, names, duplicate_names))
        for value, reference in zip(actual, expected):
            np.testing.assert_equal(value, reference)
        X, y = sort_n_load(_partition(seed, names, duplicate_names), include_test=True)
        order = np.argsort(expected[1], kind='stable')
        np.testing.assert_equal(X, expected[0][order])
        np.testing.assert_equal(y, expected[1][order])
    assert len(expected[1]) == 30  # external predictions are never boundary candidates


def test_svd_leverage_matches_classical_hat_matrix_and_external_queries():
    rng = np.random.default_rng(83)
    reference = rng.normal(size=(40, 4))
    query = np.vstack([reference, rng.normal(size=(5, 4))*10])
    expected = np.einsum('ij,jk,ik->i', query,
                         np.linalg.inv(reference.T @ reference), query)
    actual = classical_leverage(reference, query)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(actual[:40], np.diag(reference @ np.linalg.pinv(reference)))
    assert np.max(actual[40:]) > 1  # query leverage has no upper bound of one


def test_svd_leverage_is_nonnegative_with_ill_conditioned_and_redundant_columns():
    rng = np.random.default_rng(7)
    base = rng.normal(size=(40, 3))
    reference = np.column_stack([base, base[:, 0]+1e-9*base[:, 1],
                                 base[:, 2]+1e-7*rng.normal(size=40), np.zeros(40)])
    actual = classical_leverage(reference, reference)
    assert np.isfinite(actual).all() and (actual >= 0).all()
    np.testing.assert_allclose(actual.sum(), np.linalg.matrix_rank(reference), rtol=1e-7)
    assert np.max(actual) <= 1 + 1e-7
    np.testing.assert_equal(classical_leverage(np.zeros((10, 3)), np.ones((2, 3))), [0., 0.])
    with pytest.raises(ValueError, match='finite'):
        classical_leverage(reference, np.full((1, reference.shape[1]), np.nan))


def test_boundary_holdouts_folds_predictions_and_logs_ignore_primary_split(monkeypatch):
    from robert import utils
    original_cv = utils._cv_within_partition
    captures = []
    williams = []

    def capture(*args, **kwargs):
        result = original_cv(*args, **kwargs)
        captures.append(tuple(np.asarray(v).copy() for v in (*args[2:6], *result)))
        return result

    monkeypatch.setattr(utils, '_cv_within_partition', capture)
    monkeypatch.setattr(utils, '_boundary_scatter', lambda *args, **kwargs: None)
    monkeypatch.setattr(utils, '_williams_plot', lambda *args, **kwargs: williams.append((args, kwargs)))
    model = dict(model='MVL', type='reg', params={}, repeat_kfolds=3, kfold=5, names='Name')
    baseline = None
    for seed in range(4):
        captures.clear()
        williams.clear()
        messages = []
        runner = SimpleNamespace(args=SimpleNamespace(type='reg', output_mode='scores',
                                  log=SimpleNamespace(write=messages.append)))
        data = _partition(seed)
        boundary_plot(runner, model, data, 'unused')
        applicability_domain_plot(runner, model, data, 'unused')
        current = (captures.copy(), williams.copy(), messages)
        if baseline is None:
            baseline = current
        else:
            for actual, expected in zip(current[0], baseline[0]):
                for values, reference in zip(actual, expected):
                    np.testing.assert_equal(values, reference)
            np.testing.assert_equal(current[1][0][1]['point_ids'], baseline[1][0][1]['point_ids'])
            for values, reference in zip(current[1][0][0][1:5], baseline[1][0][0][1:5]):
                np.testing.assert_equal(values, reference)
            assert current[2] == baseline[2]
