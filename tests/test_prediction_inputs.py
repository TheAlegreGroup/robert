"""External rows survive unchanged and never determine fitted preprocessing."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert._internal._api_preprocessing import InputEncoder, PredictionInputError
from robert._internal.argument_parser import set_options
from robert.utils import categorical_transform, load_database
from robert._internal._curate_partition import partition, prepare_columns
from sklearn.impute import KNNImputer


def _owner(**options):
    args = set_options(dict(y='target', names='Name', ignore=['Name', 'metadata'], **options))
    args.log = SimpleNamespace(write=lambda message: None, finalize=lambda: None)
    return SimpleNamespace(args=args)


def test_external_rows_and_duplicate_ids_survive_extreme_missingness(tmp_path):
    training = pd.DataFrame({'x': np.arange(10.), 'z': np.arange(10.)})
    encoder = InputEncoder().fit(training)
    batch = pd.DataFrame({'Name': ['z', 'a', 'z'] + [str(i) for i in range(17)],
                          'x': np.arange(20.), 'z': np.arange(20.)})
    batch.loc[1, ['x', 'z']] = np.nan
    batch.loc[5:, 'z'] = np.nan  # Would previously drop the whole column.
    path = tmp_path / 'external.csv'
    batch.to_csv(path, index=False)
    frame, encoded, target = load_database(_owner(), path, 'predict',
        external_test=True, fitted_encoder=encoder, print_info=False)
    assert len(frame) == len(encoded) == 20
    assert frame.Name.tolist() == batch.Name.tolist()
    assert encoded.columns.tolist() == ['x', 'z']
    assert np.isfinite(encoded.to_numpy()).all()
    assert target is None
    alone = encoder.transform(batch.iloc[[1]])
    np.testing.assert_allclose(alone, encoded.iloc[[1]])
    changed = batch.copy()
    changed.loc[2:, ['x', 'z']] = 100000.
    np.testing.assert_allclose(encoder.transform(changed).iloc[[1]], alone)


def test_training_imputation_excludes_numeric_metadata_and_target(tmp_path):
    original = pd.DataFrame({'Name': [f'r{i}' for i in range(12)],
                             'x': [np.nan] + list(np.arange(11.)),
                             'z': np.arange(12.), 'metadata': np.arange(12.),
                             'discarded': np.arange(12.), 'target': np.arange(12.),
                             'Set': ['Training']*10 + ['Test']*2})
    results = []
    for changed in (False, True):
        frame = original.copy()
        if changed:
            frame['metadata'] = np.arange(12.)[::-1] * 1e6
            frame['discarded'] *= 1e9
            frame['target'] *= 1e8
        path = tmp_path / f'train{changed}.csv'
        frame.to_csv(path, index=False)
        owner = _owner(discard=['discarded'])
        loaded, _, _ = load_database(owner, path, 'curate', print_info=False)
        # Loading now defers fitted preprocessing until the holdout is reserved.
        assert loaded.x.isna().sum() == 1
        loaded = prepare_columns(owner, partition(owner, loaded))
        owner._curate_training_mask = loaded.Set.eq('Training')
        transformed = categorical_transform(owner, loaded, 'curate')
        assert owner.input_encoder_.numeric_columns_ == ['x', 'z']
        pool = loaded.loc[loaded.Set.eq('Training'), ['x', 'z']]
        expected = KNNImputer(n_neighbors=5, keep_empty_features=True).fit(pool).transform(loaded[['x', 'z']])
        np.testing.assert_allclose(transformed[['x', 'z']], expected)
        encoded = owner.input_encoder_.transform(pd.DataFrame({'x': [np.nan], 'z': [0.]}))
        results.append((transformed.x.to_numpy(), encoded.to_numpy()))
    for left, right in zip(results[0], results[1]):
        np.testing.assert_allclose(left, right)


def test_invalid_rows_report_original_positions_even_with_duplicate_indices():
    encoder = InputEncoder(allow_missing_categories=True).fit(
        pd.DataFrame({'x': [1., 2.], 'kind': ['a', 'b']}))
    batch = pd.DataFrame({'x': [1., np.inf, 'wrong', 2.], 'kind': ['b', 'a', 'a', 'new']},
                         index=[8, 8, 5, 5])
    with pytest.raises(PredictionInputError) as error:
        encoder.transform(batch)
    assert error.value.row_positions == [1, 2, 3]
    assert error.value.failures['index'].tolist() == [8, 5, 5]
    assert error.value.failures.column.tolist() == ['x', 'x', 'kind']
    assert len(batch) == 4


def test_missing_values_when_imputation_disabled_fail_explicitly():
    encoder = InputEncoder(auto_fill=False).fit(pd.DataFrame({'x': [1., 2.]}))
    with pytest.raises(PredictionInputError, match='auto_fill=False'):
        encoder.transform(pd.DataFrame({'x': [np.nan]}))


def test_external_loading_without_training_state_cannot_fit_a_new_imputer(tmp_path):
    path = tmp_path / 'external.csv'
    pd.DataFrame({'x': [np.nan, 3., 1003.]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match='training-fitted preprocessing'):
        load_database(_owner(), path, 'predict', external_test=True, print_info=False)
