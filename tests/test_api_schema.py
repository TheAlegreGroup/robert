"""Original-schema prediction, fitted preprocessing, and API input contracts."""

import copy
import importlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score
from sklearn.utils.validation import check_is_fitted

from robert import RobertModel
from robert._internal._api_preprocessing import InputEncoder


@pytest.fixture(scope='module')
def fitted_array(tmp_path_factory):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 12))
    y = 5*X[:, 10] + 2*X[:, 2]
    model = RobertModel(
        workdir=tmp_path_factory.mktemp('array'), model=['MVL'], auto_type=False,
        # Keep the full No PFI pool so this schema/order check exercises a
        # two-feature strict reduction independently of MVL subset search.
        corr_filter_x=False, rfecv_filter=False, mvl_search=False, pfi_max=2,
        kfold=3, repeat_kfolds=2,
        checkml=False, output_mode='scores', ml_workers=1,
    ).fit(X, y)
    return model, X, y


@pytest.fixture(scope='module')
def fitted_categories(tmp_path_factory):
    rng = np.random.default_rng(14)
    X = pd.DataFrame({
        'Name': [f'{i:03}' for i in range(60)],
        'solvent': ['a', 'b', 'c']*20, 'catalyst': ['a', 'b']*30,
        'signal': rng.normal(size=60), 'solvent=a': rng.normal(size=60),
    })
    y = pd.Series(3*X.signal + X.solvent.map({'a': 4., 'b': -2., 'c': 1.}), name='response')
    model = RobertModel(
        workdir=tmp_path_factory.mktemp('categories'), model=['MVL'], names='Name',
        filter_mode='no_pfi', pfi_filter=False, auto_type=False,
        corr_filter_x=False, rfecv_filter=False, kfold=3, repeat_kfolds=2,
        checkml=False, output_mode='scores', ml_workers=1,
    ).fit(X, y)
    return model, X, y


@pytest.fixture(scope='module')
def fitted_classifier(tmp_path_factory):
    X = pd.DataFrame({'x1': np.tile([-3., -2., -1., 1., 2., 3.], 10),
                      'x2': np.random.default_rng(9).normal(size=60)})
    y = pd.Series(np.where(X.x1 > 0, 'active', 'inactive'), name='activity')
    model = RobertModel(
        problem_type='clas', workdir=tmp_path_factory.mktemp('classifier'), model=['LOGISTIC'],
        filter_mode='no_pfi', pfi_filter=False, init_points=1, n_iter=0,
        corr_filter_x=False, rfecv_filter=False, kfold=3, repeat_kfolds=2,
        checkml=False, output_mode='scores', ml_workers=1,
    ).fit(X, y)
    return model, X, y


def test_original_array_shape_and_x10_order_survive_pfi(fitted_array):
    model, X, y = fitted_array
    assert model.n_features_in_ == 12
    assert len(model.selected_features_) == 2
    assert set(model.selected_features_) == {'x10', 'x2'}
    assert not hasattr(model, 'feature_names_in_')
    np.testing.assert_allclose(model.predict(X), y, atol=1e-10)
    reordered = pd.DataFrame(X, columns=[f'x{i}' for i in range(12)]).iloc[:, ::-1]
    np.testing.assert_allclose(model.predict(reordered), y, atol=1e-10)
    with pytest.raises(ValueError, match='original 12'):
        model.predict(X[:, :2])


def test_dataframe_metadata_and_raw_categories_survive_selection(fitted_categories):
    model, X, y = fitted_categories
    assert model.n_features_in_ == X.shape[1]
    assert model.feature_names_in_.tolist() == list(X.columns)
    assert 'Name' not in model.input_features_
    assert isinstance(model.preprocessor_, Pipeline)
    assert len(model.selected_features_) == len(set(model.selected_features_))
    np.testing.assert_allclose(model.predict(X), y, atol=1e-10)
    # A new batch need not contain every training category or the optional ID column.
    batch = X.loc[X.solvent.eq('b')].drop(columns='Name')
    np.testing.assert_allclose(model.predict(batch), y.loc[batch.index], atol=1e-10)
    assert model.predict(X.iloc[[4]])[0] == pytest.approx(model.predict(X.iloc[[4, 9]])[0])


def test_duplicate_ids_indices_and_input_order_do_not_align_by_names(fitted_categories):
    model, X, _ = fitted_categories
    batch = X.iloc[[8, 2, 8, 0]].copy()
    batch['Name'] = ['001', 'NA', '001', 'NA']
    batch.index = [7, 7, 3, 3]
    expected = model.predict(X)[[8, 2, 8, 0]]
    np.testing.assert_allclose(model.predict(batch), expected)
    np.testing.assert_allclose(model.predict(batch.to_numpy()), expected)


def test_predict_uses_fitted_state_without_workflow_or_files(fitted_array, monkeypatch):
    model, X, _ = fitted_array
    api = importlib.import_module('robert.api')
    before = {p: p.stat().st_mtime_ns for p in model.workdir_.rglob('*') if p.is_file()}
    def forbidden(*args, **kwargs):
        pytest.fail('Prediction must not run a workflow or refit the point estimator.')
    monkeypatch.setattr(api, 'predict_module', forbidden)
    monkeypatch.setattr(model.estimator_, 'fit', forbidden)
    model.predict(X[:3])
    after = {p: p.stat().st_mtime_ns for p in model.workdir_.rglob('*') if p.is_file()}
    assert after == before


def test_prediction_uncertainty_is_cached_and_ordered(fitted_array):
    model, X, _ = fitted_array
    y, sd, width = model.predict(X[:4], return_uncertainty='both')
    cached = model._cv_models_
    yp, sdp, wp = model.predict(X[[3, 1, 0, 2]], return_uncertainty='both')
    np.testing.assert_allclose(yp, y[[3, 1, 0, 2]])
    np.testing.assert_allclose(sdp, sd[[3, 1, 0, 2]])
    np.testing.assert_allclose(wp, width[[3, 1, 0, 2]])
    assert model._cv_models_ is cached
    assert np.isfinite(width).all()


def test_classification_preserves_labels_and_sklearn_tags(fitted_classifier):
    model, X, y = fitted_classifier
    assert is_classifier(model)
    assert not is_regressor(model)
    assert set(model.classes_) == {'active', 'inactive'}
    np.testing.assert_array_equal(model.predict(X), y)
    assert model.score(X, y) == 1.
    with pytest.raises(ValueError, match='conformal'):
        model.predict(X, return_uncertainty='conformal')


def test_model_serialization_preserves_predictions_without_output_directory(fitted_categories, tmp_path):
    model, X, _ = fitted_categories
    # Also exercise a managed workspace object without removing the fixture's files.
    detached = copy.copy(model)
    detached._workdir_raw = None
    import tempfile
    detached._tempdir_obj = tempfile.TemporaryDirectory(dir=tmp_path)
    destination = tmp_path / 'model.joblib'
    joblib.dump(detached, destination)
    detached.cleanup()
    restored = joblib.load(destination)
    assert restored.workdir_ is None
    np.testing.assert_allclose(restored.predict(X), model.predict(X))


def test_clone_and_set_params_invalidate_fitted_state(fitted_array):
    model, X, _ = fitted_array
    copied = clone(model)
    assert copied.get_params() == model.get_params()
    with pytest.raises(NotFittedError):
        check_is_fitted(copied)
    copied.set_params(kfold=4)
    assert copied.get_params()['kfold'] == 4
    with pytest.raises(NotFittedError):
        copied.predict(X)
    with pytest.raises(ValueError, match='Unknown ROBERT'):
        copied.set_params(n_iters=10)


def test_parameter_validation_is_atomic_and_valid_changes_require_refit(fitted_array):
    model = copy.copy(fitted_array[0])
    with pytest.raises(ValueError, match='kfold'):
        model.set_params(kfold=0)
    assert model.is_fitted_
    model.set_params(kfold=4)
    assert not model.is_fitted_
    with pytest.raises(NotFittedError):
        model.predict(fitted_array[1])


@pytest.mark.parametrize('mode', [None, True, 'invalid', ['cv_sd'], np.array(['both'])])
def test_invalid_uncertainty_modes_fail_clearly(fitted_array, mode):
    with pytest.raises(ValueError, match='return_uncertainty'):
        fitted_array[0].predict(fitted_array[1][:2], return_uncertainty=mode)


@pytest.mark.parametrize('identifier', ['__robert_name__', '__ROBERT_NAME__'])
def test_target_extraction_and_internal_identifier_collisions(identifier):
    frame = pd.DataFrame({identifier: [1., 2.], 'target': [2., 4.]})
    model = RobertModel(y_column='target')
    predictors, target, name = model._coerce_xy(frame, None, None)
    assert name.casefold() != identifier.casefold()
    assert predictors[identifier].tolist() == [1., 2.]
    assert target.tolist() == [2., 4.]
    assert 'target' not in predictors


@pytest.mark.parametrize('kwargs', [dict(n_iters=3), dict(csv_test='data.csv'),
    dict(problem_type='unknown'), dict(filter_mode='unknown'), dict(kfold=1),
    dict(repeat_kfolds=0), dict(conformal_coverage=1), dict(seed=-1),
    dict(auto_fill='False'), dict(conformal_enable=0),
    dict(filter_mode='pfi', pfi_filter=False)])
def test_invalid_options_fail_early(kwargs):
    with pytest.raises((ValueError, TypeError)):
        RobertModel(**kwargs)


@pytest.mark.parametrize('X,y,message', [
    (pd.DataFrame({'x': [1., 2.]}), [[1.], [2.]], '1-D'),
    (pd.DataFrame({'x': [1., 2.]}), [1.], 'one value'),
    (pd.DataFrame({'x': [1., 2.]}), [1., np.nan], 'missing target'),
    (pd.DataFrame({'x': [1., 2.]}), pd.Series([1., 2.], index=[1, 0]), 'indexes'),
    (pd.DataFrame([[1., 2.]], columns=['x', 'X']), [1.], 'duplicate column'),
])
def test_invalid_data_fail_before_workflow(X, y, message, tmp_path):
    model = RobertModel(workdir=tmp_path / 'unused')
    with pytest.raises(ValueError, match=message):
        model.fit(X, y)
    assert not model.workdir_.exists()


def test_weights_are_not_silently_discarded(tmp_path):
    model = RobertModel(workdir=tmp_path / 'unused')
    with pytest.raises(TypeError, match='Sample weights'):
        model.fit(np.ones((5, 1)), np.arange(5), sample_weight=np.ones(5))
    assert not model.workdir_.exists()


def test_failed_refit_clears_state_and_restores_directory(fitted_array, tmp_path, monkeypatch):
    model = clone(fitted_array[0]).set_params(workdir=tmp_path)
    model.is_fitted_ = True
    api = importlib.import_module('robert.api')
    previous = Path.cwd()
    def stop(**kwargs):
        raise SystemExit(0)
    monkeypatch.setattr(api, '_run_discovery', stop)
    with pytest.raises(RuntimeError, match='module logs'):
        model.fit(fitted_array[1], fitted_array[2])
    assert Path.cwd() == previous
    assert model.is_fitted_ is False
    with pytest.raises(NotFittedError):
        model.predict(fitted_array[1])


@pytest.mark.parametrize('mode', ['onehot', 'numbers'])
def test_category_mappings_are_fitted_and_names_unique(mode):
    train = pd.DataFrame({'first': ['a', 'b', 'c'], 'second': ['a', 'b', 'a'], 'first=a': [1., 2., 3.]})
    encoder = InputEncoder(categorical=mode).fit(train)
    full = encoder.transform(train)
    isolated = encoder.transform(train.iloc[[1]])
    np.testing.assert_allclose(isolated, full.iloc[[1]])
    assert full.columns.is_unique
    with pytest.raises(ValueError, match='categorical predictor'):
        encoder.transform(train.assign(first='unseen'))


def test_numeric_imputation_uses_training_neighbors():
    training = pd.DataFrame({'x': [1., 2., 3., 4., 5., 6.], 'z': [0., 0., 0., 0., 0., 0.]})
    encoder = InputEncoder().fit(training)
    row = pd.DataFrame({'x': [np.nan], 'z': [0.]})
    alone = encoder.transform(row).iloc[0].to_numpy()
    batch = pd.concat([row, pd.DataFrame({'x': [999.], 'z': [0.]})], ignore_index=True)
    np.testing.assert_allclose(encoder.transform(batch).iloc[0], alone)


def test_complex_prediction_values_are_not_silently_truncated():
    encoder = InputEncoder().fit(pd.DataFrame({'x': [1., 2.]}))
    with pytest.raises(ValueError, match='Complex'):
        encoder.transform(pd.DataFrame({'x': [1. + 2.j]}))


def test_sklearn_cross_validation_runs_independent_workflows():
    rng = np.random.default_rng(70)
    X = rng.normal(size=(40, 2))
    y = 2*X[:, 0] - X[:, 1]
    model = RobertModel(checkml=False, model=['MVL'], filter_mode='no_pfi', pfi_filter=False,
                        kfold=3, repeat_kfolds=1, corr_filter_x=False, rfecv_filter=False)
    scores = cross_val_score(model, X, y, cv=KFold(2, shuffle=True, random_state=8),
                             scoring='neg_root_mean_squared_error')
    np.testing.assert_allclose(scores, 0., atol=1e-10)
    assert model.is_fitted_ is False
