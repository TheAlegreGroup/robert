"""Exact prediction caches never cross data, fold, or workflow boundaries."""
import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from robert import utils
from robert._internal._evaluation import evaluation_scope, _cache


@pytest.mark.parametrize('classes', [None, 2, 3])
def test_original_verify_predictions_reused_without_refitting(monkeypatch, classes):
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(45, 4)), columns=list('abcd'))
    y = X.a + X.b**2
    if classes:
        y = pd.qcut(y, classes, labels=False)
    data = dict(X_train_scaled=X.iloc[:36], y_train=y.iloc[:36], X_test_scaled=X.iloc[36:],
                y_test=y.iloc[36:], names_train=list(range(36)), names_test=list(range(36, 45)))
    kind = 'clas' if classes else 'reg'
    params = dict(n_estimators=10, random_state=17, n_jobs=1)
    model_data = dict(model='RF', type=kind, kfold=3, repeat_kfolds=2, seed=17, params=params,
                      error_type='mcc' if classes else 'rmse')
    owner = SimpleNamespace(args=SimpleNamespace(type=kind))
    cls = RandomForestClassifier if classes else RandomForestRegressor
    calls = []
    real_fit = cls.fit
    def fit(self, *args, **kwargs):
        calls.append(True)
        return real_fit(self, *args, **kwargs)
    monkeypatch.setattr(cls, 'fit', fit)
    with evaluation_scope():
        original = utils.load_n_predict(owner, model_data, copy.deepcopy(data), BO_opt=True, verify_job=True)
        count = len(calls)
        predicted = utils.load_n_predict(owner, model_data, copy.deepcopy(data))
        assert len(calls) == count
        np.testing.assert_array_equal(original['y_pred_train_all'], predicted['y_pred_train_all'])
        # Returned containers cannot corrupt later hits.
        predicted['y_pred_train_all'][0][0] = 100000
        again = utils.load_n_predict(owner, model_data, copy.deepcopy(data))
        np.testing.assert_array_equal(original['y_pred_train_all'], again['y_pred_train_all'])
        changed = copy.deepcopy(data)
        changed['X_train_scaled'].iloc[0, 0] += 1
        utils.load_n_predict(owner, model_data, changed)
        assert len(calls) == count + 6
        changed = dict(model_data, repeat_kfolds=1)
        utils.load_n_predict(owner, changed, copy.deepcopy(data))
        assert len(calls) == count + 9
    assert _cache.get() is None
    with evaluation_scope():
        utils.load_n_predict(owner, model_data, copy.deepcopy(data))
        assert len(calls) == count + 15


def test_unseeded_or_stateful_estimators_bypass_cache():
    from robert._internal._evaluation import repeatable
    assert not repeatable(RandomForestRegressor(random_state=None))
    assert not repeatable(RandomForestRegressor(random_state=17, warm_start=True))
    assert repeatable(RandomForestRegressor(random_state=17))


def test_development_objective_cache_ignores_holdouts_but_not_training_protocol(monkeypatch):
    from robert._internal.argument_parser import set_options
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(36, 2)), columns=list('ab'))
    y = X.a - 2*X.b
    args = set_options(dict(y='target', names='Name', kfold=3, repeat_kfolds=1))
    args.log = SimpleNamespace(write=lambda message: None)
    owner = SimpleNamespace(args=args)
    frame = X.assign(target=y, Name=[f'p{i:03}' for i in range(len(X))])
    data = utils.prepare_sets(owner, frame, X, y, list(range(6)), 'Name', None, None, None)
    model = dict(model='MVL', type='reg', error_type='rmse', params={},
                 X_descriptors=list(X), kfold=3, repeat_kfolds=1, seed=0)
    calls = []
    original = utils.load_n_predict
    def evaluate(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(utils, 'load_n_predict', evaluate)
    with evaluation_scope():
        expected = utils.BO_metrics(owner, copy.deepcopy(model), copy.deepcopy(data))
        changed = copy.deepcopy(data)
        changed['y_test'] *= -10000
        changed['X_test_scaled'] *= 10000
        actual = utils.BO_metrics(owner, copy.deepcopy(model), changed)
        assert actual['combined_rmse'] == expected['combined_rmse']
        assert len(calls) == 1
        changed['y_pred_train_all'][0][0] = 10000
        again = copy.deepcopy(data)
        utils.BO_metrics(owner, copy.deepcopy(model), again)
        assert again['y_pred_train_all'][0][0] != 10000
        changed = copy.deepcopy(data)
        changed['X_train_scaled'].iloc[0, 0] += 1
        utils.BO_metrics(owner, copy.deepcopy(model), changed)
        utils.BO_metrics(owner, dict(model, kfold=2), copy.deepcopy(data))
        utils.BO_metrics(owner, dict(model, params={'fit_intercept': False}), copy.deepcopy(data))
        assert len(calls) == 4
    with evaluation_scope():
        utils.BO_metrics(owner, copy.deepcopy(model), copy.deepcopy(data))
        assert len(calls) == 5


def test_api_keeps_child_fits_without_parent_refits(tmp_path, monkeypatch):
    from robert import RobertModel
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=list('abc'))
    y = X.a + X.b**2
    def forbidden(*args, **kwargs):
        pytest.fail('The API must reuse the freshly fitted child models')
    monkeypatch.setattr(RandomForestRegressor, 'fit', forbidden)
    model = RobertModel(checkml=False, workdir=tmp_path, model=['RF'], filter_mode='no_pfi', pfi_filter=False,
                        rfecv_filter=False, kfold=3, repeat_kfolds=2, seed=17,
                        init_points=1, n_iter=0).fit(X, y)
    assert len(model._cv_models_) == 6
    first = model.predict(X)
    np.testing.assert_array_equal(first, model.predict(X))
