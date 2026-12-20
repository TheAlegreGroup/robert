"""RF production scoring must reproduce the reviewed W055 experiment."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import matthews_corrcoef, mean_squared_error


@pytest.mark.parametrize('kind,classes', [('reg', 0), ('clas', 2), ('clas', 3)])
def test_rf_default_matches_w055_without_extra_fits_or_test_predictions(monkeypatch, kind, classes):
    import robert.utils as u
    from robert._internal.argument_parser import set_options
    from robert._internal._rf_objective import RF_WEIGHTS

    rng = np.random.default_rng(16)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=['a', 'b', 'c'])
    y = pd.Series(X.a*3-X.b+rng.normal(size=30)*.3)
    if classes:
        y = pd.Series(pd.qcut(y, classes, labels=False))
    owner = SimpleNamespace(args=set_options(dict(type=kind, seed=0, ml_workers=1)))
    params = u.model_adjust_params(owner, 'RF', dict(n_estimators=10, max_depth=3,
                                                   min_samples_split=2, min_samples_leaf=2))
    model = dict(type=kind, model='RF', seed=0, kfold=5, repeat_kfolds=2,
                 error_type='rmse' if kind == 'reg' else 'mcc', params=params)
    data = dict(X_train_scaled=X, X_train=X, y_train=y, X_test_scaled=X.iloc[:3]+100,
                y_test=y.iloc[:3], X_external_scaled=X.iloc[:3]+200, X_external=X.iloc[:3]+200,
                y_external=y.iloc[:3], X_descriptors=list(X),
                names_train=[str(i) for i in range(len(X))])
    cls = type(u.load_model(owner, 'RF', **params))
    fit, predict = cls.fit, cls.predict
    counts = dict(fits=0, held_out_predictions=0)

    def fitted(self, X, y, **kwargs):
        counts['fits'] += 1
        return fit(self, X, y, **kwargs)

    def predicted(self, X):
        if len(X) and np.asarray(X).max() > 90:
            counts['held_out_predictions'] += 1
        return predict(self, X)

    monkeypatch.setattr(cls, 'fit', fitted)
    monkeypatch.setattr(cls, 'predict', predicted)
    production = copy.deepcopy(data)
    actual = u.load_n_predict(owner, model, production, BO_opt=True)
    oof = np.asarray(production['y_pred_train_all'])
    if kind == 'reg':
        cv = np.sqrt(mean_squared_error(np.repeat(y, oof.shape[1]), oof.ravel()))
        train = np.sqrt(mean_squared_error(y, production['y_pred_train_infold']))
        gap = min(1., train / cv)
        expected = -.6*cv - .2*production['rmse_up_bottom'] - .04*np.ptp(y)*(1-gap)
    else:
        cv = matthews_corrcoef(np.repeat(y, oof.shape[1]), oof.ravel())
        train = matthews_corrcoef(y, production['y_pred_train_infold'])
        gap = np.exp(-max(0., train-cv) / .3)
        expected = .6*cv + .2*production['mcc_leverage'] + .2*(2*gap-1)
    assert RF_WEIGHTS == (.6, .2, .2, 0.)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert counts['fits'] == (15 if kind == 'reg' else 11)
    assert counts['held_out_predictions'] == 0
    assert oof.shape == (len(y), 2)
    assert np.asarray(production['y_pred_train_infold']).shape == (len(y),)
    perturbed = copy.deepcopy(data)
    for key in ('X_test_scaled', 'y_test', 'X_external_scaled', 'X_external', 'y_external'):
        perturbed[key] += 1000
    assert u.load_n_predict(owner, model, perturbed, BO_opt=True) == actual
    assert counts['fits'] == 2*(15 if kind == 'reg' else 11)
    assert counts['held_out_predictions'] == 0


def test_rf_scope_and_fallbacks():
    from robert._internal._rf_objective import enabled, target, legacy_objective
    assert enabled(dict(model='rf', type='reg', error_type='rmse'))
    assert enabled(dict(model='RF', type='clas', error_type='mcc'))
    for model, kind, metric in [('NN', 'reg', 'rmse'), ('GB', 'clas', 'mcc'),
                                ('RF', 'reg', 'mae'), ('RF', 'reg', 'r2'),
                                ('RF', 'clas', 'acc'), ('RF', 'clas', 'f1')]:
        assert not enabled(dict(model=model, type=kind, error_type=metric))
    with legacy_objective():
        assert not enabled(dict(model='RF', type='clas', error_type='mcc'))
    assert enabled(dict(model='RF', type='clas', error_type='mcc'))
    assert target(dict(type='clas', error_type='mcc'),
                  dict(y_train=[0, 1], y_pred_train_infold=[0, 1], mcc_train=1.,
                       classification_validation=dict(status='unavailable'))) is None
    assert target(dict(type='reg', error_type='rmse'),
                  dict(y_train=[1., 1.], y_pred_train_infold=[1., 1.], rmse_train=0.)) is None


@pytest.mark.parametrize('kind', ['reg', 'clas'])
def test_rf_verify_and_predict_keep_their_evaluation_path(monkeypatch, kind):
    import robert.utils as u
    import robert._internal._rf_objective as objective
    from robert._internal.argument_parser import set_options
    rng = np.random.default_rng(16)
    X = pd.DataFrame(rng.normal(size=(30, 3)))
    y = pd.Series(X[0]*2-X[1])
    if kind == 'clas':
        y = pd.Series((y > y.median()).astype(int))
    owner = SimpleNamespace(args=set_options(dict(type=kind, seed=0, ml_workers=1)))
    params = u.model_adjust_params(owner, 'RF', dict(n_estimators=10, max_depth=3,
                                                   min_samples_split=2, min_samples_leaf=2))
    metric = 'rmse' if kind == 'reg' else 'mcc'
    model = dict(type=kind, model='RF', seed=0, kfold=3, repeat_kfolds=1,
                 error_type=metric, params=params)
    data = dict(X_train_scaled=X, y_train=y, X_test_scaled=X.iloc[:6], y_test=y.iloc[:6])
    def screening(*args):
        pytest.fail('RF screening must not run during VERIFY or PREDICT')
    monkeypatch.setattr(objective, 'training_predictions', screening)
    monkeypatch.setattr(objective, 'target', screening)
    for bo_opt, verify in [(False, False), (True, True)]:
        result = u.load_n_predict(owner, model, copy.deepcopy(data), BO_opt=bo_opt, verify_job=verify)
        assert isinstance(result, dict)
        assert len(result['y_pred_test']) == 6
        assert np.isfinite(result[f'{metric}_train'])


def test_rf_unavailable_leverage_uses_cv_and_logs_once(monkeypatch):
    import robert.utils as u
    from robert._internal.argument_parser import set_options
    X = pd.DataFrame(dict(x=np.arange(20, dtype=float)))
    y = pd.Series([0, 1]*10)
    logs = []
    owner = SimpleNamespace(args=set_options(dict(type='clas', seed=0, ml_workers=1)))
    owner.args.log = SimpleNamespace(write=logs.append)
    params = u.model_adjust_params(owner, 'RF', dict(n_estimators=10, max_depth=3,
                                                   min_samples_split=2, min_samples_leaf=2))
    model = dict(type='clas', model='RF', seed=0, kfold=2, repeat_kfolds=1,
                 error_type='mcc', params=params)
    data = dict(X_train_scaled=X, y_train=y, X_test_scaled=X.iloc[:2], y_test=y.iloc[:2])
    def unavailable(estimator, model, data):
        data['classification_validation'] = dict(status='unavailable')
        data['mcc_leverage'] = float('nan')
        return data
    monkeypatch.setattr(u, 'classification_leverage_validation', unavailable)
    for _ in range(2):
        result = u.load_n_predict(owner, model, data, BO_opt=True)
        assert result == data['mcc_train']
    assert sum('RF leverage validation unavailable' in message for message in logs) == 1


@pytest.mark.parametrize('kind', ['reg', 'clas'])
def test_rf_parallel_and_serial_objectives_match(kind):
    import robert.utils as u
    from robert._internal.argument_parser import set_options
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(30, 3)))
    y = pd.Series(X[0]*2-X[1])
    if kind == 'clas':
        y = pd.Series((y > y.median()).astype(int))
    owner = SimpleNamespace(args=set_options(dict(type=kind, seed=0, ml_workers=1)))
    params = u.model_adjust_params(owner, 'RF', dict(n_estimators=10, max_depth=3,
                                                   min_samples_split=2, min_samples_leaf=2))
    model = dict(type=kind, model='RF', seed=0, kfold=3, repeat_kfolds=2,
                 error_type='rmse' if kind == 'reg' else 'mcc', params=params)
    data = dict(X_train_scaled=X, y_train=y, X_test_scaled=X.iloc[:3]+100, y_test=y.iloc[:3])
    serial = u.load_n_predict(owner, model, copy.deepcopy(data), BO_opt=True)
    owner.args.ml_workers = 2
    assert u.load_n_predict(owner, model, copy.deepcopy(data), BO_opt=True) == serial


@pytest.mark.parametrize('kind', ['reg', 'clas'])
def test_rf_workflow_saves_weights_and_protocol_for_both_pfi_variants(tmp_path, kind):
    from robert.generate import generate
    from robert._internal._rf_objective import PROTOCOL
    rng = np.random.default_rng(16)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=['a', 'b', 'c'])
    y = X.a*3-X.b+rng.normal(size=30)*.3
    if kind == 'clas':
        y = (y > y.median()).astype(int)
    frame = X.assign(target=y, Name=[f'p{i}' for i in range(len(X))])
    source = tmp_path / 'input.csv'
    frame.to_csv(source, index=False)
    destination = tmp_path / 'GENERATE'
    generate(csv_name=str(source), destination=str(destination), y='target', names='Name',
             model=['RF'], type=kind, auto_type=False, kfold=3, repeat_kfolds=1,
             init_points=1, n_iter=0, pfi_epochs=1, ml_workers=1)
    for folder, name in [('No_PFI', 'RF'), ('PFI', 'RF_PFI')]:
        saved = pd.read_csv(destination / f'Raw_data/{folder}/{name}.csv').iloc[0]
        assert json.loads(saved.objective_weights) == [.6, .2, .2, 0.]
        assert saved.optimization_protocol == PROTOCOL
    log = (destination / 'GENERATE_data.dat').read_text()
    assert 'RF uses W055' in log
    assert '20% train-validation gap' in log
