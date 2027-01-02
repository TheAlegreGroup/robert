"""PFI candidates must retain their exact feature order through saved-model reload."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert import generate_utils, utils
from robert._internal._classification_validation import make_leverage_plan
from robert._internal.argument_parser import set_options
from robert._internal.reproducibility import reproducible


@pytest.mark.parametrize('task,classes', [('reg', None), ('clas', 2), ('clas', 3)])
@pytest.mark.parametrize('with_test', [True, False])
@reproducible
def test_pfi_scores_predictions_and_matrices_survive_reload(tmp_path, monkeypatch, task, classes, with_test):
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(60, 5)), columns=[f'x{i}' for i in range(5)])
    target = 3*X.x4 + X.x3**2 - X.x2 + rng.normal(0, .1, len(X))
    if task == 'clas':
        target = pd.Series(pd.qcut(target, classes, labels=False), name='target')
    else:
        target = target.rename('target')
    frame = X.copy()
    frame['Name'] = [f'row-{i:03}' for i in range(len(X))]
    frame['target'] = target
    external = X.iloc[:4].copy()
    external['Name'] = [f'new-{i}' for i in range(len(external))]
    options = set_options(dict(type=task, y='target', names='Name', ignore=['Name'],
                               seed=17, kfold=3, repeat_kfolds=2, pfi_max=3,
                               pfi_mode='validate',pfi_importance='cv',pfi_retune=2,
                               error_type='rmse' if task == 'reg' else 'mcc'))
    options.destination = tmp_path / 'GENERATE'
    options.csv_test = str(tmp_path / 'external.csv')
    external.to_csv(options.csv_test, index=False)
    options.log = SimpleNamespace(write=lambda message: None)
    owner = SimpleNamespace(args=options)
    for subfolder in ('No_PFI', 'PFI'):
        (options.destination / 'Raw_data' / subfolder).mkdir(parents=True)
    original = utils.prepare_sets(owner, frame, X, target,
        list(range(0, len(X), 5)) if with_test else [], 'Name', external,
        external[X.columns], None, BO_opt=False)
    if task == 'clas':
        original['classification_validation'] = make_leverage_plan(
            original['X_train_scaled'], original['y_train'], original['names_train'], list(X.columns))
    before = copy.deepcopy(original)
    model = dict(model='RF', type=task, y='target', names='Name', seed=17, kfold=3,
                 repeat_kfolds=2, error_type=options.error_type, X_descriptors=json.dumps(list(X.columns)),
                 params=json.dumps(dict(n_estimators=40, max_features=.6, max_depth=6,
                                        min_samples_split=2, min_samples_leaf=2,
                                        random_state=17, n_jobs=1)))
    pd.DataFrame([model]).to_csv(options.destination / 'Raw_data/No_PFI/RF.csv', index=False)
    # Force importance order to differ from input order, while keeping actual
    # model fitting, CV, PFI saving and the production reload path unmocked.
    monkeypatch.setattr(generate_utils, 'PFI_filter',
                        lambda *args: ([], ['x4', 'x3', 'x2', 'x1', 'x0']))
    captured = {}
    real_save = generate_utils.save_pfi_csv
    def save(owner, database, name, params, data, model_name):
        captured['data'] = copy.deepcopy(data)
        return real_save(owner, database, name, params, data, model_name)
    monkeypatch.setattr(generate_utils, 'save_pfi_csv', save)
    generate_utils.PFI_workflow(owner, frame.copy(), 'RF', original)
    path = options.destination / 'Raw_data/PFI/RF_PFI.csv'
    saved = utils.load_params(owner, path)
    expected_order = [column for column in X if column in saved['X_descriptors']]
    assert 1 <= len(expected_order) <= 3
    assert set(expected_order) < set(X)
    assert saved['X_descriptors'] == expected_order
    assert captured['data']['X_descriptors'] == expected_order
    for key in ('X_train', 'X_train_scaled', 'X_test', 'X_test_scaled', 'X_external', 'X_external_scaled'):
        assert list(captured['data'][key].columns) == expected_order
        pd.testing.assert_frame_equal(original[key], before[key])
    for key in ('test_points', 'names_train', 'names_test', 'y_train', 'y_test'):
        if isinstance(before[key], pd.Series):
            pd.testing.assert_series_equal(captured['data'][key], before[key])
        else:
            assert captured['data'][key] == before[key]
    reloaded, params, _ = utils.load_db_n_params(owner, str(path.parent), '', 'PFI', 'verify', False)
    assert list(reloaded['X_train_scaled'].columns) == expected_order
    np.testing.assert_allclose(reloaded['X_train_scaled'], captured['data']['X_train_scaled'], atol=1e-12)
    after = utils.BO_metrics(owner, copy.deepcopy(params), reloaded)
    metric = options.error_type
    assert after[f'combined_{metric}'] == pytest.approx(saved[f'combined_{metric}'], abs=1e-12)
    np.testing.assert_allclose(reloaded['y_pred_train_all'], captured['data']['y_pred_train_all'], atol=1e-12)
    if task == 'clas':
        assert after['ordinary_cv_score'] == saved['ordinary_cv_score']
        assert after['leverage_score'] == saved['leverage_score']
        assert reloaded['classification_validation'] == captured['data']['classification_validation']
    else:
        assert reloaded['rmse_train'] == pytest.approx(captured['data']['rmse_train'], abs=1e-12)
        assert reloaded['rmse_up_bottom'] == pytest.approx(captured['data']['rmse_up_bottom'], abs=1e-12)
    scored = utils.load_n_predict(owner, copy.deepcopy(params), copy.deepcopy(captured['data']), BO_opt=False)
    reproduced = utils.load_n_predict(owner, copy.deepcopy(params), copy.deepcopy(reloaded), BO_opt=False)
    for subset in ('train', 'test', 'external'):
        for suffix in ('', '_sd'):
            key = f'y_pred_{subset}{suffix}'
            np.testing.assert_allclose(scored[key], reproduced[key], atol=1e-12)
