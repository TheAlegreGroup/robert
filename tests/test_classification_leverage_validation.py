"""Automatic geometry holdouts, signed objectives and persisted classification plans."""

import copy
import ast
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from robert import RobertModel, utils
from robert._internal._classification_validation import make_leverage_plan, read_plan
from robert._internal.reproducibility import reproducible


def _pool(n=60, classes=2):
    rng = np.random.default_rng(42)
    y = np.arange(n) % classes
    X = rng.normal(size=(n, 6))
    X[:, 0] += 2*y
    X[-6:, 2:] *= 8
    return X, y


def test_geometry_is_automatic_fixed_and_class_covered():
    X, y = _pool()
    plan = make_leverage_plan(X, y)
    assert plan['status'] == 'available'
    assert len(plan['holdout_positions']) == 12
    assert len(set(plan['holdout_positions']) & set(range(54, 60))) >= 5
    for positions in ('fit_positions', 'holdout_positions'):
        assert set(y[plan[positions]]) == {0, 1}
    assert read_plan(json.dumps(plan), y) == plan
    assert make_leverage_plan(X, y) == plan


@pytest.mark.parametrize('classes', [2, 3])
def test_class_coverage_adjustment_handles_unbalanced_extreme_tail(classes):
    X, y = _pool(60, classes)
    X[y == 0] *= 100
    plan = make_leverage_plan(X, y)
    assert plan['status'] == 'available'
    assert set(y[plan['fit_positions']]) == set(y)
    assert set(y[plan['holdout_positions']]) == set(y)


@pytest.mark.parametrize('X,y,reason', [
    (np.ones((10, 3)), np.tile([0, 1], 5), 'geometry'),
    (np.arange(10.).reshape(-1, 1), np.array([0]*9+[1]), 'Every class'),
])
def test_unavailable_stress_test_has_a_reason_without_inventing_a_score(X, y, reason):
    plan = make_leverage_plan(X, y)
    assert plan['status'] == 'unavailable'
    assert reason in plan['reason']


def test_regularized_geometry_remains_finite_with_redundant_descriptors():
    X, y = _pool()
    X = np.column_stack([X, X, X[:, 0], np.ones(len(X))])
    plan = make_leverage_plan(X, y)
    assert np.isfinite(plan['leverage']).all()


def test_saved_plan_rejects_reordered_or_corrupt_training_pools():
    X, y = _pool()
    names = [f'row-{i}' for i in range(len(y))]
    plan = make_leverage_plan(X, y, names)
    with pytest.raises(ValueError, match='does not match'):
        read_plan(plan, y, names[::-1])
    invalid = copy.deepcopy(plan)
    invalid['holdout_positions'].append(invalid['fit_positions'][0])
    with pytest.raises(ValueError, match='invalid row positions'):
        read_plan(invalid, y, names)


class InspectClassifier(ClassifierMixin, BaseEstimator):
    seen = []

    def __init__(self, inverted=False):
        self.inverted = inverted

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        type(self).seen.append(np.asarray(X).copy())
        return self

    def predict(self, X):
        labels = (np.asarray(X)[:, 0] > 0).astype(int)
        return 1-labels if self.inverted else labels


@pytest.mark.parametrize('inverted,expected', [(False, 1.), (True, -1.)])
def test_leverage_fit_excludes_held_rows_and_preserves_signed_mcc(inverted, expected):
    X, y = _pool()
    X[:, 0] = 2*y-1
    plan = make_leverage_plan(X, y)
    data = dict(X_train_scaled=X, y_train=y, classification_validation=plan)
    InspectClassifier.seen = []
    result = utils.classification_leverage_validation(InspectClassifier(inverted),
                                                      dict(type='clas'), data)
    np.testing.assert_array_equal(InspectClassifier.seen[0], X[plan['fit_positions']])
    assert result['mcc_leverage'] == expected


def test_combined_objective_ignores_internal_test_and_consistency(monkeypatch):
    X, y = _pool()
    data = dict(X_train_scaled=X, y_train=y, X_test_scaled=np.zeros((4, 6)),
                y_test=np.array([0, 1, 0, 1]))
    model = dict(type='clas', model='LOGISTIC', params={}, error_type='mcc',
                 kfold=3, repeat_kfolds=2, seed=0)
    owner = SimpleNamespace(args=SimpleNamespace())
    monkeypatch.setattr(utils, 'load_model', lambda *args, **kwargs: LogisticRegression())
    def forbidden(*args, **kwargs):
        pytest.fail('Classification tuning must not run sorted CV.')
    monkeypatch.setattr(utils, 'sorted_kfold_cv', forbidden)
    first = utils.BO_metrics(owner, model.copy(), copy.deepcopy(data))
    altered = copy.deepcopy(data)
    altered['X_test_scaled'][:] = 1e30
    altered['y_test'][:] = 100
    altered['consistency_score'] = -1e20
    second = utils.BO_metrics(owner, model.copy(), altered)
    assert first['combined_mcc'] == pytest.approx((first['ordinary_cv_score']+first['leverage_score'])/2)
    assert first == second


def test_unavailable_geometry_uses_ordinary_cv_only(monkeypatch):
    y = np.tile([0, 1], 15)
    data = dict(X_train_scaled=np.ones((30, 2)), y_train=y,
                X_test_scaled=np.empty((0, 2)), y_test=np.array([]))
    model = dict(type='clas', model='LOGISTIC', params={}, error_type='mcc',
                 kfold=3, repeat_kfolds=2, seed=0)
    monkeypatch.setattr(utils, 'load_model', lambda *args, **kwargs: LogisticRegression())
    result = utils.BO_metrics(SimpleNamespace(), model, data)
    assert result['combined_mcc'] == result['ordinary_cv_score']
    assert np.isnan(result['leverage_score'])


def test_only_the_boundary_component_changes_the_fixed_candidate_objective(monkeypatch):
    X, y = _pool()
    data = dict(X_train_scaled=X, y_train=y, X_test_scaled=np.empty((0, 6)),
                y_test=np.array([], dtype=int))
    model = dict(type='clas', model='LOGISTIC', params={}, error_type='mcc',
                 kfold=3, repeat_kfolds=2, seed=0)
    # Reconstruct the prior objective from the unchanged CV and legacy sorted
    # helper, independently of the new classification objective dispatcher.
    previous = utils.repeated_kfold_cv(model, LogisticRegression(), copy.deepcopy(data), BO_opt=True)
    ordinary = matthews_corrcoef(np.repeat(y, 2), np.asarray(previous['y_pred_train_all']).ravel())
    previous = utils.sorted_kfold_cv(LogisticRegression(), model, previous,
                                    {'clas': ('acc', 'f1', 'mcc')})
    old_score = (ordinary+previous['mcc_up_bottom'])/2
    current = copy.deepcopy(data)
    monkeypatch.setattr(utils, 'load_model', lambda *args, **kwargs: LogisticRegression())
    result = utils.BO_metrics(SimpleNamespace(), model, current)
    np.testing.assert_array_equal(current['y_pred_train_all'], previous['y_pred_train_all'])
    np.testing.assert_array_equal(current['X_train_scaled'], X)
    assert result['ordinary_cv_score'] == ordinary
    assert result['combined_mcc']-old_score == pytest.approx(
        (result['leverage_score']-previous['mcc_up_bottom'])/2)


def _saved_rf_objective(database, saved, plan):
    """Independent sklearn fits for the persisted RF CV/stress/gap contract."""
    columns = ast.literal_eval(saved.X_descriptors)
    try:
        params = json.loads(saved.params)
    except json.JSONDecodeError:
        params = ast.literal_eval(saved.params)
    training = database.Set.eq('Training').to_numpy()
    X = StandardScaler().fit_transform(database.loc[training, columns])
    y = database.loc[training, saved.y].to_numpy()
    oof = np.empty((len(y), int(saved.repeat_kfolds)))
    infold = [[] for _ in y]
    for repeat in range(int(saved.repeat_kfolds)):
        folds = StratifiedKFold(int(saved.kfold), shuffle=True, random_state=repeat)
        for fit, valid in folds.split(X, y):
            estimator = RandomForestClassifier(**params).fit(X[fit], y[fit])
            oof[valid, repeat] = estimator.predict(X[valid])
            for position, prediction in zip(fit, estimator.predict(X[fit])):
                infold[position].append(prediction)
    def vote(values):
        labels, counts = np.unique(values, return_counts=True)
        return labels[np.argmax(counts)]
    cv = matthews_corrcoef(np.repeat(y, oof.shape[1]), oof.ravel())
    train = matthews_corrcoef(y, [vote(values) for values in infold])
    fit, held = plan['fit_positions'], plan['holdout_positions']
    stress_model = RandomForestClassifier(**params).fit(X[fit], y[fit])
    stress = matthews_corrcoef(y[held], stress_model.predict(X[held]))
    gap = np.exp(-max(0., train-cv)/.3)
    return cv, stress, .6*cv + .2*stress + .2*(2*gap-1)


@reproducible
def test_real_api_model_screen_reuses_plan_across_models_and_pfi(tmp_path):
    X, y = _pool()
    frame = pd.DataFrame(X, columns=[f'x{i}' for i in range(X.shape[1])])
    frame['Name'] = [f'row-{i:03}' for i in range(len(y))]
    model = RobertModel(checkml=False, problem_type='clas', names='Name', workdir=tmp_path,
                        model=['LOGISTIC', 'RF'], all_models=True,
                        init_points=1, n_iter=0, kfold=3, repeat_kfolds=2,
                        pfi_epochs=1, pfi_max=2, corr_filter_x=False,
                        rfecv_filter=False, seed=17)
    model.fit(frame, pd.Series(y, name='target'))
    plans = []
    for path in (tmp_path / 'GENERATE/Raw_data').rglob('*.csv'):
        if path.name.endswith('_db.csv'):
            continue
        params = pd.read_csv(path).iloc[0]
        plan = json.loads(params.classification_validation)
        plans.append(plan)
        assert plan['pool_size'] == 48
        if params.model == 'RF':
            from robert._internal._rf_objective import RF_WEIGHTS, PROTOCOL
            assert params.optimization_protocol == PROTOCOL
            assert json.loads(params.objective_weights) == list(RF_WEIGHTS)
            database = pd.read_csv(path.with_name(path.stem + '_db.csv'))
            cv, stress, objective = _saved_rf_objective(database, params, plan)
            assert params.ordinary_cv_score == pytest.approx(cv, abs=1e-12)
            assert params.leverage_score == pytest.approx(stress, abs=1e-12)
            assert params.combined_mcc == pytest.approx(objective, abs=1e-12)
        else:
            assert params.combined_mcc == pytest.approx((params.ordinary_cv_score+params.leverage_score)/2)
    assert len(plans) == 4
    assert all(plan == plans[0] for plan in plans)
    logs = '\n'.join(path.read_text(encoding='utf-8') for path in (tmp_path / 'VERIFY').glob('*data.dat'))
    assert 'Leverage validation :' in logs
    assert '- Sorted CV :' not in logs
    assert model.predict(frame.iloc[:3]).shape == (3,)
