"""Independent checks of the five-control statistics, scope and report scoring."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import root_mean_squared_error, matthews_corrcoef
from sklearn.model_selection import KFold, StratifiedKFold

from robert._internal._randomization import RANDOMIZATION_SEEDS, evaluate_control, randomized_data
from test_verify_assessment_metrics import _legacy_log, _boundary_scores
from checkml.report_utils import get_verify_scores


def data_pool():
    rng = np.random.default_rng(42)
    raw = pd.DataFrame(rng.normal(size=(40, 3)), columns=['a', 'b', 'c'], index=range(100, 140))
    return {'X_train': raw, 'X_train_scaled': raw / 2,
            'y_train': pd.Series(2 * raw.a + raw.b, index=raw.index),
            'X_test_scaled': raw.iloc[:4].copy(), 'y_test': raw.a.iloc[:4].copy()}


@pytest.mark.parametrize('kind', ['x_shuffle', 'y_shuffle'])
def test_randomization_preserves_inputs_marginals_and_holdouts(kind):
    data = data_pool()
    original = {key: value.copy(deep=True) for key, value in data.items()}
    result = randomized_data(data, kind, RANDOMIZATION_SEEDS[0])
    for key in data:
        assert data[key].equals(original[key])
        assert result[key].index.equals(original[key].index)
    assert result['X_test_scaled'].equals(original['X_test_scaled'])
    assert result['y_test'].equals(original['y_test'])
    if kind == 'x_shuffle':
        assert result['y_train'].equals(original['y_train'])
        assert not result['X_train'].equals(original['X_train'])
        np.testing.assert_array_equal(result['X_train_scaled'], result['X_train'] / 2)
        for column in result['X_train']:
            np.testing.assert_array_equal(np.sort(result['X_train'][column]), np.sort(original['X_train'][column]))
        # Independent columns must not all follow the same row permutation.
        orders = [original['X_train'][c].tolist() for c in original['X_train']]
        indices = [[orders[i].index(v) for v in result['X_train'][c]]
                   for i, c in enumerate(original['X_train'])]
        assert indices[0] != indices[1]
    else:
        assert result['X_train'].equals(original['X_train'])
        np.testing.assert_array_equal(np.sort(result['y_train']), np.sort(original['y_train']))
        assert not result['y_train'].equals(original['y_train'])


@pytest.mark.parametrize('problem', ['reg', 'clas'])
@pytest.mark.parametrize('kind', ['x_shuffle', 'y_shuffle'])
def test_control_metrics_match_independent_repeated_cv(problem, kind):
    data = data_pool()
    if problem == 'clas':
        data['y_train'] = (data['y_train'] > data['y_train'].median()).astype(int)
    model_data = dict(model='MVL' if problem == 'reg' else 'LogisticRegression',
                      params={} if problem == 'reg' else {'max_iter': 1000},
                      type=problem, error_type='rmse' if problem == 'reg' else 'mcc',
                      seed=0, kfold=4, repeat_kfolds=2)
    measured = evaluate_control(SimpleNamespace(args=SimpleNamespace(ml_workers=1, type=problem)), data, model_data, kind)
    expected = []
    for seed in (0, 1, 2, 3, 4):
        rng = np.random.default_rng(seed)
        matrix = data['X_train_scaled'].to_numpy().copy()
        y = data['y_train'].to_numpy().copy()
        if kind == 'y_shuffle':
            y = y[rng.permutation(len(y))]
        else:
            for col in range(matrix.shape[1]):
                matrix[:, col] = matrix[rng.permutation(len(y)), col]
        predictions = np.empty((len(y), 2))
        for repeat in range(2):
            splitter = (KFold if problem == 'reg' else StratifiedKFold)(4, shuffle=True, random_state=repeat)
            for fit, hold in splitter.split(matrix, y):
                estimator = LinearRegression() if problem == 'reg' else LogisticRegression(max_iter=1000, random_state=0)
                predictions[hold, repeat] = estimator.fit(matrix[fit], y[fit]).predict(matrix[hold])
        metric = root_mean_squared_error if problem == 'reg' else matthews_corrcoef
        expected.append(metric(np.repeat(y, 2), predictions.ravel()))
    np.testing.assert_allclose(measured['values'], expected, atol=1e-12)
    assert measured['mean'] == pytest.approx(np.mean(expected))
    assert measured['sd'] == pytest.approx(np.std(expected, ddof=1))
    assert len(measured['values']) == 5


@pytest.mark.parametrize('problem,metric,cv,mean', [('reg', 'rmse', 10., 13.1234),
                                                  ('clas', 'mcc', .8, .550128),
                                                  ('clas', 'mcc', -.8, -1.049872)])
@pytest.mark.parametrize('suffix', ['No PFI', 'PFI'])
def test_exact_mean_scored_once_and_x_baseline_never_scored(problem, metric, cv, mean, suffix):
    # Deliberately round the display percentage away from the precise stored mean.
    lines = _legacy_log(problem, metric, suffix, cv_score=cv, y_shuffle=mean,
                        onehot_skipped=True, cluster_skipped=True)
    # If REPORT accidentally uses the display text, this would incur -2 instead.
    import re
    lines = [re.sub(r'[-+\d.]+% difference\.', '0% difference.', line)
             if 'y_shuffle:' in line else line for line in lines]
    controls = dict(seeds=list(RANDOMIZATION_SEEDS), metric=metric, cv_score=cv,
                    y_shuffle=dict(mean=mean, sd=.1, values=[mean-.1, mean-.1, mean, mean+.1, mean+.1], scored=True))
    for xmean in (-1000., 0., 1000.):
        controls['x_shuffle'] = dict(mean=xmean, sd=10., values=[xmean]*5, scored=False)
        result = get_verify_scores(lines + ['- Randomization controls: ' + json.dumps(controls)],
                                   suffix, problem, _boundary_scores(suffix))
        degradation = ((mean/cv-1) if metric == 'rmse' else (cv-mean)/abs(cv))*100
        assert result[f'flawed_mod_score_{suffix}'] == pytest.approx(round(np.clip((degradation-45)/15, -2, 0), 1))
        assert result[f'randomization_controls_{suffix}'] == controls
        assert result[f'failed_tests_{suffix}'] == 0


def test_nonfinite_draw_cannot_be_dropped_or_reported_as_a_pass(monkeypatch):
    from robert import utils
    from robert._internal._errors import RobertError
    model_data = dict(model='MVL', params={}, type='reg', error_type='rmse', seed=0, kfold=4, repeat_kfolds=2)
    actual = utils.get_prediction_results
    draws = []

    def measured(*args):
        draws.append(len(draws))
        return (0., 0., float('nan')) if len(draws) == 3 else actual(*args)

    monkeypatch.setattr(utils, 'get_prediction_results', measured)
    with pytest.raises(RobertError, match='seed 2: nonfinite RMSE'):
        evaluate_control(SimpleNamespace(args=SimpleNamespace(ml_workers=1, type='reg')), data_pool(), model_data, 'x_shuffle')
    assert len(draws) == 3
