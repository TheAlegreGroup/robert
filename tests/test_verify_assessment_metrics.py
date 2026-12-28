"""Verification/report scores must not depend on the optimization metric's name."""

import importlib
import json
from types import SimpleNamespace
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from checkml.report import report
from checkml.report_utils import adv_flawed, get_verify_scores
from robert.verify import verify


OBJECTIVES = [('reg', metric) for metric in ('rmse', 'mae', 'r2')] + [
    ('clas', metric) for metric in ('mcc', 'acc', 'f1')
]


@pytest.mark.parametrize(('problem_type', 'objective'), OBJECTIVES)
def test_verify_assesses_saved_models_with_canonical_metrics(tmp_path, monkeypatch, problem_type, objective):
    """Use actual fits/CV and the saved-model loader, without PDF or image rendering."""
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module('robert.verify')
    monkeypatch.setattr(module, 'plot_metrics', lambda *args, **kwargs: '')
    folder = tmp_path / 'model'
    folder.mkdir()
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 2))
    y = 2*x[:, 0] + x[:, 1] + rng.normal(0, .1, 40)
    if problem_type == 'clas':
        y = (y > np.median(y)).astype(int)
    database = pd.DataFrame(x, columns=['x1', 'x2'])
    database['target'] = y
    database['Name'] = [f'mol-{i:02}' for i in range(40)]
    database['Set'] = ['Test' if i % 5 == 0 else 'Training' for i in range(40)]
    database.to_csv(folder / 'model_db.csv', index=False)
    model_data = {
        'model': 'MVL' if problem_type == 'reg' else 'LogisticRegression',
        'params': json.dumps({} if problem_type == 'reg' else {'max_iter': 1000}),
        'type': problem_type, 'error_type': objective, 'seed': 0,
        'kfold': 3, 'repeat_kfolds': 2, 'names': 'Name', 'y': 'target',
        'X_descriptors': json.dumps(['x1', 'x2']),
    }
    params_path = folder / 'model.csv'
    pd.DataFrame([model_data]).to_csv(params_path, index=False)
    original_params = params_path.read_bytes()
    original_database = (folder / 'model_db.csv').read_bytes()

    verify(params_dir=str(folder), type=problem_type, all_models=False)

    lines = (tmp_path / 'VERIFY/VERIFY_data.dat').read_text(encoding='utf-8').splitlines()
    canonical = 'RMSE' if problem_type == 'reg' else 'MCC'
    summary = next(line for line in lines if f'Original {canonical} (' in line)
    # Calculate an independent repeated-CV reference, ensuring values are really
    # RMSE/MCC rather than the optimization metric under a renamed heading.
    training = database['Set'].eq('Training').to_numpy()
    x_train = StandardScaler().fit_transform(x[training])
    y_train = y[training]
    observed, predicted = [], []
    for repeat in range(2):
        cv_type = KFold if problem_type == 'reg' else StratifiedKFold
        cv = cv_type(3, shuffle=True, random_state=repeat)
        for train, valid in cv.split(x_train, y_train):
            estimator = (LinearRegression() if problem_type == 'reg'
                         else LogisticRegression(max_iter=1000, random_state=0))
            estimator.fit(x_train[train], y_train[train])
            observed.extend(y_train[valid])
            predicted.extend(estimator.predict(x_train[valid]))
    expected = (np.sqrt(np.mean((np.array(observed) - predicted)**2)) if problem_type == 'reg'
                else matthews_corrcoef(observed, predicted))
    assert float(summary.split(') ')[1].split()[0]) == pytest.approx(float(f'{expected:.2g}'))
    if objective.upper() != canonical:
        assert any(f'optimization objective: {objective.upper()}' in line for line in lines)
        assert not any(f'Original {objective.upper()} (' in line for line in lines)
    # VERIFY must not change the stored optimization objective or data partitions.
    assert params_path.read_bytes() == original_params
    assert (folder / 'model_db.csv').read_bytes() == original_database
    stored = json.loads((tmp_path / 'VERIFY/randomization_diagnostics.json').read_text(encoding='utf-8'))
    controls = stored['models']['best']['custom']
    assert controls['seeds'] == [0, 1, 2, 3, 4]
    assert controls['metric'] == canonical.lower()
    assert controls['cv_score'] == pytest.approx(expected)
    for kind in ('x_shuffle', 'y_shuffle'):
        measured = controls[kind]
        assert len(measured['values']) == 5
        assert measured['mean'] == pytest.approx(np.mean(measured['values']))
        assert measured['sd'] == pytest.approx(np.std(measured['values'], ddof=1))
        assert measured['scored'] == (kind == 'y_shuffle')


def _legacy_log(problem_type, objective, suffix, cv_score=None, **overrides):
    messages = []
    runner = object.__new__(verify)
    runner.args = SimpleNamespace(log=SimpleNamespace(write=messages.append))
    lower_is_better = objective in ('rmse', 'mae')
    if cv_score is None:
        cv_score = 10. if lower_is_better else .8
    values = {
        'error_type': objective, 'CV_score': cv_score, 'y_mean': cv_score,
        'y_shuffle': 1.3*cv_score if lower_is_better else cv_score - .3*abs(cv_score),
        'onehot': 1.6*cv_score if lower_is_better else cv_score - .6*abs(cv_score),
        'cluster': cv_score, 'cluster_skipped': problem_type == 'clas', 'mvl_hide': True,
        'r2_train_sorted_CV': [.8]*5, 'mae_train_sorted_CV': [9.]*5,
        'rmse_train_sorted_CV': [1., 2., 3., 4., 5.],
        'acc_train_sorted_CV': [.9]*5, 'f1_train_sorted_CV': [.7]*5,
        'mcc_train_sorted_CV': [.6]*5,
    }
    values.update(overrides)
    outcomes, values, _ = runner.analyze_tests(values)
    marker = '------- (No PFI) -------' if suffix == 'No PFI' else '------- with PFI filter -------'
    runner.print_verify(outcomes, values, marker, {'type': problem_type, 'repeat_kfolds': 10, 'kfold': 5})
    return '\n'.join(messages).splitlines()


def _boundary_scores(suffix):
    return {f'{key}_{suffix}': value for key, value in {
        'y_range': 10., 'scaled_rmse_low': 10., 'scaled_rmse_high': 10.,
        'crossing_low': 1., 'crossing_high': 1.,
        'scaled_rmse_bottom80': 10., 'scaled_rmse_top80': 10.,
    }.items()}


@pytest.mark.parametrize(('problem_type', 'objective'), OBJECTIVES)
@pytest.mark.parametrize('suffix', ['No PFI', 'PFI'])
def test_report_reads_all_legacy_objectives_and_preserves_metric_direction(problem_type, objective, suffix):
    lines = _legacy_log(problem_type, objective, suffix)
    scores = get_verify_scores(lines, suffix, problem_type, _boundary_scores(suffix))
    assert scores[f'failed_tests_{suffix}'] == (1 if problem_type == 'reg' else 0)
    assert scores[f'unclear_tests_{suffix}'] == 1
    assert scores[f'flawed_mod_score_{suffix}'] == (-3 if problem_type == 'reg' else -1)
    assert scores[f'flawed_metric_{suffix}'] == objective
    direction = 'increase' if objective in ('rmse', 'mae') else 'decrease'
    assert f'{objective.upper()} {direction}' in unquote(adv_flawed(suffix, scores, '', problem_type))
    if problem_type == 'reg':
        # Sorted-CV arrays and boundary scores always use actual RMSE, including
        # when the flawed-model tests in the old log used MAE or R2.
        assert scores[f'scaled_rmse_sorted_{suffix}'] == [10., 20., 30., 40., 50.]
        assert scores[f'sorted_cv_low_score_{suffix}'] == 2.
        assert scores[f'sorted_cv_high_score_{suffix}'] == 2.
        assert scores[f'degradation_score_{suffix}'] == 2.
    else:
        assert scores[f'scaled_mcc_sorted_{suffix}'] == [.6]*5


def test_report_keeps_legacy_pfi_results_separate():
    lines = _legacy_log('reg', 'mae', 'No PFI') + _legacy_log('reg', 'r2', 'PFI')
    scores = _boundary_scores('No PFI') | _boundary_scores('PFI')
    for suffix in ('No PFI', 'PFI'):
        get_verify_scores(lines, suffix, 'reg', scores)
        assert scores[f'failed_tests_{suffix}'] == 1
        assert scores[f'flawed_mod_score_{suffix}'] == -3
    assert scores['flawed_metric_No PFI'] == 'mae'
    assert scores['flawed_metric_PFI'] == 'r2'


@pytest.mark.parametrize(('problem_type', 'objective'), OBJECTIVES)
@pytest.mark.parametrize('suffix', ['No PFI', 'PFI'])
def test_constant_baseline_never_changes_penalties_or_flawed_failure_counts(problem_type, objective, suffix):
    reference = None
    for baseline in (-100., 0., .5, 10., 1000.):
        lines = _legacy_log(problem_type, objective, suffix, y_mean=baseline)
        current = get_verify_scores(lines, suffix, problem_type, _boundary_scores(suffix))
        if reference is None:
            reference = current
        assert current == reference
        assert any('y_mean:' in line and 'not scored' in line for line in lines)


@pytest.mark.parametrize(('problem_type', 'objective'), [('reg', 'r2'), ('clas', 'mcc')])
def test_negative_legacy_metrics_keep_the_degradation_direction(problem_type, objective):
    lines = _legacy_log(problem_type, objective, 'No PFI', cv_score=-.8)
    scores = get_verify_scores(lines, 'No PFI', problem_type, _boundary_scores('No PFI'))
    assert scores['failed_tests_No PFI'] == (1 if problem_type == 'reg' else 0)
    assert scores['unclear_tests_No PFI'] == 1
    assert scores['flawed_mod_score_No PFI'] == (-3 if problem_type == 'reg' else -1)


@pytest.mark.parametrize('suffix', ['No PFI', 'PFI'])
@pytest.mark.parametrize('baseline', [-.7, 0., .7])
@pytest.mark.parametrize('skip', ['none', 'binary', 'constant'])
def test_zero_cv_mcc_penalizes_every_applicable_test_regardless_of_its_result(suffix, baseline, skip):
    lines = _legacy_log('clas', 'mcc', suffix, cv_score=0.,
                        y_mean=baseline, y_shuffle=baseline, onehot=baseline,
                        onehot_skipped=skip != 'none',
                        onehot_binary_descs=['x1'] if skip == 'binary' else [])
    scores = get_verify_scores(lines, suffix, 'clas', _boundary_scores(suffix))
    applicable = 2 if skip == 'none' else 1
    assert scores[f'flawed_mod_score_{suffix}'] == -2 * applicable
    assert scores[f'flawed_zero_mcc_{suffix}'] is True
    # Baseline metrics and diagnostic statuses remain actual observations;
    # even tests marked PASSED receive the explicitly requested fixed penalty.
    assert scores[f'failed_tests_{suffix}'] == (applicable if baseline >= 0 else 0)
    assert sum('scoring penalty = -2 (zero CV MCC)' in line for line in lines) == applicable
    if skip != 'none':
        assert any('onehot: N/A' in line for line in lines)
    assert any('cluster: N/A' in line for line in lines)
    assert 'regardless of its result' in unquote(adv_flawed(suffix, scores, '', 'clas'))


@pytest.mark.parametrize('cv_score', [-1e-6, 1e-6])
def test_zero_mcc_rule_does_not_apply_to_nonzero_mcc(cv_score):
    lines = _legacy_log('clas', 'mcc', 'No PFI', cv_score=cv_score,
                        y_mean=-1., y_shuffle=-1., onehot=-1.)
    scores = get_verify_scores(lines, 'No PFI', 'clas', {})
    assert scores['flawed_mod_score_No PFI'] == 0.
    assert 'flawed_zero_mcc_No PFI' not in scores


@pytest.mark.parametrize(('problem_type', 'objective'), [
    ('reg', 'rmse'), ('reg', 'mae'), ('reg', 'r2'), ('clas', 'acc'), ('clas', 'f1'),
])
def test_other_zero_metrics_keep_the_existing_relative_penalty_policy(problem_type, objective):
    lines = _legacy_log(problem_type, objective, 'No PFI', cv_score=0.)
    scores = get_verify_scores(lines, 'No PFI', problem_type, _boundary_scores('No PFI'))
    assert scores['flawed_mod_score_No PFI'] == 0.
    assert 'flawed_zero_mcc_No PFI' not in scores


@pytest.mark.parametrize('binary_descriptor,expected_flawed,expected_total', [(False, -4., 2.), (True, -2., 4.)])
def test_real_imbalanced_checkml_majority_baseline_uses_zero_mcc_penalties(
        tmp_path, monkeypatch, binary_descriptor, expected_flawed, expected_total):
    from sklearn.dummy import DummyClassifier
    from checkml import checkml

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(100, 2))
    if binary_descriptor:
        matrix[:, 1] = np.arange(100) % 2
    labels = np.array([0]*10 + [1]*90)
    frame = pd.DataFrame(matrix, columns=['x1', 'x2'])
    frame['Name'] = [f'row-{index:03}' for index in range(100)]
    frame['target'] = labels
    frame.to_csv('imbalanced.csv', index=False)
    assessed = checkml(csv_name='imbalanced.csv', names='Name', y='target', type='clas',
                       model_obj=DummyClassifier(strategy='most_frequent').fit(matrix, labels),
                       output_mode='scores' if binary_descriptor else 'full',
                       explanations=not binary_descriptor, ml_workers=1)

    assert assessed.score_available is True
    assert assessed.subscores.flawed == expected_flawed
    assert assessed.score_interpolation == expected_total
    assert assessed.subscores.cv == assessed.subscores.test == 0.
    assert 'CV MCC is zero (Section B.1)' in assessed.warnings.severe
    assert 'No meaningful improvement over the constant baseline (Section B.1)' in assessed.warnings.severe
    assert 'Some tests are close to the thresholds (Section B.1)' not in assessed.warnings.moderate
    payload = json.loads((tmp_path / 'CHECKML/checkml_results.json').read_text(encoding='utf-8'))
    result = payload['No PFI']
    assert result == assessed.results['No PFI'].to_dict()
    assert result['raw']['flawed_zero_mcc'] is True
    assert result['subscores']['flawed'] == expected_flawed
    assert result['score_interpolation'] == expected_total
    if not binary_descriptor:
        import pymupdf

        with pymupdf.open(assessed.pdf) as pdf:
            text = ' '.join(' '.join(page.get_text() for page in pdf).split())
            assert 'CV MCC is zero' in text
            assert 'No meaningful improvement over the constant baseline' in text


@pytest.mark.parametrize('objective', ['rmse', 'mae', 'r2'])
def test_legacy_cluster_warnings_are_recognized(tmp_path, monkeypatch, objective):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'PREDICT').mkdir()
    (tmp_path / 'PREDICT/PREDICT_data.dat').write_text('', encoding='utf-8')
    renderer = object.__new__(report)
    renderer.model_suffix = ''
    lines = _legacy_log('reg', objective, 'PFI')
    warnings = renderer.get_warning_lines('reg', lines)
    assert warnings['cluster_test_failed_PFI'] is True
    assert warnings['cluster_test_failed_No PFI'] is False
