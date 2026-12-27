"""CV checks use the evaluated pool, with stratification in selection and scoring."""

from types import SimpleNamespace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold

from robert import utils
from robert._internal._cv import make_cv, validate_cv
from robert._internal._errors import RobertError
from robert._internal.argument_parser import set_options


@pytest.mark.parametrize('kind,y,folds', [('reg', range(4), 5), ('clas', [0]*3+[1]*3, 5)])
def test_incompatible_actual_pool_has_actionable_error(kind, y, folds):
    with pytest.raises(RobertError, match='Lower kfold'):
        validate_cv(y, kind, folds)


@pytest.mark.parametrize('kind,y', [('reg', range(4)), ('clas', [0, 0, 1, 1])])
def test_small_feasible_pools_are_not_rejected_by_a_fixed_five_row_rule(kind, y):
    assert len(list(make_cv(y, kind, 2, repeats=None).split(np.zeros((4, 1)), y))) == 2


def test_feasibility_is_checked_after_the_internal_test_split():
    X = pd.DataFrame({'x': range(10)})
    y = pd.Series([0]*5+[1]*5, name='y')
    frame = X.assign(y=y, names=[f'row-{i}' for i in range(10)])
    owner = SimpleNamespace(args=set_options(dict(type='clas', kfold=5, repeat_kfolds=1)))
    # Full data satisfy k=5, but removing two rows of each class leaves only three.
    validate_cv(y, 'clas', 5)
    with pytest.raises(RobertError, match='Training pool after the test split.*counts are'):
        utils.prepare_sets(owner, frame, X, y, [0, 1, 5, 6], 'names', None, None, None)


def test_feature_importance_scoring_is_stratified(monkeypatch):
    y = np.array([0]*30+[1]*6)
    X = pd.DataFrame({'x': np.arange(len(y))})
    seen = []

    def score(estimator, X, y, scoring, cv, error_score):
        assert isinstance(cv, RepeatedStratifiedKFold)
        assert error_score == 'raise'
        for train, valid in cv.split(X, y):
            assert np.bincount(y[valid]).tolist() == [10, 2]
            assert len(np.unique(y[train])) == 2
        seen.append(True)
        return np.array([0.3]*6)

    monkeypatch.setattr(utils, 'cross_val_score', score)
    owner = SimpleNamespace(args=SimpleNamespace(kfold=3, repeat_kfolds=2, seed=7))
    result = utils.scoring_n_score(owner, {'type': 'clas', 'error_type': 'mcc'},
                                   {'X_train_scaled': X, 'y_train': y}, LogisticRegression())
    assert result[1] == pytest.approx(.3)
    assert seen


def test_repeated_regression_partitions_are_unchanged():
    y = np.arange(20)
    actual = make_cv(y, 'reg', 4, repeats=2, random_state=17)
    expected = RepeatedKFold(n_splits=4, n_repeats=2, random_state=17)
    for pair, reference in zip(actual.split(y), expected.split(y)):
        for positions, previous in zip(pair, reference):
            np.testing.assert_array_equal(positions, previous)


@pytest.mark.parametrize('folds,repeats', [(1, 1), (2, 0), (2.5, 1), (True, 1)])
def test_invalid_cv_options_are_rejected(folds, repeats):
    with pytest.raises(RobertError, match='must be'):
        validate_cv(range(20), 'reg', folds, repeats)


def test_cli_rejects_post_split_class_counts_without_replacing_prior_results(tmp_path):
    frame = pd.DataFrame({'name': [f'row-{i}' for i in range(10)], 'x': np.arange(10.),
                          'y': [0]*5+[1]*5})
    frame.to_csv(tmp_path / 'input.csv', index=False)
    previous = tmp_path / 'GENERATE/prior_results.txt'
    previous.parent.mkdir()
    previous.write_text('keep this completed run')
    environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run([sys.executable, '-m', 'robert', '--generate', '--csv_name', 'input.csv',
                             '--names', 'name', '--y', 'y', '--type', 'clas', '--model', '[LOGISTIC]',
                             '--kfold', '5', '--repeat_kfolds', '1'], cwd=tmp_path,
                            env=environment, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Training pool after the test split' in result.stdout + result.stderr
    assert 'Lower kfold' in result.stdout + result.stderr
    assert previous.read_text() == 'keep this completed run'


def test_real_classification_rfecv_uses_stratified_folds(tmp_path, monkeypatch):
    from robert.curate import curate

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(59)
    frame = pd.DataFrame(rng.normal(size=(24, 10)), columns=[f'x{i}' for i in range(10)])
    frame['name'] = [f'row-{i:02}' for i in range(24)]
    frame['y'] = [0]*16+[1]*8
    frame.to_csv('input.csv', index=False)
    original = utils.RFECV
    seen = []

    def selection(*args, **kwargs):
        assert isinstance(kwargs['cv'], RepeatedStratifiedKFold)
        for train, valid in kwargs['cv'].split(frame, frame.y):
            assert sorted(frame.y.iloc[valid].value_counts()) == [2, 4]
        seen.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(utils, 'RFECV', selection)
    curate(csv_name='input.csv', names='name', y='y', type='clas', model=['RF'],
           kfold=4, repeat_kfolds=1, corr_filter_x=False, corr_filter_y=False)
    assert seen
