"""Strict argument routing and discovery that leaves the caller's directory alone."""

import importlib
from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd
import pytest

from robert import RobertModel
from robert._internal._errors import RobertError


@pytest.mark.parametrize('name', ['kfoldd', 'sampl_weight', 'unknown_option'])
def test_constructor_and_set_params_reject_misspellings(name):
    with pytest.raises(ValueError, match='Unknown ROBERT option'):
        RobertModel(**{name: 3})
    with pytest.raises(ValueError, match='Unknown ROBERT option'):
        RobertModel().set_params(**{name: 3})


@pytest.mark.parametrize('arguments', [{'sampl_weight': None}, {'foo': []}, {'sample_weight': []},
                                      {'sample_weight': np.ones(3)}])
def test_unknown_or_nonempty_fit_arguments_are_never_discarded(tmp_path, arguments):
    model = RobertModel(workdir=tmp_path / 'unused')
    with pytest.raises(TypeError, match='Unsupported fit argument'):
        model.fit(np.ones((3, 1)), np.arange(3), **arguments)
    assert not model.workdir_.exists()


def test_failed_argument_validation_preserves_a_previously_fitted_estimator(tmp_path):
    model = RobertModel(workdir=tmp_path / 'unused')
    model.is_fitted_ = True
    model.estimator_ = 'sentinel'
    with pytest.raises(TypeError, match='Unsupported fit argument'):
        model.fit(np.ones((3, 1)), np.arange(3), sample_weight=[1, 1, 1])
    assert model.is_fitted_ and model.estimator_ == 'sentinel'


def test_real_fit_never_changes_parent_cwd_or_calls_os_chdir(tmp_path, monkeypatch):
    api = importlib.import_module('robert.api')
    original = Path.cwd()
    observations = []
    stop = threading.Event()
    def observe():
        while not stop.is_set():
            observations.append(Path.cwd())
            time.sleep(.005)
    monitor = threading.Thread(target=observe)
    def forbidden(*args, **kwargs):
        raise AssertionError('fit must not change the caller process directory')
    monkeypatch.setattr(api.os, 'chdir', forbidden)
    X = pd.DataFrame({'x': np.arange(30.), 'z': np.sin(np.arange(30.))})
    y = pd.Series(2*X.x+X.z, name='response')
    model = RobertModel(checkml=False, model=['MVL'], filter_mode='no_pfi', pfi_filter=False,
                        rfecv_filter=False, kfold=3, repeat_kfolds=1,
                        workdir=tmp_path / 'output')
    monitor.start()
    try:
        model.fit(X, y, sample_weight=None)
    finally:
        stop.set()
        monitor.join()
    assert model.is_fitted_
    assert observations and set(observations) == {original}
    assert Path.cwd() == original
    assert np.isfinite(model.predict(X)).all()
    assert (model.workdir_ / '_robert_fit.log').is_file()


def test_real_worker_failure_restores_outputs_and_keeps_diagnostic_log(tmp_path):
    prior = tmp_path / 'GENERATE/prior_results.txt'
    prior.parent.mkdir()
    prior.write_text('completed output')
    model = RobertModel(problem_type='clas', model=['LOGISTIC'], workdir=tmp_path,
                        rfecv_filter=False, kfold=5, repeat_kfolds=1)
    with pytest.raises(RobertError, match='Lower kfold'):
        model.fit(np.arange(10.).reshape(-1, 1), np.array([0, 1]*5))
    assert prior.read_text() == 'completed output'
    assert not model.is_fitted_
    assert 'Lower kfold' in (tmp_path / '_robert_fit.log').read_text(encoding='utf-8')
