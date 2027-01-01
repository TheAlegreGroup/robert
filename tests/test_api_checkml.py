"""CheckML selection survives estimator parameter routing and worker results."""

import importlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from robert import RobertModel


def test_checkml_runs_by_default_and_scores_only_requires_opt_out():
    assert RobertModel().get_params()['checkml'] is True
    with pytest.raises(ValueError, match="checkml=True requires output_mode='full'"):
        RobertModel(output_mode='scores')
    assert RobertModel(checkml=False, output_mode='scores').checkml is False


@pytest.mark.parametrize('enabled', [False, True])
def test_checkml_is_a_cloneable_api_parameter(enabled):
    model = RobertModel(checkml=enabled)
    assert model.get_params()['checkml'] is enabled
    assert 'report' not in model.get_params()
    copied = clone(model)
    assert copied.checkml is enabled
    copied.set_params(checkml=not enabled)
    assert copied.get_params()['checkml'] is not enabled
    assert model.checkml is enabled


@pytest.mark.parametrize('value', [None, 1, 'True'])
def test_checkml_requires_a_boolean(value):
    with pytest.raises(TypeError, match='checkml must be True or False'):
        RobertModel(checkml=value)


def test_old_api_option_explains_the_checkml_rename():
    with pytest.raises(ValueError, match="renamed to 'checkml'"):
        RobertModel(**{'report': True})


def test_checkml_documents_require_full_output():
    with pytest.raises(ValueError, match="checkml=True requires output_mode='full'"):
        RobertModel(checkml=True, output_mode='scores')


@pytest.mark.parametrize(('enabled', 'mode'), [(False, 'full'), (True, 'full'), (False, 'scores')])
def test_fit_routes_checkml_separately_and_exposes_its_results(tmp_path, monkeypatch, enabled, mode):
    api = importlib.import_module('robert.api')
    model = RobertModel(checkml=enabled, output_mode=mode, workdir=tmp_path/'run')
    results = {'MVL': {'No PFI': object()}} if enabled or mode == 'scores' else None

    def discover(**options):
        assert options['checkml'] is enabled
        assert 'report' not in options
        # CheckML selection must not enable fixed-feature mode inside CURATE.
        assert not options['options'].get('checkml', False)
        return dict(encoder=SimpleNamespace(feature_names_in_=['x']),
                    checkml_results=results, retained_models={})

    monkeypatch.setattr(api, '_run_discovery', discover)
    monkeypatch.setattr(model, '_retain_fitted_model',
                        lambda *args: setattr(model, 'filter_mode_', model.filter_mode))
    monkeypatch.setattr(model, '_fit_cv_models', lambda: None)
    model.fit(pd.DataFrame({'x': [1., 2., 3.]}), np.array([2., 4., 6.]))
    assert model.is_fitted_
    if enabled:
        assert model.checkml_results_ is results
    else:
        assert not hasattr(model, 'checkml_results_')
    if results is not None:
        assert model.evaluation_results_ is results
    else:
        assert not hasattr(model, 'evaluation_results_')
    assert not hasattr(model, 'report_results_')
