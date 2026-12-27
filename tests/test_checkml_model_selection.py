"""Explicit CLI selections must reach CheckML instead of its MVL fallback."""
import sys
from types import SimpleNamespace

import pytest
import robert.utils as utils


@pytest.mark.parametrize('selection', ['NN', '[NN]', "['NN']", '"NN"'])
@pytest.mark.parametrize('problem,expected', [('reg', 'MLPRegressor'), ('clas', 'MLPClassifier')])
def test_cli_accepts_bare_and_bracketed_models(monkeypatch, selection, problem, expected):
    monkeypatch.setattr(sys, 'argv', ['checkml', '--checkml', '--model', selection, '--type', problem])
    captured = {}
    def load(options, module):
        captured.update(options)
        return SimpleNamespace(**options, ml_workers_requested=1)
    monkeypatch.setattr(utils, 'load_variables', load)
    args = utils.command_line_args('command', None)
    assert args.eval_model == expected
    assert captured['model'] == ['NN']


@pytest.mark.parametrize('selection,expected', [('RF', 'RandomForestRegressor'), ('GB', 'GradientBoostingRegressor'),
    ('GP', 'GaussianProcessRegressor'), ('ADAB', 'AdaBoostRegressor'), ('RIDGE', 'Ridge'),
    ('LOGISTIC', 'LogisticRegression'), ('MVL', 'MVL'), ('HistGradientBoostingRegressor', 'HistGradientBoostingRegressor')])
def test_shortcuts_and_exact_class_names(selection, expected):
    assert utils.checkml_model_name(selection, 'reg') == expected


@pytest.mark.parametrize('arguments', [['--unknown_option', 'x'], ['--csv_n', 'x.csv'],
    ['stray', '--unknown_option', 'x'], ['--csv_name', 'x.csv', 'stray']])
def test_unknown_options_and_stray_arguments_stop_before_workflow(monkeypatch, capsys, arguments):
    monkeypatch.setattr(sys, 'argv', ['checkml', '--checkml', *arguments])
    with pytest.raises(SystemExit) as failure:
        utils.command_line_args('command', None)
    assert failure.value.code != 0
    assert 'Error:' in capsys.readouterr().err


def test_multiple_models_are_rejected_for_checkml(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['checkml', '--checkml', '--model', '[NN,RF]'])
    with pytest.raises(ValueError, match='exactly one model'):
        utils.command_line_args('command', None)


def test_generate_keeps_its_multiple_model_selection(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['robert', '--generate', '--model', '[NN,RF]'])
    monkeypatch.setattr(utils, 'load_variables', lambda options, _: SimpleNamespace(**options, ml_workers_requested=1))
    args = utils.command_line_args('command', None)
    assert args.model == ['NN', 'RF']
    assert not hasattr(args, 'eval_model')
