"""CheckML reports trained models and evaluates supplied models through one CLI stage."""

import importlib
from types import ModuleType, SimpleNamespace
import sys

import pytest

from robert._internal.argument_parser import set_options


@pytest.fixture
def workflow(monkeypatch, tmp_path):
    module = importlib.import_module('robert.robert')
    events = []

    def stage(name):
        def run(**options):
            events.append((name, dict(options)))
        return run

    for name in ('curate', 'generate', 'verify', 'predict', 'aqme'):
        monkeypatch.setattr(module, name, stage(name))
    monkeypatch.setattr(module, 'missing_inputs', lambda args, *a, **k: args)
    monkeypatch.setattr(module, 'set_aqme_args', lambda args: args)
    package = ModuleType('checkml')
    package.__path__ = []
    package.checkml = stage('evaluate')
    renderer = ModuleType('checkml.report')
    renderer.report = stage('checkml')
    package.report = renderer
    monkeypatch.setitem(sys.modules, 'checkml', package)
    monkeypatch.setitem(sys.modules, 'checkml.report', renderer)
    monkeypatch.chdir(tmp_path)
    return SimpleNamespace(module=module, events=events)


def test_full_workflow_finishes_with_checkml_on_the_trained_models(workflow):
    args = set_options(dict(csv_name='input.csv', y='Target', names='Name', discard=['unused']))
    workflow.module._run_workflow(args)
    assert [name for name, _ in workflow.events] == ['curate', 'generate', 'verify', 'predict', 'checkml']
    assert workflow.events[0][1]['csv_name'] == 'input.csv'
    for _, options in workflow.events[1:]:
        assert options['csv_name'] == '' and options['y'] == '' and options['discard'] == []
    assert all(not options['checkml'] for _, options in workflow.events)


@pytest.mark.parametrize('selected', ['curate', 'generate', 'verify', 'predict'])
def test_explicit_training_and_checkml_preserve_training_mode(workflow, selected):
    args = set_options({selected: True, 'checkml': True, 'csv_name': 'input.csv'})
    workflow.module._run_workflow(args)
    assert [name for name, _ in workflow.events] == [selected, 'checkml']
    assert all(not options['checkml'] for _, options in workflow.events)


def test_standalone_checkml_evaluates_the_supplied_model(workflow):
    args = set_options(dict(checkml=True, csv_name='final.csv', model_file='model.joblib'))
    workflow.module._run_workflow(args)
    assert [name for name, _ in workflow.events] == ['evaluate']
    assert workflow.events[0][1]['checkml']
    assert workflow.events[0][1]['model_file'] == 'model.joblib'


@pytest.mark.parametrize('flags', [dict(checkml=True), dict(report=True), dict(report=True, csv_name='training.csv')])
def test_existing_results_and_legacy_report_alias_use_checkml_renderer(workflow, flags):
    workflow.module._run_workflow(set_options(flags))
    assert [name for name, _ in workflow.events] == ['checkml']
    assert not workflow.events[0][1]['checkml']


def test_one_training_module_does_not_run_checkml_implicitly(workflow):
    workflow.module._run_workflow(set_options(dict(curate=True, csv_name='input.csv')))
    assert [name for name, _ in workflow.events] == ['curate']


def test_aqme_workflow_includes_the_checkml_stage(workflow, monkeypatch):
    monkeypatch.setattr(importlib.import_module('robert.aqme'), 'require_aqme', lambda: None)
    workflow.module._run_workflow(set_options(dict(aqme=True, checkml=True, csv_name='smiles.csv')))
    assert [name for name, _ in workflow.events] == ['aqme', 'curate', 'generate', 'verify', 'predict', 'checkml']
    assert str(workflow.events[1][1]['csv_name']) == 'AQME-ROBERT_interpret_smiles.csv'
    assert all(not options['checkml'] for _, options in workflow.events)


def test_checkml_does_not_accept_a_numerical_module_destination(workflow, tmp_path):
    with pytest.raises(ValueError, match='destination supports one'):
        workflow.module._run_workflow(set_options(dict(checkml=True, destination=tmp_path/'output')))
    assert not workflow.events


def test_desktop_progress_recognizes_the_checkml_stage_marker():
    from robert.gui_easyrob.workflow_progress import WorkflowProgress
    progress = WorkflowProgress('Full Workflow')
    for line in ('Time CURATE: 1', 'Time GENERATE: 1', 'Starting with the PREDICT module',
                 'o  Starting CheckML module'):
        progress.observe(line)
    assert progress.statuses() == ('done', 'done', 'done', 'done', 'active')
    progress.finish(0, report_created=True)
    assert progress.statuses() == ('done',) * 5
