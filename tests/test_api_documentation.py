"""Exercise the guide's workflow, CheckML results and prediction snippets."""

import ast
import importlib
from pathlib import Path
import shutil
import textwrap

import numpy as np
import pandas as pd

from robert import RobertModel


ROOT = Path(__file__).resolve().parents[1]


def _python_blocks():
    lines = (ROOT / 'docs/API/robert.api.rst').read_text(encoding='utf-8').splitlines()
    blocks = []
    for i, line in enumerate(lines):
        if line.strip() != '.. code-block:: python':
            continue
        indent = len(line) - len(line.lstrip())
        block = []
        for following in lines[i+1:]:
            if following.strip() and len(following) - len(following.lstrip()) <= indent:
                break
            block.append(following)
        blocks.append(textwrap.dedent('\n'.join(block)).strip())
    return blocks


def test_standard_workflow_results_and_predictions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ('Robert_example.csv', 'Robert_example_test.csv'):
        shutil.copyfile(ROOT / 'docs/_static' / name, tmp_path / name)
    namespace = {}
    blocks = _python_blocks()
    api = importlib.import_module('robert.api')
    discover = api._run_discovery

    def small_discovery(**request):
        # Keep the public examples unchanged, but bound this integration check's
        # scientific search budget. The real worker and default CheckML stage run.
        assert request['checkml'] is True
        request['options'].update(model=['MVL'], all_models=False,
                                  mvl_search=False, mvl_candidates=False,
                                  screening_controls=False, kfold=3, repeat_kfolds=2,
                                  pfi_epochs=2, ml_workers=1)
        return discover(**request)

    monkeypatch.setattr(api, '_run_discovery', small_discovery)
    try:
        for marker in ('model = robert(', 'score_rows = []',
                       'new_data = pd.read_csv', 'return_uncertainty="both"'):
            block = next(block for block in blocks if marker in block)
            exec(compile(block, 'docs/API/robert.api.rst', 'exec'), namespace)
        model = namespace['model']
        assert model.checkml is True
        assert model.checkml_results_
        assert model.checkml_.model_results is model.checkml_results_
        assert model.evaluation_results_ is model.checkml_results_
        assert len(namespace['checkml_scores']) == sum(map(len, model.checkml_results_.values()))
        assert list(model.workdir_.glob('CheckML_report*.pdf'))
        assert list(model.workdir_.glob('CheckML_report*_methods.docx'))
        saved = pd.read_csv(tmp_path / 'my_predictions.csv')
        intervals = pd.read_csv(tmp_path / 'my_predictions_with_intervals.csv')
        assert len(saved) == len(namespace['new_data'])
        np.testing.assert_allclose(saved['predicted_target'], namespace['predictions'])
        assert (intervals['lower_bound'] <= intervals['upper_bound']).all()
        np.testing.assert_allclose(intervals['cv_standard_deviation'], namespace['sd_cv'])
    finally:
        for value in list(namespace.values()):
            if isinstance(value, RobertModel):
                value.cleanup()


def test_all_documented_python_blocks_compile():
    for block in _python_blocks():
        compile(block, 'docs/API/robert.api.rst', 'exec')


def test_standard_and_classification_examples_keep_default_model_options():
    blocks = _python_blocks()
    for marker in ('model = robert(', 'classifier = robert('):
        block = next(block for block in blocks if marker in block)
        constructors = [node for node in ast.walk(ast.parse(block))
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == 'robert']
        assert len(constructors) == 1
        assert not constructors[0].args
        assert [keyword.arg for keyword in constructors[0].keywords] == ['csv_name', 'names', 'y']
