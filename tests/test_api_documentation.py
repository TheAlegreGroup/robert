"""Run the beginner guide exactly as readers copy it, with the downloadable data."""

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


def test_beginner_example_and_model_reload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ('Robert_example.csv', 'Robert_example_test.csv'):
        shutil.copyfile(ROOT / 'docs/_static' / name, tmp_path / name)
    namespace = {}
    blocks = _python_blocks()
    try:
        # Load, train, predict, export, and calculate intervals from the beginner tab.
        for block in blocks[:5]:
            exec(compile(block, 'docs/API/robert.api.rst', 'exec'), namespace)
        saved = pd.read_csv(tmp_path / 'my_predictions.csv')
        intervals = pd.read_csv(tmp_path / 'my_predictions_with_intervals.csv')
        assert len(saved) == len(namespace['new_data'])
        np.testing.assert_allclose(saved['predicted_target'], namespace['predictions'])
        assert (intervals['lower_bound'] <= intervals['upper_bound']).all()
        # Execute the technical tab's serialization example against that fitted model.
        reload_block = next(block for block in blocks if 'joblib.dump' in block)
        exec(compile(reload_block, 'docs/API/robert.api.rst', 'exec'), namespace)
        np.testing.assert_allclose(namespace['restored_predictions'], namespace['predictions'])
    finally:
        for value in list(namespace.values()):
            if isinstance(value, RobertModel):
                value.cleanup()


def test_all_documented_python_blocks_compile():
    for block in _python_blocks():
        compile(block, 'docs/API/robert.api.rst', 'exec')
