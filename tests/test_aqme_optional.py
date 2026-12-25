"""Optional AQME failures explain how to install the complete descriptor stack."""

import builtins
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from robert.aqme import aqme
from robert._internal._errors import RobertError


@pytest.mark.parametrize('failure', [ModuleNotFoundError("No module named 'aqme'"),
                                    ImportError('AQME dependency could not load')])
def test_missing_or_incomplete_aqme_points_to_complete_setup(monkeypatch, failure):
    original_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name == 'aqme.qprep':
            raise failure
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', unavailable)
    messages = []
    runner = object.__new__(aqme)
    runner.args = SimpleNamespace(log=SimpleNamespace(write=messages.append))
    with pytest.raises(RobertError, match='--aqme') as caught:
        runner.init_aqme()
    message = str(caught.value)
    assert 'all its descriptor-generation dependencies' in message
    assert 'Open Babel' in message and 'xTB' in message
    assert 'active ROBERT environment' in message
    assert 'https://aqme.readthedocs.io/en/latest/Quickstart/setup.html' in message
    assert messages == [f'x  {message}']


@pytest.mark.parametrize('provide_csv', [False, True])
def test_missing_aqme_cli_fails_before_descriptor_calculations(tmp_path, provide_csv):
    source = tmp_path/'molecules.csv'
    source.write_text('code_name,SMILES,target\nmol1,CCO,1\nmol2,CCC,2\n', encoding='utf-8')
    script = """
import importlib.abc
import sys
class MissingAQME(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'aqme' or fullname.startswith('aqme.'):
            raise ModuleNotFoundError('AQME unavailable for this check', name=fullname)
sys.meta_path.insert(0, MissingAQME())
sys.argv = ['robert', '--aqme', *sys.argv[1:]]
from robert.robert import cli
raise SystemExit(cli())
"""
    environment = os.environ.copy()
    root = Path(__file__).resolve().parents[1]
    environment['PYTHONPATH'] = str(root) + os.pathsep + environment.get('PYTHONPATH', '')
    options = ['--csv_name', 'molecules.csv', '--y', 'target'] if provide_csv else []
    result = subprocess.run([sys.executable, '-c', script, *options], cwd=tmp_path, env=environment,
                            capture_output=True, text=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert 'all its descriptor-generation dependencies' in output
    assert 'https://aqme.readthedocs.io/en/latest/Quickstart/setup.html' in output
    assert 'Traceback' not in output
    assert not (tmp_path/'CSEARCH').exists() and not (tmp_path/'QDESCP').exists()
