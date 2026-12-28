"""The shared backend and optional features retain their packaging contract."""
from pathlib import Path
import tomllib

from packaging.requirements import Requirement

with (Path(__file__).resolve().parents[1] / 'pyproject.toml').open('rb') as source:
    PROJECT = tomllib.load(source)['project']


def feature_requirements(feature):
    requirements = set()
    for item in PROJECT['optional-dependencies'][feature]:
        requirement = Requirement(item)
        if requirement.name == PROJECT['name']:
            for included in requirement.extras:
                requirements.update(feature_requirements(included))
        else:
            requirements.add(item)
    return requirements


def test_shared_backend_keeps_unused_features_optional():
    base = {Requirement(item).name.lower() for item in PROJECT['dependencies']}
    assert {'checkml', 'shap', 'numba', 'pymupdf', 'python-docx', 'reportlab'} <= base
    assert 'weasyprint' not in base
    extras = PROJECT['optional-dependencies']
    assert set(extras) == {'optimization', 'desktop', 'chemistry', 'full'}
    features = {name: feature_requirements(name) for name in extras}
    optional = {Requirement(item).name.lower() for item in features['full']}
    assert not base.intersection(optional)
    assert {'bayesian-optimization', 'pyside6', 'rdkit'} <= optional
    assert features['chemistry'] <= features['desktop']
    assert features['full'] == set().union(*(features[name] for name in extras if name != 'full'))
    # Each pin has one authoritative declaration, even when extras include others.
    declarations = [*PROJECT['dependencies'], *(item for group in extras.values() for item in group)]
    names = [Requirement(item).name.lower() for item in declarations
             if Requirement(item).name != PROJECT['name']]
    assert len(names) == len(set(names))


def test_desktop_keyring_remains_optional_on_windows():
    keyring = next(Requirement(item) for item in feature_requirements('desktop')
                   if Requirement(item).name == 'keyring')
    assert not keyring.marker.evaluate({'sys_platform': 'win32'})
    assert keyring.marker.evaluate({'sys_platform': 'linux'})


def test_backend_and_cli_help_do_not_eagerly_import_checkml():
    import os
    import subprocess
    import sys
    script = """
import importlib.abc
import sys
class RejectCheckML(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'checkml' or fullname.startswith('checkml.'):
            raise AssertionError('ROBERT eagerly imported CheckML during initialization')
sys.meta_path.insert(0, RejectCheckML())
from robert import RobertModel
from robert._internal.checkml_methods import record_curation
from robert.robert import cli
sys.argv = ['robert', '--help']
cli()
"""
    process = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert process.returncode == 0, process.stdout + process.stderr


def test_python_module_cli_uses_the_cli_instead_of_the_public_api_function():
    import subprocess
    import sys

    process = subprocess.run([sys.executable, '-m', 'robert', '--help'],
                             capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stdout + process.stderr
    assert 'ROBERT' in process.stdout
