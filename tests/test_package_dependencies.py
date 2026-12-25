"""Dependency additions are inherited; unused feature groups stay optional."""
from pathlib import Path
import runpy

CATALOG = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'packaging_dependencies.py'))


def test_base_inherits_future_requirements_without_a_checkml_dependency_copy():
    requirements = [*CATALOG['ALL_REQUIREMENTS'], 'future-shared-library==7.0']
    base, extras = CATALOG['dependency_groups'](requirements)
    assert 'future-shared-library==7.0' in base
    optional = set().union(*CATALOG['OPTIONAL_FEATURES'].values())
    assert not optional.intersection(map(CATALOG['requirement_name'], base))
    assert 'checkml>=0.1,<1' in base
    assert 'reporting' not in extras
    assert set(extras['optimization']).issubset(extras['full'])
    assert set(extras['desktop']).issubset(extras['full'])


def test_legacy_reporting_imports_use_the_independent_implementations():
    import checkml.report
    import checkml.report_utils
    import robert.report
    import robert.report_utils
    assert robert.report is checkml.report
    assert robert.report_utils is checkml.report_utils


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
