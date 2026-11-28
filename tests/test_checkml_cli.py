"""The installed CheckML entry point must dispatch options without loading Qt."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from robert.gui_easyrob import checkml_launcher


def test_no_options_open_checkml_desktop(monkeypatch):
    modes = []
    monkeypatch.setattr(checkml_launcher, "launch_gui", lambda mode: modes.append(mode))
    monkeypatch.setattr(sys, "argv", ["checkml"])

    checkml_launcher.main()

    assert modes == ["checkml"]


@pytest.mark.parametrize("explicit_args", [False, True])
@pytest.mark.parametrize("status", [None, 1])
def test_cli_runs_checkml_workflow_and_restores_arguments(monkeypatch, explicit_args, status):
    options = ["--csv_name", "data set.csv", "--names", "Name", "--y", "Target_values",
               "--model_params", "rf_params.csv", "--type", "reg"]
    original_argv = ["checkml", *options] if not explicit_args else ["notebook"]
    monkeypatch.setattr(sys, "argv", original_argv)
    monkeypatch.setattr(checkml_launcher, "launch_gui", lambda **kwargs: pytest.fail("CLI opened Qt"))
    workflow = ModuleType("robert.robert")
    calls = []

    def run_workflow():
        calls.append(list(sys.argv))
        if status is not None:
            raise SystemExit(status)

    workflow.main = run_workflow
    monkeypatch.setitem(sys.modules, "robert.robert", workflow)

    if status is None:
        checkml_launcher.main(options if explicit_args else None)
    else:
        with pytest.raises(SystemExit) as error:
            checkml_launcher.main(options if explicit_args else None)
        assert error.value.code == status

    assert calls == [[original_argv[0], "--checkml", *options]]
    assert sys.argv is original_argv


def test_cli_help_does_not_import_desktop_dependencies():
    """A fresh CLI process must work without importing PySide6 or the GUI launcher."""
    script = """
import sys
from types import ModuleType

class RejectQt:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('PySide6') or fullname.endswith('easyrob_launcher'):
            raise AssertionError('CLI imported desktop code: ' + fullname)

sys.meta_path.insert(0, RejectQt())
workflow = ModuleType('robert.robert')
def main():
    assert sys.argv[1:] == ['--checkml', '--help']
    raise SystemExit(0)
workflow.main = main
sys.modules['robert.robert'] = workflow
from robert.gui_easyrob.checkml_launcher import main
main(['--help'])
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
