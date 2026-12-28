"""The first paired release must resolve both source packages in one transaction."""

from pathlib import Path
import runpy
import subprocess
import shutil

import pytest


@pytest.mark.parametrize('source', ['paired-source', 'local', 'override', 'released-override'])
def test_ci_installs_local_robert_and_checkml_together(monkeypatch, tmp_path, source):
    repository = Path(__file__).resolve().parents[1]
    root = tmp_path / 'robert'
    (root / '.circleci').mkdir(parents=True)
    (root / 'robert').mkdir()
    shutil.copy2(repository / '.circleci/install_checkml.py', root / '.circleci/install_checkml.py')
    shutil.copy2(repository / 'pyproject.toml', root / 'pyproject.toml')
    shutil.copy2(repository / 'robert/_version.py', root / 'robert/_version.py')
    calls = []
    monkeypatch.delenv('ROBERT_CHECKML_SOURCE', raising=False)
    override = 'checkml @ git+https://github.com/TheAlegreGroup/checkml.git@reviewed-ref'
    if source == 'override':
        monkeypatch.setenv('ROBERT_CHECKML_SOURCE', override)
    if source == 'released-override':
        monkeypatch.setenv('ROBERT_CHECKML_SOURCE', 'checkml==1.0.0')
    if source == 'local':
        (tmp_path / 'checkml-package').mkdir()
        (tmp_path / 'checkml-package/pyproject.toml').write_text('[project]\nname="checkml"\n')

    def install(command, *, check):
        assert check
        if 'install' in command:
            constraints = Path(command[command.index('-c') + 1]).read_text(encoding='utf-8')
            calls.append((command, constraints))
        else:
            calls.append((command, None))

    monkeypatch.setattr(subprocess, 'run', install)
    runpy.run_path(str(root/'.circleci/install_checkml.py'))
    assert len(calls) == 2
    command, constraints = calls[0]
    assert f'{root}[optimization,desktop]' in command
    expected = ('checkml==1.0.0' if source == 'released-override' else override if source == 'override'
                else str(tmp_path / 'checkml-package') if source == 'local' else
                'checkml @ git+https://github.com/TheAlegreGroup/checkml.git@split-checkml-package')
    assert command[-1] == expected
    assert constraints == 'robert==2.4.0\n'
    assert calls[1][0][1:] == ['-m', 'pip', 'check']
