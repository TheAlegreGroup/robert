"""The first paired release must resolve both source packages in one transaction."""

from contextlib import nullcontext
from pathlib import Path
import runpy
import subprocess
from urllib.error import HTTPError
import urllib.request

import pytest


@pytest.mark.parametrize('source', ['released', 'unpublished', 'override'])
def test_ci_installs_local_robert_and_checkml_together(monkeypatch, source):
    root = Path(__file__).resolve().parents[1]
    calls = []
    monkeypatch.delenv('ROBERT_CHECKML_SOURCE', raising=False)
    override = 'checkml @ git+https://github.com/TheAlegreGroup/checkml.git@reviewed-ref'
    if source == 'override':
        monkeypatch.setenv('ROBERT_CHECKML_SOURCE', override)

    def index(url, **kwargs):
        assert url == 'https://pypi.org/pypi/checkml/0.1/json'
        if source == 'unpublished':
            raise HTTPError(url, 404, 'not published', {}, None)
        assert source != 'override'
        return nullcontext()

    def install(command, *, check):
        assert check
        if 'install' in command:
            constraints = Path(command[command.index('-c') + 1]).read_text(encoding='utf-8')
            calls.append((command, constraints))
        else:
            calls.append((command, None))

    monkeypatch.setattr(urllib.request, 'urlopen', index)
    monkeypatch.setattr(subprocess, 'run', install)
    runpy.run_path(str(root/'.circleci/install_checkml.py'))
    assert len(calls) == 2
    command, constraints = calls[0]
    assert f'{root}[optimization,desktop]' in command
    expected = ('checkml>=0.1,<1' if source == 'released' else override if source == 'override'
                else 'checkml @ git+https://github.com/TheAlegreGroup/checkml.git@split-checkml-package')
    assert command[-1] == expected
    assert constraints == 'robert==2.4.0\n'
    assert calls[1][0][1:] == ['-m', 'pip', 'check']
