"""Nested AQME flags remain option values while CLI abbreviations stay invalid."""

import sys

import pytest

from robert.utils import command_line_args


@pytest.mark.parametrize('option,value', [
    ('qdescp_keywords', '--qdescp_atoms [1]'),
    ('qdescp_keywords', "--qdescp_atoms ['Ir'] --sample 2"),
])
@pytest.mark.parametrize('equals', [False, True])
def test_dash_prefixed_keyword_values_are_preserved(monkeypatch, option, value, equals):
    arguments = [f'--{option}={value}'] if equals else [f'--{option}', value]
    monkeypatch.setattr(sys, 'argv', ['robert', *arguments])
    result = command_line_args('command', None)
    assert getattr(result, option) == value


@pytest.mark.parametrize('option', ['qdescp_key', 'qdescp_keyword'])
def test_abbreviated_options_are_still_rejected(monkeypatch, capsys, option):
    monkeypatch.setattr(sys, 'argv', ['robert', f'--{option}', '--sample 2'])
    with pytest.raises(SystemExit) as failure:
        command_line_args('command', None)
    assert failure.value.code == 1
    assert f'option --{option} not recognized' in capsys.readouterr().err
