"""Run the offline support CLI and check its review artifacts without cloud calls."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT/'tests/fixtures/bot_support_conversations.json'


@pytest.mark.parametrize('invocation', ['script', 'module'])
def test_offline_support_cli_exports_complete_ordered_conversations(tmp_path, invocation):
    output = tmp_path/'review'
    environment = dict(os.environ, PYTHONPATH=str(ROOT),
        GROQ_API_KEY='offline-must-not-be-exported', QT_QPA_PLATFORM='offscreen')
    command = ([str(ROOT/'robert/tools/evaluate_bot_support.py')] if invocation == 'script'
               else ['-m', 'robert.tools.evaluate_bot_support'])
    result = subprocess.run([sys.executable, '-B', *command,
        '--cases', str(CASES), '--output', str(output)], cwd=tmp_path,
        env=environment, capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
    records = json.loads((output/'offline-heuristic.json').read_text(encoding='utf-8'))
    cases = json.loads(CASES.read_text(encoding='utf-8'))
    assert [(row['case'], row['question']) for row in records] == [
        (case['id'], question) for case in cases for question in case['questions']]
    assert all(row['answer'].strip() and row['review'] and row['seconds'] >= 0 for row in records)
    assert all(row['usage']['search_requests'] == 0 for row in records)
    numeric_errors = [row for row in records if row['case'] == 'csv-error']
    assert all('numeric' in row['answer'].casefold() for row in numeric_errors)
    rmse = next(row for row in records if row['case'] == 'metrics')
    assert 'RMSE' in rmse['answer']
    html = (output/'offline-heuristic.html').read_text(encoding='utf-8')
    assert html.count('<article>') == len(records)
    assert 'offline-must-not-be-exported' not in html
    assert 'offline-must-not-be-exported' not in json.dumps(records)
    assert 'Human review required' in html


@pytest.mark.parametrize('invocation', ['script', 'module'])
def test_live_support_cli_requires_an_explicit_key_before_creating_outputs(tmp_path, invocation):
    environment = dict(os.environ, PYTHONPATH=str(ROOT), QT_QPA_PLATFORM='offscreen')
    environment.pop('GROQ_API_KEY', None)
    output = tmp_path/'review'
    command = ([str(ROOT/'robert/tools/evaluate_bot_support.py')] if invocation == 'script'
               else ['-m', 'robert.tools.evaluate_bot_support'])
    result = subprocess.run([sys.executable, '-B', *command,
        '--live', '--cases', str(CASES), '--output', str(output)], cwd=tmp_path,
        env=environment, capture_output=True, text=True, encoding='utf-8', timeout=30)
    assert result.returncode == 2
    assert 'Set GROQ_API_KEY' in result.stderr
    assert not output.exists()
