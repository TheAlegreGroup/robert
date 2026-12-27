"""CI scheduling must retain every assertion, fixture group and coverage shard."""

import importlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ci_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / '.circleci'))
    return tuple(importlib.import_module(name) for name in ('ci_bins', 'run_tests', 'combine_ci_coverage'))


def example_ids():
    return [f'tests/test_{i}{name}.py::test_step[{case}]'
            for i, name in ((1, 'curate'), (2, 'generate'), (3, 'verify'), (4, 'predict'))
            for case in ('one', 'two')] + [
        f'tests/test_5aqme_n_full.py::test_AQME[{case}]'
        for case in ('full_workflow', 'full_clas', 'aqme', '2smiles_columns')
    ] + [
        'tests/test_api_schema.py::test_array', 'tests/test_api_schema.py::test_metadata',
        'tests/test_6checkml.py::test_CHECKML', 'tests/test_7api.py::test_fit',
        'tests/test_easyrob.py::test_window', 'tests/test_bot_compact_gui.py::test_send',
        'tests/test_images_webengine.py::test_browser',
        'robert/gui_easyrob/test_tutorial_view.py::test_image',
    ] + [f'tests/test_checkml_scoring_regression.py::{function}[{case}]'
         for case in ('linear_mvl', 'nonlinear_rf', 'binary_logistic')
         for function in ('test_scores_and_warnings_match_published_223', 'test_python_json_matches_full_cli_workflow')]


def test_bins_cover_complete_collection_once_and_preserve_shared_state(ci_modules):
    bins, _, _ = ci_modules
    nodeids = example_ids()
    assigned = bins.assign_bins(nodeids)
    flattened = [nodeid for group in assigned for nodeid in group]
    assert len(assigned) == 6 and all(assigned)
    assert len(flattened) == len(set(flattened)) == len(nodeids)
    assert set(flattened) == set(nodeids)
    assert bins.collection_digest(flattened) == bins.collection_digest(nodeids)
    owners = {nodeid: index for index, group in enumerate(assigned) for nodeid in group}
    for group in ({n for n in nodeids if n.split('::')[0] in bins.PIPELINE},
                  {n for n in nodeids if n.startswith('tests/test_api_schema.py')}):
        assert len({owners[nodeid] for nodeid in group}) == 1
    for case in ('linear_mvl', 'nonlinear_rf', 'binary_logistic'):
        pair = [n for n in nodeids if n.endswith(f'[{case}]')]
        assert len({owners[n] for n in pair}) == 1
    for index, group in enumerate(assigned):
        assert group == [n for n in nodeids if n in group]
        assert all((bins.phase(n) == 'core') == (index < bins.CORE_BINS) for n in group)
    assert len({owners[n] for n in nodeids if 'test_AQME[' in n}) > 1
    assert assigned == bins.assign_bins(nodeids)


def test_duplicate_ids_are_rejected(ci_modules):
    with pytest.raises(ValueError, match='Duplicate'):
        ci_modules[0].assign_bins(['tests/test_x.py::test_x'] * 2)


def test_new_files_are_automatically_assigned(ci_modules):
    bins = ci_modules[0]
    nodeids = example_ids() + ['tests/test_new_feature.py::test_new',
                               'robert/gui_easyrob/test_new_widget.py::test_new']
    groups = bins.assign_bins(nodeids)
    assert 'tests/test_new_feature.py::test_new' in sum(groups[:4], [])
    assert 'robert/gui_easyrob/test_new_widget.py::test_new' in sum(groups[4:], [])
    assert bins.mentions_gui('def test_new(qapp):\n    pass\n')
    assert bins.mentions_gui('from PySide6.QtWidgets import QWidget\n')
    assert not bins.mentions_gui('example = "gui_easyrob qapp"\ndef test_new():\n    pass\n')


def write_plans(root, bins):
    ids = example_ids()
    groups = bins.assign_bins(ids)
    for index, nodes in enumerate(groups):
        suites = {}
        for node in nodes:
            suites.setdefault(bins.phase(node), []).append(node)
        plan = dict(bin=index, total_bins=bins.TOTAL_BINS, collected_count=len(ids),
                    collection_digest=bins.collection_digest(ids), nodeids=nodes,
                    suites=suites, completed=True,
                    results={suite: dict(tests=len(nodes), passed=True, returncode=0)
                             for suite, nodes in suites.items()})
        (root / f'plan-{index}.json').write_text(json.dumps(plan))
        (root / f'.coverage.bin-{index}').write_bytes(b'coverage placeholder')


@pytest.mark.parametrize('fault', ['missing', 'incomplete', 'different_collection', 'duplicate', 'omitted', 'phase'])
def test_coverage_gate_rejects_lost_or_incomplete_tests(ci_modules, tmp_path, fault):
    bins, _, merger = ci_modules
    write_plans(tmp_path, bins)
    assert len(merger.validate_bins(tmp_path)) == bins.TOTAL_BINS
    path = tmp_path / 'plan-0.json'
    plan = json.loads(path.read_text())
    if fault == 'missing':
        (tmp_path / '.coverage.bin-0').unlink()
    elif fault == 'incomplete':
        plan['completed'] = False
    elif fault == 'different_collection':
        plan['collection_digest'] = 'incorrect'
    elif fault == 'duplicate':
        other = json.loads((tmp_path / 'plan-1.json').read_text())
        old = plan['nodeids'][0]
        new = other['nodeids'][0]
        plan['nodeids'][0] = new
        for nodes in plan['suites'].values():
            if old in nodes:
                nodes[nodes.index(old)] = new
    elif fault == 'omitted':
        old = plan['nodeids'].pop()
        for suite, nodes in plan['suites'].items():
            if old in nodes:
                nodes.remove(old)
                plan['results'][suite]['tests'] -= 1
    else:
        plan['results'][next(iter(plan['results']))]['passed'] = False
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        merger.validate_bins(tmp_path)


@pytest.mark.parametrize('code,gui,count,failures,expected', [
    (0, False, 3, 0, True), (139, True, 3, 0, True), (-11, True, 3, 0, True),
    (139, False, 3, 0, False), (139, True, 2, 0, False),
    (139, True, 3, 1, False), (1, True, 3, 0, False), (0, True, 0, 0, False),
])
def test_junit_validation_does_not_hide_failures_or_partial_qt_runs(
        ci_modules, tmp_path, code, gui, count, failures, expected):
    root = ET.Element('testsuite', tests=str(count), failures=str(failures), errors='0')
    for index in range(count):
        ET.SubElement(root, 'testcase', name=f'test_{index}')
    report = tmp_path / 'junit.xml'
    ET.ElementTree(root).write(report)
    assert ci_modules[1].validate_result(code, report, 3, gui=gui) is expected
    report.unlink()
    assert ci_modules[1].validate_result(code, report, 3, gui=gui) is False


def test_coverage_merges_all_branch_measurements(ci_modules, tmp_path, monkeypatch):
    from coverage import CoverageData
    bins, _, merger = ci_modules
    write_plans(tmp_path, bins)
    for index in range(bins.TOTAL_BINS):
        path = tmp_path / f'.coverage.bin-{index}'
        path.unlink()
        data = CoverageData(basename=str(path))
        data.add_arcs({'robert/_version.py': [(-1, 3), (3, -1)]})
        data.write()
    monkeypatch.chdir(ROOT)
    report = tmp_path / 'combined/coverage.xml'
    merger.combine(tmp_path, report)
    assert ET.parse(report).getroot().tag == 'coverage'


def test_coverage_unifies_cli_and_pytest_paths(ci_modules, tmp_path, monkeypatch):
    """Measure real branches in separate checkouts, then merge each file once."""
    import os
    import subprocess
    import sys
    from coverage import Coverage, CoverageData

    bins, _, merger = ci_modules
    write_plans(tmp_path, bins)
    project = tmp_path / 'project'
    (project / 'robert').mkdir(parents=True)
    source = 'import sys\nif len(sys.argv) > 1:\n    result = 1\nelse:\n    result = 0\n'
    (project / 'robert/example.py').write_text(source)
    monkeypatch.chdir(project)
    for index in range(bins.TOTAL_BINS):
        checkout = tmp_path / f'robert-ci-{index}'
        (checkout / 'robert').mkdir(parents=True)
        (checkout / 'robert/example.py').write_text(source)
        config = checkout / '.coveragerc'
        config.write_text('[run]\nbranch = True\n')
        output = tmp_path / f'.coverage.bin-{index}'
        output.unlink()
        environment = os.environ.copy()
        environment['COVERAGE_FILE'] = str(output)
        subprocess.run([sys.executable, '-m', 'coverage', 'run',
                        '--rcfile', str(config), 'robert/example.py',
                        *(['true'] if index % 2 else [])], cwd=checkout,
                       env=environment, check=True, capture_output=True)
    # A relative parent measurement must join the absolute child measurements.
    data = CoverageData(basename=str(tmp_path / '.coverage.bin-0'))
    data.read()
    data.add_arcs({str(Path('robert/example.py')): [(-1, 1), (1, 2), (2, 5), (5, -1)]})
    data.write()
    report = tmp_path / 'combined/coverage.xml'
    merger.combine(tmp_path, report)
    combined = Coverage(data_file=str(report.parent / '.coverage'), config_file=False)
    combined.load()
    assert set(combined.get_data().measured_files()) == {str(Path('robert/example.py'))}
    root = ET.parse(report).getroot()
    assert root.get('line-rate') == root.get('branch-rate') == '1'
    assert len(root.findall('.//class')) == 1


def test_coverage_automatically_measures_a_plain_python_child(tmp_path):
    """The subprocess never invokes coverage itself and runs from another cwd."""
    import ast
    import os
    import subprocess
    import sys
    from coverage import Coverage

    config = tmp_path / '.coveragerc'
    config.write_text('[run]\nbranch = True\npatch = subprocess\nsource = '
                      + str(ROOT/'robert') + '\n')
    parent = tmp_path / 'parent.py'
    parent.write_text('import subprocess, sys\nsubprocess.run([sys.executable, "-c", '
        '\'import runpy, sys; assert runpy.run_path(sys.argv[1])["ROBERT_VERSION"]\', '
        'sys.argv[1]], check=True)\n')
    output = tmp_path/'.coverage'
    environment = dict(os.environ, COVERAGE_FILE=str(output))
    result = subprocess.run([sys.executable, '-m', 'coverage', 'run', '--rcfile',
        str(config), str(parent), str(ROOT/'robert/_version.py')], cwd=tmp_path,
        env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    coverage = Coverage(config_file=str(config), data_file=str(output))
    coverage.combine(data_paths=[str(tmp_path)], strict=True, keep=True)
    data = coverage.get_data()
    version = next(filename for filename in data.measured_files()
                   if Path(filename).resolve() == (ROOT/'robert/_version.py').resolve())
    module = ast.parse((ROOT/'robert/_version.py').read_text(encoding='utf-8'))
    assignment = next(node for node in module.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'ROBERT_VERSION'
                              for target in node.targets))
    assert assignment.lineno in data.lines(version)
    assert any(destination == assignment.lineno for _, destination in data.arcs(version))
    assert any(origin == assignment.lineno for origin, _ in data.arcs(version))


def test_junit_subtest_totals_do_not_omit_or_duplicate_collected_parents(ci_modules, tmp_path):
    runner = ci_modules[1]
    root = ET.Element('testsuite', tests='6', failures='0', errors='0')
    cases = [ET.SubElement(root, 'testcase', name=f'test_{index}') for index in range(3)]
    report = tmp_path / 'subtests.xml'
    ET.ElementTree(root).write(report)
    assert runner.validate_result(0, report, 3)
    assert runner.validate_result(139, report, 3, gui=True)
    root.remove(cases[-1])
    ET.ElementTree(root).write(report)
    assert not runner.validate_result(0, report, 3)
    root.append(cases[-1])
    ET.SubElement(cases[0], 'failure', message='failed subtest')
    ET.ElementTree(root).write(report)
    assert not runner.validate_result(0, report, 3)


def test_circleci_matches_the_planner_counts(ci_modules):
    import yaml
    bins = ci_modules[0]
    config = yaml.safe_load((ROOT / '.circleci/config.yml').read_text())
    for family, count, offset in [('core', bins.CORE_BINS, 0), ('gui', bins.GUI_BINS, bins.CORE_BINS)]:
        job = config['jobs'][f'build-and-test-{family}']
        assert job['parallelism'] == count
        settings = next(step['run_ci_bin'] for step in job['steps'] if isinstance(step, dict) and 'run_ci_bin' in step)
        assert settings == dict(family=family, count=count, offset=offset)


def test_runner_streams_progress_without_waiting_for_newlines(ci_modules, tmp_path, capsys):
    """The child needs its partial output forwarded before it can finish."""
    import os
    import sys

    logfile = tmp_path / 'progress.log'
    command = [sys.executable, '-c', '''
import os, pathlib, sys, time
log = pathlib.Path(sys.argv[1])
os.write(1, b'progress \\xe2')
deadline = time.monotonic() + 5
while b'progress ' not in log.read_bytes():
    assert time.monotonic() < deadline, 'Output was buffered until a newline'
    time.sleep(.01)
os.write(1, b'\\x98\\x83 done\\n')
''', str(logfile)]
    assert ci_modules[1].run_process(command, tmp_path, os.environ.copy(), logfile) == 0
    assert logfile.read_text(encoding='utf-8') == 'progress \u2603 done\n'
    assert capsys.readouterr().out == 'progress \u2603 done\n'


def test_disposable_workspace_contains_required_inputs_and_excludes_outputs(ci_modules, tmp_path):
    source, staged = tmp_path / 'source', tmp_path / 'staged'
    source.mkdir()
    staged.mkdir()
    for relative in ['robert/module.py', 'tests/data.csv', 'tests/test_example.py', 'docs/index.md', 'README.md',
                     'pyproject.toml', 'LICENSE',
                     '.circleci/ci_bins.py', 'tests/test-easyrob-output/log.txt', 'robert/__pycache__/x.pyc']:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture')
    ci_modules[1].stage_workspace(source, staged)
    assert (staged / 'tests/data.csv').read_text() == 'fixture'
    assert (staged / 'docs/index.md').is_file()
    assert (staged / 'README.md').read_text() == 'fixture'
    assert (staged / 'pyproject.toml').read_text() == 'fixture'
    assert (staged / 'LICENSE').read_text() == 'fixture'
    assert not (staged / 'tests/test-easyrob-output').exists()
    assert not (staged / 'robert/__pycache__').exists()


def test_runner_executes_exact_planned_tests_in_disposable_checkout(ci_modules, tmp_path, monkeypatch):
    """Run actual collection, argument-file selection, JUnit and branch coverage."""
    import shutil
    bins, runner, _ = ci_modules
    # This synthetic project has no desktop bootstrap and needs only coverage.
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    monkeypatch.setenv('PYTEST_PLUGINS', 'pytest_cov.plugin')
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '16')
    dependency = tmp_path / 'dependencies'
    dependency.mkdir()
    (dependency / 'external_dependency.py').write_text('answer = 7\n')
    monkeypatch.setenv('PYTHONPATH', str(dependency))
    source = tmp_path / 'project'
    (source / '.circleci').mkdir(parents=True)
    for path in (ROOT / '.circleci').glob('*.py'):
        shutil.copy2(path, source / '.circleci' / path.name)
    shutil.copy2(ROOT / '.circleci/test_durations.json', source / '.circleci/test_durations.json')
    (source / 'robert/gui_easyrob').mkdir(parents=True)
    (source / 'robert/__init__.py').write_text('answer = 42\n')
    (source / 'tests').mkdir()
    (source / 'pytest.ini').write_text('[pytest]\n')
    for name in ['new_a', 'new_b', 'new_c', 'new_d', 'messagebox_modality', 'web_shell_csv']:
        (source / f'tests/test_{name}.py').write_text(
            'import os, robert, external_dependency\ndef test_answer():\n    assert robert.answer == 42\n'
            '    assert external_dependency.answer == 7\n'
            '    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"\n')
    artifacts = tmp_path / 'artifacts'
    assert runner.run_bin(0, artifacts, ['-q'], project_root=source) == 0
    plan = json.loads((artifacts / 'ci-plan.json').read_text())
    assert plan['completed'] is True
    assert plan['total_bins'] == bins.TOTAL_BINS
    assert len(plan['nodeids']) == 1
    assert (artifacts / '.coverage').stat().st_size > 0
    assert ET.parse(artifacts / 'test-results/core.xml').getroot().find('testsuite').get('tests') == '1'
    assert not list(source.rglob('__pycache__'))
