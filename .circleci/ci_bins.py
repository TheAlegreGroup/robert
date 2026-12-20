"""Deterministic, complete CI bins with separate numerical and Qt processes."""

import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path

CORE_BINS = 4
GUI_BINS = 2
TOTAL_BINS = CORE_BINS + GUI_BINS
PIPELINE = tuple(f'tests/test_{index}{name}.py' for index, name in (
    (1, 'curate'), (2, 'generate'), (3, 'verify'), (4, 'predict')))
EASYROB = {'tests/test_easyrob.py', 'tests/test_easyrob_protocols.py',
           'tests/test_images_web.py', 'tests/test_web_shell.py'}
BOT = {'tests/test_bot_compact_core.py', 'tests/test_bot_compact_gui.py'}
WEBENGINE = {'tests/test_images_webengine.py', 'tests/test_web_dashboard_webengine.py',
             'tests/test_desktop_bootstrap.py', 'tests/test_molssi_browser_downloads.py'}
GUI_FILES = {
    'tests/test_all_models_completion.py', 'tests/test_all_models_results.py',
    'tests/test_checkml_cli.py', 'tests/test_checkml_tab_refresh.py',
    'tests/test_checkml_workflow.py', 'tests/test_csv_preflight.py',
    'tests/test_interactive_predictions.py', 'tests/test_interactive_prediction_names.py',
    'tests/test_messagebox_modality.py', 'tests/test_molssi_utils.py',
    'tests/test_web_results.py', 'tests/test_web_shell_csv.py', 'tests/test_worker_unicode.py',
}
SPLIT_CASES = {'tests/test_5aqme_n_full.py', 'tests/test_api_robert_equivalence.py',
               'tests/test_checkml_scoring_regression.py'}
FILE_ESTIMATES = {
    'tests/test_6checkml.py': 300, 'tests/test_7api.py': 75,
    'tests/test_api_schema.py': 75, 'tests/test_performance_output_modes.py': 120,
    'tests/test_performance_cv.py': 45, 'tests/test_performance_generate.py': 60,
    'tests/test_easyrob.py': 150, 'tests/test_bot_compact_gui.py': 30,
    'tests/test_images_webengine.py': 20, 'tests/test_web_dashboard_webengine.py': 20,
}


def collection_digest(nodeids):
    return hashlib.sha256('\n'.join(sorted(nodeids)).encode()).hexdigest()


def mentions_gui(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [name.name for name in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or '']
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(arg.arg in {'qtbot', 'qapp', 'easyrob_window', 'disposed_easyrob_window'}
                   for arg in node.args.args):
                return True
            names = []
        else:
            names = []
        if any('gui_easyrob' in name or name.startswith('PySide6') for name in names):
            return True
    return False


@lru_cache(maxsize=None)
def gui_test_file(file):
    path = Path(__file__).resolve().parents[1] / file
    return path.is_file() and mentions_gui(path.read_text(encoding='utf-8'))


def phase(nodeid):
    file = nodeid.split('::', 1)[0]
    if file in EASYROB:
        return 'easyrob'
    if file in BOT:
        return 'bot'
    if file in WEBENGINE:
        return 'webengine'
    if file in GUI_FILES or file.startswith('robert/gui_easyrob/') or gui_test_file(file):
        return 'gui'
    return 'core'


def group_key(nodeid):
    file = nodeid.split('::', 1)[0]
    if file in PIPELINE:
        return 'legacy-pipeline'
    if file == 'tests/test_checkml_scoring_regression.py':
        # Both tests for one CSV reuse the same module-scoped real assessment.
        return file + '[' + nodeid.rsplit('[', 1)[-1]
    if file in SPLIT_CASES:
        return nodeid
    return file  # Preserve module fixtures and tests sharing output state.


@lru_cache(maxsize=1)
def historical_timings():
    return json.loads(Path(__file__).with_name('test_durations.json').read_text())['seconds']


def estimated_seconds(nodeid):
    timings = historical_timings()
    if nodeid in timings:
        return timings[nodeid]
    file = nodeid.split('::', 1)[0]
    if file == 'tests/test_5aqme_n_full.py':
        return 200 if 'test_AQME[' in nodeid else 180
    if file == 'tests/test_api_robert_equivalence.py':
        return 180 if '[screened_models]' in nodeid else 45
    if file == 'tests/test_checkml_scoring_regression.py':
        return 30 if 'full_cli' in nodeid else 5
    return .1


def assign_bins(nodeids):
    """Keep every test exactly once, retaining collection order within each bin."""
    if len(nodeids) != len(set(nodeids)):
        raise ValueError('Duplicate test IDs in collection')
    groups = {}
    for nodeid in nodeids:
        groups.setdefault(group_key(nodeid), []).append(nodeid)
    costs = {key: max(sum(estimated_seconds(n) for n in values),
                      max(FILE_ESTIMATES.get(n.split('::', 1)[0], 0) for n in values))
             for key, values in groups.items()}
    loads = [0.] * TOTAL_BINS
    assigned = {}
    for key in sorted(groups, key=lambda value: (-costs[value], value)):
        values = groups[key]
        phases = {phase(nodeid) for nodeid in values}
        if ('core' in phases) != (phases == {'core'}):
            raise ValueError(f'Group mixes numerical and GUI tests: {key}')
        candidates = range(CORE_BINS) if phases == {'core'} else range(CORE_BINS, TOTAL_BINS)
        index = min(candidates, key=lambda value: (loads[value], value))
        assigned.update({nodeid: index for nodeid in values})
        loads[index] += costs[key]
    return [[nodeid for nodeid in nodeids if assigned[nodeid] == index]
            for index in range(TOTAL_BINS)]


def pytest_addoption(parser):
    parser.addoption('--robert-ci-bin', type=int, choices=range(TOTAL_BINS))
    parser.addoption('--robert-ci-plan', type=Path)


def pytest_collection_modifyitems(config, items):
    import pytest
    index = config.getoption('robert_ci_bin')
    if index is None:
        return
    nodeids = [item.nodeid for item in items]
    bins = assign_bins(nodeids)
    if any(not group for group in bins):
        raise pytest.UsageError('CI bins require the complete, nonempty test collection')
    selected = set(bins[index])
    removed = [item for item in items if item.nodeid not in selected]
    items[:] = [item for item in items if item.nodeid in selected]
    config.hook.pytest_deselected(items=removed)
    config._robert_ci_collection = (index, nodeids)


def pytest_collection_finish(session):
    import pytest
    config = session.config
    if not hasattr(config, '_robert_ci_collection'):
        return
    index, collected = config._robert_ci_collection
    selected = [item.nodeid for item in session.items]
    if not selected:
        raise pytest.UsageError('Empty CI bin after selection; refusing to run')
    suites = {}
    for nodeid in selected:
        suites.setdefault(phase(nodeid), []).append(nodeid)
    plan = dict(bin=index, total_bins=TOTAL_BINS, collected_count=len(collected),
                collection_digest=collection_digest(collected), nodeids=selected,
                suites=suites, completed=False)
    destination = config.getoption('robert_ci_plan')
    if destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
