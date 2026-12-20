"""Default worker budgets honor CPU allocations and deployment-enforced caps."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robert import _parallel, _resources
from robert._internal.argument_parser import set_options
from robert.generate import generate
from robert._internal.reproducibility import reproducible


@pytest.mark.parametrize('cpus,expected', [(1, 1), (2, 2), (3, 3), (4, 4), (32, 4)])
def test_default_reduces_to_available_cpus(monkeypatch, cpus, expected):
    monkeypatch.delenv('ROBERT_MAX_ML_WORKERS', raising=False)
    monkeypatch.setattr(_parallel, 'available_cpus', lambda: cpus)
    assert set_options({}).ml_workers == 4
    assert _parallel.resolve_workers(set_options({}).ml_workers) == expected
    assert _parallel.resolve_workers(1) == 1


def test_cpu_detection_uses_affinity_process_count_quota_and_scheduler(monkeypatch):
    monkeypatch.setattr(_resources.os, 'cpu_count', lambda: 64)
    monkeypatch.setattr(_resources.os, 'process_cpu_count', lambda: 16, raising=False)
    monkeypatch.setattr(_resources, '_affinity_count', lambda: 8)
    monkeypatch.setattr(_resources, '_cgroup_limits', lambda: [4, 2])
    monkeypatch.delenv('SLURM_CPUS_PER_TASK', raising=False)
    assert _resources.available_cpus() == 2
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '1')
    assert _resources.available_cpus() == 1


def test_unknown_cpu_capacity_falls_back_to_one(monkeypatch):
    monkeypatch.setattr(_resources.os, 'cpu_count', lambda: None)
    monkeypatch.setattr(_resources.os, 'process_cpu_count', lambda: None, raising=False)
    monkeypatch.setattr(_resources, '_affinity_count', lambda: None)
    monkeypatch.setattr(_resources, '_cgroup_limits', lambda: [])
    monkeypatch.delenv('SLURM_CPUS_PER_TASK', raising=False)
    assert _resources.available_cpus() == 1


@pytest.mark.parametrize('layout,expected', [('v2', [4, 2]), ('v1', [1]), ('unlimited', [])])
def test_container_quotas_and_ancestors(monkeypatch, layout, expected):
    values = {'/proc/self/cgroup': '0::/parent/job'}
    if layout == 'v2':
        values.update({'/sys/fs/cgroup/cpu.max': 'max 100000',
                       '/sys/fs/cgroup/parent/cpu.max': '200000 100000',
                       '/sys/fs/cgroup/parent/job/cpu.max': '400000 100000'})
    elif layout == 'v1':
        values = {'/proc/self/cgroup': '7:cpu,cpuacct:/job',
                  '/sys/fs/cgroup/cpu/job/cpu.cfs_quota_us': '50000',
                  '/sys/fs/cgroup/cpu/job/cpu.cfs_period_us': '100000'}
    else:
        values['/sys/fs/cgroup/cpu.max'] = 'max 100000'
    monkeypatch.setattr(_resources.sys, 'platform', 'linux')
    monkeypatch.setattr(_resources, '_read', lambda path: values.get(Path(path).as_posix(), ''))
    assert sorted(_resources._cgroup_limits()) == sorted(expected)


@pytest.mark.parametrize('requested', [1, 4, 64])
def test_server_cap_overrides_explicit_requests_without_starting_pool(monkeypatch, requested):
    monkeypatch.setenv('ROBERT_MAX_ML_WORKERS', '1')
    monkeypatch.setattr(_parallel, 'available_cpus', lambda: 64)
    def forbidden(*args, **kwargs):
        pytest.fail('A server-limited evaluation must never start an ML pool')
    monkeypatch.setattr(_parallel, 'ProcessPoolExecutor', forbidden)
    assert _parallel.worker_budget(requested) == 1
    assert _parallel.ordered_map(abs, [-3, -2, -1], requested) == [3, 2, 1]


@pytest.mark.parametrize('cap', ['0', '-1', 'invalid', '1.5', ''])
def test_invalid_deployment_caps_are_rejected(monkeypatch, cap):
    monkeypatch.setenv('ROBERT_MAX_ML_WORKERS', cap)
    with pytest.raises(ValueError, match='ROBERT_MAX_ML_WORKERS'):
        _parallel.resolve_workers(4)


@pytest.mark.parametrize('requested', [1, 4, 64])
def test_cli_dispatch_keeps_requested_budget_without_runtime_options(monkeypatch, requested):
    from robert._internal.argument_parser import var_dict
    from robert.utils import command_line_args

    monkeypatch.setenv('ROBERT_MAX_ML_WORKERS', '1')
    monkeypatch.setattr('sys.argv', ['robert', '--checkml', '--ml_workers', str(requested)])
    args = command_line_args('command', None)
    assert args.ml_workers == requested
    assert set(vars(args)) <= set(var_dict)


@pytest.mark.parametrize('source', ['default', 'explicit', 'yaml'])
def test_restricted_run_keeps_serial_results_and_records_requested_budget(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_parallel, 'available_cpus', lambda: 8)
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=list('abc'))
    X.assign(target=X.a + X.b**2, Name=[f'row-{i:03}' for i in range(len(X))]).to_csv('input.csv', index=False)
    options = dict(csv_name='input.csv', y='target', names='Name', ignore=['Name'],
                   model=['MVL', 'RF'], init_points=1, n_iter=0, pfi_filter=False,
                   kfold=3, repeat_kfolds=2, seed=17)
    requested = {}
    if source == 'explicit':
        requested['ml_workers'] = 64
    elif source == 'yaml':
        Path('budget.yaml').write_text('ml_workers: 64\n', encoding='utf-8')
        requested['varfile'] = 'budget.yaml'
    monkeypatch.setenv('ROBERT_MAX_ML_WORKERS', '1')
    generate(**options, **requested, destination=tmp_path / 'limited')
    record = json.loads((tmp_path / 'limited/reproducibility.json').read_text())
    assert record['ml_workers_requested'] == (4 if source == 'default' else 64)
    assert record['ml_workers'] == 1
    monkeypatch.delenv('ROBERT_MAX_ML_WORKERS')
    generate(**options, ml_workers=1, destination=tmp_path / 'serial')
    left = {str(path.relative_to(tmp_path / 'limited')): path.read_bytes()
            for path in (tmp_path / 'limited').rglob('*.csv')}
    right = {str(path.relative_to(tmp_path / 'serial')): path.read_bytes()
             for path in (tmp_path / 'serial').rglob('*.csv')}
    assert left == right


@pytest.mark.parametrize('classes', [None, 3])
@reproducible
def test_default_four_worker_cv_matches_serial_and_repeated_runs(monkeypatch, classes):
    from robert import utils
    monkeypatch.delenv('ROBERT_MAX_ML_WORKERS', raising=False)
    monkeypatch.setattr(_parallel, 'available_cpus', lambda: 8)
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(45, 4)), columns=list('abcd'))
    y = X.a + X.b**2
    if classes:
        y = pd.qcut(y, classes, labels=False)
    kind = 'clas' if classes else 'reg'
    args = set_options(dict(type=kind))
    from types import SimpleNamespace
    owner = SimpleNamespace(args=args)
    metadata = dict(type=kind, kfold=3, repeat_kfolds=4, seed=17)
    results = []
    for workers in (1, args.ml_workers, args.ml_workers):
        estimator = utils.load_model(owner, 'RF', n_estimators=20, random_state=17, n_jobs=1)
        data = dict(X_train_scaled=X.iloc[:36], y_train=y.iloc[:36], X_test_scaled=X.iloc[36:],
                    y_test=y.iloc[36:], _ml_workers=workers)
        results.append(utils.repeated_kfold_cv(metadata, estimator, data, False, reuse=False))
    for result in results[1:]:
        for key in results[0]:
            if key.startswith('y_pred_'):
                np.testing.assert_array_equal(result[key], results[0][key])
