"""Independent model searches retain serial results and transactional outputs."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robert.generate import generate
from robert._internal._parallel import ordered_map, execution_scope


def worker_state(_):
    import numpy as np
    from threadpoolctl import threadpool_info
    np.linalg.svd(np.eye(3))
    return os.getpid(), [pool['num_threads'] for pool in threadpool_info()]


def trace_search(job):
    from robert import utils
    from robert._internal._generate_execution import search_model
    original = utils.BO_iteration
    trace = []
    def evaluate(*args, **params):
        value = original(*args, **params)
        trace.append((params, value))
        return value
    utils.BO_iteration = evaluate
    try:
        search_model(job)
    finally:
        utils.BO_iteration = original
    return trace


def test_workers_limit_threads_and_reuse_pool():
    with execution_scope():
        first = ordered_map(worker_state, range(4), 2)
        second = ordered_map(worker_state, range(4), 2)
    assert all(threads and set(threads) == {1} for _, threads in first + second)
    assert set(pid for pid, _ in first + second).issubset(set(pid for pid, _ in first))


@pytest.mark.parametrize('classes', [None, 2, 3])
@pytest.mark.parametrize('pfi_policy', ['explicit', 'auto'])
def test_generate_matches_serial_and_repeated_parallel(tmp_path, monkeypatch, classes, pfi_policy):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(45, 4)), columns=list('abcd'))
    y = X.a + X.b**2 - X.d
    if classes:
        y = pd.qcut(y, classes, labels=False)
    X.assign(target=y, Name=[f'row-{i:03}' for i in range(len(X))]).to_csv('input.csv', index=False)
    options = dict(csv_name='input.csv', y='target', names='Name', ignore=['Name'],
        type='clas' if classes else 'reg', auto_type=False,
        model=['RF', 'LOGISTIC' if classes else 'MVL'], kfold=3, repeat_kfolds=2,
        init_points=2, n_iter=1, seed=17, pfi_epochs=2, pfi_filter=True)
    if pfi_policy == 'explicit':
        options.update(pfi_mode='validate',pfi_importance='cv',pfi_retune=2)
    snapshots = []
    for index, workers in enumerate([1, 2, 2]):
        output = tmp_path / f'result-{index}'
        generate(**options, destination=output, ml_workers=workers)
        snapshots.append({str(p.relative_to(output)): p.read_bytes() for p in output.rglob('*.csv')})
        assert not list(output.glob('.model-jobs-*'))
    assert snapshots[0] == snapshots[1] == snapshots[2]
    if pfi_policy == 'auto':
        import json
        for index in range(3):
            folder = tmp_path / f'result-{index}/Raw_data/PFI'
            rf = json.loads((folder/'RF_pfi_selection.json').read_text())
            assert (rf['importance'], rf['mode'], rf['retune_budget']) == (
                'cv', 'legacy' if classes else 'validate', 0)
            if classes:
                linear = json.loads((folder/'LOGISTIC_pfi_selection.json').read_text())
                assert (linear['importance'], linear['mode'], linear['retune_budget']) == ('train','legacy',0)
    if not classes:
        traces = [(tmp_path / f'result-{i}/Raw_data/No_PFI/MVL_search.json').read_bytes()
                  for i in range(3)]
        assert traces[0] == traces[1] == traces[2]
    log = (tmp_path / 'result-2/GENERATE_data.dat').read_text(encoding='utf-8')
    assert 'Hyperoptimization in progress for RF' in log
    assert log.index('Results for RF') < log.index('Results for LOGISTIC' if classes else 'Results for MVL')


def test_parallel_failure_preserves_previous_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pd.DataFrame(dict(x=range(30), target=np.arange(30)**2, Name=range(30))).to_csv('input.csv', index=False)
    output = tmp_path / 'GENERATE'
    output.mkdir()
    (output / 'previous.txt').write_text('previous results')
    with pytest.raises(Exception, match='Parallel GENERATE failed'):
        generate(csv_name='input.csv', y='target', names='Name', ignore=['Name'],
                 model=['RF', 'MVL'], init_points=0, n_iter=0, kfold=3,
                 repeat_kfolds=1, ml_workers=2)
    assert (output / 'previous.txt').read_text() == 'previous results'
    assert list(output.iterdir()) == [output / 'previous.txt']
    assert not list(tmp_path.glob('.GENERATE-*'))


@pytest.mark.parametrize('kind', ['reg', 'clas'])
def test_parallel_search_preserves_every_bo_proposal_and_target(tmp_path, kind):
    from types import SimpleNamespace
    from robert import utils
    from robert._internal.argument_parser import set_options
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(36, 3)), columns=list('abc'))
    y = X.a + X.b**2
    if kind == 'clas':
        y = pd.qcut(y, 3, labels=False)
    frame = X.assign(target=y, Name=[f'row-{i:03}' for i in range(len(X))])
    args = set_options(dict(y='target', names='Name', ignore=['Name'], type=kind,
                            kfold=3, repeat_kfolds=1, init_points=2, n_iter=2,
                            seed=17, pfi_filter=False, error_type='rmse' if kind == 'reg' else 'mcc'))
    args.log = SimpleNamespace(write=lambda message: None)
    data = utils.prepare_sets(SimpleNamespace(args=args), frame, X, y,
                             None, 'Name', None, None, None, BO_opt=True)
    options = {key: value for key, value in vars(args).items() if key != 'log'}
    results = []
    with execution_scope():
        for index, workers in enumerate((1, 2, 2)):
            jobs = [(dict(options, destination=tmp_path / f'{index}-{model}'), model, frame, data)
                    for model in ('RF', 'GB')]
            results.append(ordered_map(trace_search, jobs, workers))
    assert results[0] == results[1] == results[2]
    assert all(len(trace) == 4 for trace in results[0])
