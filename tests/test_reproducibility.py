"""Numerical controls must work after imports and restore the caller's runtime."""

import json
from types import SimpleNamespace

import matplotlib as mpl
import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from robert._internal.reproducibility import reproducible, validate_openblas_kernel, write_runtime_manifest


def test_nested_workflows_limit_existing_pools_and_restore_on_error(monkeypatch):
    monkeypatch.delenv('ROBERT_OPENBLAS_CORETYPE', raising=False)

    @reproducible
    def inner():
        assert all(p['num_threads'] == 1 for p in threadpool_info())
        assert mpl.rcParams['axes.facecolor'] == mpl.rcParamsDefault['axes.facecolor']
        mpl.rcParams['axes.facecolor'] = 'red'
        raise ValueError('workflow failed')

    @reproducible
    def outer():
        mpl.rcParams['axes.facecolor'] = 'blue'
        with pytest.raises(ValueError, match='workflow failed'):
            inner()
        assert mpl.rcParams['axes.facecolor'] == 'blue'
        assert all(p['num_threads'] == 1 for p in threadpool_info())

    with threadpool_limits(limits=2), mpl.rc_context({'axes.facecolor': 'yellow'}):
        before = threadpool_info()
        outer()
        assert mpl.rcParams['axes.facecolor'] == 'yellow'
        assert threadpool_info() == before


@pytest.mark.parametrize('pools', [[], [{'internal_api': 'openblas', 'architecture': 'Haswell'}],
    [{'internal_api': 'openblas', 'architecture': 'Nehalem'},
     {'internal_api': 'openblas', 'architecture': 'Haswell'}]])
def test_reference_kernel_rejects_missing_or_mixed_backends(monkeypatch, pools):
    monkeypatch.setenv('ROBERT_OPENBLAS_CORETYPE', 'Nehalem')
    with pytest.raises(RuntimeError, match='fresh Python process'):
        validate_openblas_kernel(pools)


def test_reference_kernel_accepts_all_matching_libraries(monkeypatch):
    monkeypatch.setenv('ROBERT_OPENBLAS_CORETYPE', 'NEHALEM')
    validate_openblas_kernel([{'internal_api': 'openblas', 'architecture': 'Nehalem'}] * 2)


def test_bootstrap_reference_overrides_cpu_autodetection(monkeypatch):
    from robert._internal._runtime import configure_environment

    monkeypatch.setenv('ROBERT_OPENBLAS_CORETYPE', 'Nehalem')
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    configure_environment()
    assert __import__('os').environ['OPENBLAS_CORETYPE'] == 'Nehalem'


@pytest.mark.parametrize('seed', [7, np.int64(7)])
def test_manifest_records_active_runtime_and_input_hash(tmp_path, monkeypatch, seed):
    import hashlib
    from pathlib import Path
    import robert

    monkeypatch.delenv('ROBERT_OPENBLAS_CORETYPE', raising=False)
    data = tmp_path / 'input.csv'
    data.write_text('Name,y,x\na,1,2\n', encoding='utf-8')
    args = SimpleNamespace(destination=tmp_path, csv_name=str(data), seed=seed, kfold=5, repeat_kfolds=10)

    @reproducible
    def save():
        write_runtime_manifest(args, 'checkml')

    save()
    manifest = json.loads((tmp_path / 'reproducibility.json').read_text(encoding='utf-8'))
    assert manifest['seed'] == 7
    assert manifest['input_sha256'] == hashlib.sha256(data.read_bytes()).hexdigest()
    assert manifest['packages']['numpy'] == np.__version__
    assert manifest['threadpools'] and all(p['num_threads'] == 1 for p in manifest['threadpools'])
    # CheckML is an independent distribution; the ROBERT manifest fingerprints
    # the active training entry point and shared reproducibility implementation.
    source = Path(robert.__file__).resolve().parent
    for relative in ('robert.py', '_internal/reproducibility.py'):
        assert manifest['source_sha256'][relative] == hashlib.sha256((source / relative).read_bytes()).hexdigest()


@pytest.mark.parametrize('params', [{'random_state': None}, {'random_state': np.random.RandomState(7)},
                                    {'random_state': 7, 'n_jobs': 2}])
def test_custom_settings_are_preserved_and_uncontrolled_settings_warn(params):
    from robert.utils import model_adjust_params

    messages = []
    args = SimpleNamespace(seed=0, type='reg', log=SimpleNamespace(write=messages.append))
    original = params.copy()
    actual = model_adjust_params(SimpleNamespace(args=args), 'RandomForestRegressor', params)
    assert actual == original
    assert any('WARNING!' in message and 'preserved' in message for message in messages)


def test_custom_model_omitted_seed_is_filled():
    from robert.utils import model_adjust_params

    args = SimpleNamespace(seed=17, type='reg', log=SimpleNamespace(write=lambda message: None))
    assert model_adjust_params(SimpleNamespace(args=args), 'RandomForestRegressor', {})['random_state'] == 17
