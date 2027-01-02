"""Frozen ordered EVEN selections, independent of the installed pandas qcut."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert._internal._even_split import even_quantile_bins
from robert.utils import test_select as select_test


FIXTURES = Path(__file__).parent / 'fixtures'
REFERENCE = json.loads((FIXTURES / 'even_split_compatibility.json').read_text(encoding='utf-8'))


def _select(y, seed, fraction):
    options = SimpleNamespace(type='reg', split='EVEN', seed=seed, test_set=fraction)
    return select_test(SimpleNamespace(args=options), pd.DataFrame(index=y.index), y)


def _assert_selections(y, expectations):
    for expected in expectations:
        for seed in expected['seeds']:
            if 'error' in expected:
                exception = {'IndexError': IndexError, 'ValueError': ValueError}[expected['error']]
                with pytest.raises(exception):
                    _select(y, seed, expected['test_size'])
            else:
                assert _select(y, seed, expected['test_size']) == expected['selected'], (seed, expected['test_size'])


@pytest.mark.parametrize('case', REFERENCE['public_cases'], ids=lambda case: case['csv'])
def test_frozen_regression_fixture_rows(case):
    path = FIXTURES / 'checkml_223' / case['csv']
    normalized = path.read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(normalized).hexdigest() == case['sha256']
    frame = pd.read_csv(path).sort_values('Name', kind='stable').reset_index(drop=True)
    _assert_selections(frame.target, case['expectations'])
    for expected in case['expectations']:
        assert frame.iloc[expected['selected']].Name.tolist() == expected['selected_names']


@pytest.mark.parametrize('case', REFERENCE['synthetic_cases'], ids=lambda case: case['name'])
def test_frozen_edge_case_rows(case):
    values = (case['targets'] if case['dtype'].startswith('int')
              else [float.fromhex(value) for value in case['targets']])
    y = pd.Series(values, dtype=case['dtype'], index=case['index'])
    before = y.copy(deep=True)
    _assert_selections(y, case['expectations'])
    pd.testing.assert_series_equal(y, before)


def test_even_does_not_call_library_quantile_or_cut_functions(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('EVEN must use its fixed quantile implementation')

    monkeypatch.setattr(pd, 'qcut', forbidden)
    monkeypatch.setattr(pd, 'cut', forbidden)
    monkeypatch.setattr(np, 'quantile', forbidden)
    monkeypatch.setattr(np, 'percentile', forbidden)
    for case in REFERENCE['synthetic_cases']:
        values = (case['targets'] if case['dtype'].startswith('int')
                  else [float.fromhex(value) for value in case['targets']])
        _assert_selections(pd.Series(values, dtype=case['dtype'], index=case['index']), case['expectations'])


PINNED_ORACLE = pd.__version__ == REFERENCE['provenance']['pandas'] and np.__version__ == REFERENCE['provenance']['numpy']


@pytest.mark.skipif(not PINNED_ORACLE, reason='Differential oracle requires the captured library versions; frozen row tests always run')
def test_quantile_labels_match_pinned_pandas_on_boundary_and_missing_values():
    rng = np.random.default_rng(20261229)
    for iteration in range(300):
        n = int(rng.integers(6, 250))
        raw = rng.normal(size=n)
        if iteration % 3 == 0:
            raw = np.round(raw, int(rng.integers(0, 3)))
        if iteration % 7 == 0:
            raw = 1. + np.round(raw) * np.spacing(1.)
        if iteration % 11 == 0:
            raw[::7] = np.nan
        y = pd.Series(raw, index=range(3, 3 + n*5, 5), name='target')
        for count in (1, 2, 3, 7, 15, max(4, round(.2*n))):
            expected = pd.qcut(y, q=count, labels=False, duplicates='drop')
            actual = even_quantile_bins(y, count)
            pd.testing.assert_series_equal(actual, expected, obj=f'iteration={iteration}, bins={count}')


@pytest.mark.skipif(not PINNED_ORACLE, reason='Differential oracle requires the captured library versions; frozen row tests always run')
@pytest.mark.parametrize('dtype', ['int8', 'int16', 'int32', 'int64', 'uint64', 'float16', 'float32', 'float64', 'Int64', 'Float64', 'bool'])
def test_numeric_dtypes_retain_pinned_quantile_labels(dtype):
    raw = (np.arange(75) % 17).tolist()
    if dtype == 'uint64':
        raw = [2**63 + value for value in raw]
    elif dtype in {'int64', 'Int64'}:
        raw = [2**53 + value for value in raw]
    elif dtype == 'bool':
        raw = [bool(value % 2) for value in raw]
    if dtype in {'Int64', 'Float64'}:
        raw[::9] = [None] * len(raw[::9])
    y = pd.Series(raw, dtype=dtype, name='target')
    for count in (1, 2, 3, 7, 15):
        if dtype == 'float16':
            with pytest.raises(NotImplementedError, match='float16 indexes are not supported'):
                pd.qcut(y, q=count, labels=False, duplicates='drop')
            with pytest.raises(NotImplementedError, match='float16 indexes are not supported'):
                even_quantile_bins(y, count)
        else:
            pd.testing.assert_series_equal(even_quantile_bins(y, count), pd.qcut(y, q=count, labels=False, duplicates='drop'))


@pytest.mark.parametrize('count', [0, -2, 1.5, '4', True, np.bool_(False)])
def test_invalid_bin_counts_are_rejected(count):
    y = pd.Series([1., 2., 3., 4.])
    with pytest.raises(ValueError, match='positive integer'):
        even_quantile_bins(y, count)


def test_nonnumeric_targets_are_rejected():
    y = pd.Series(['low', 'middle', 'high'], dtype=object)
    with pytest.raises(TypeError, match='numeric target values'):
        even_quantile_bins(y, 2)


@pytest.mark.parametrize('dtype', ['float64', 'Float64'])
@pytest.mark.parametrize('values', [[], [np.nan] * 6], ids=['empty', 'all_missing'])
@pytest.mark.parametrize('count', [1, 2, 7])
def test_absent_targets_never_receive_a_bin(values, dtype, count):
    index = pd.Index([5 + i*2 for i in range(len(values))], name='source_row')
    y = pd.Series(values, dtype=dtype, index=index, name='target')
    before = y.copy(deep=True)
    expected = pd.Series(np.nan, index=index, dtype='float64', name='target') if values else pd.Series(
        [], index=index, dtype='int64', name='target')
    pd.testing.assert_series_equal(even_quantile_bins(y, count), expected)
    pd.testing.assert_series_equal(y, before)
