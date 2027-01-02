"""CheckML must reject invalid raw values before any curation can hide them."""

from types import SimpleNamespace

import pandas as pd
import pytest

from robert._internal._checkml_input import checkml_input_issues
from robert._internal._errors import RobertError
from robert._internal.argument_parser import set_options
from robert.utils import load_database


@pytest.fixture
def data():
    return pd.DataFrame({'Name': ['a', 'b', 'c'], 'target': [1., 2., 3.],
                         'x': [10., 20., 30.]})


@pytest.mark.parametrize('column', ['Name', 'target', 'x'])
@pytest.mark.parametrize('value', [None, float('nan'), '', ' \t '])
def test_missing_required_values_report_original_csv_rows(data, column, value):
    data[column] = data[column].astype(object)
    data.loc[1, column] = value
    # Row diagnostics must not use a dataframe's arbitrary index labels.
    data.index = [9, 4, 17]
    before = data.copy(deep=True)
    issues = checkml_input_issues(data, 'target', 'Name')
    assert any(f'column ({column}) has empty values in row(s) 3.' in issue for issue in issues)
    pd.testing.assert_frame_equal(data, before)


@pytest.mark.parametrize('ids', [['a', 'a', 'c'], ['1', '01', 'c'],
                                ['1', '1.0', 'c'], ['1', '1e0', 'c'], ['a', ' a ', 'c']])
def test_duplicate_ids_include_numeric_equivalents_and_original_rows(data, ids):
    data['Name'] = ids
    issues = '\n'.join(checkml_input_issues(data, 'target', 'Name'))
    assert 'Duplicate or ambiguous Name/ID' in issues
    assert 'in row(s) 2, 3.' in issues
    assert 'including replicate measurements' in issues


@pytest.mark.parametrize('same_target', [False, True])
@pytest.mark.parametrize('blank', [None, float('nan'), '', ' \t '])
def test_replicates_and_incomplete_optional_metadata_are_preserved(data, same_target, blank):
    data.loc[1, 'x'] = data.loc[0, 'x']
    if same_target:
        data.loc[1, 'target'] = data.loc[0, 'target']
    data['Set'] = [blank, blank, 'Test']
    data['SMILES'] = [blank] * 3
    data['smiles_product'] = [blank] * 3
    before = data.copy(deep=True)
    assert checkml_input_issues(data, 'target', 'Name') == []
    pd.testing.assert_frame_equal(data, before)


def test_unique_ids_remain_case_sensitive_and_padding_is_rejected(data):
    data['Name'] = ['A', 'a', 'B']
    assert checkml_input_issues(data, 'target', 'Name') == []
    data.loc[1, 'Name'] = ' a '
    assert 'whitespace' in '\n'.join(checkml_input_issues(data, 'target', 'Name'))


@pytest.mark.parametrize('auto_fill', [False, True])
@pytest.mark.parametrize('column', ['Name', 'target', 'x'])
def test_loader_rejects_raw_input_before_filtering_or_imputation(data, tmp_path, monkeypatch, auto_fill, column):
    data[column] = data[column].astype(object)
    data.loc[1, column] = '   '
    path = tmp_path / 'input.csv'
    data.to_csv(path, index=False)
    original = path.read_bytes()
    logs = []
    finalized = []
    args = set_options(dict(csv_name=str(path), names='Name', y='target',
                            checkml=True, auto_fill=auto_fill, ignore=['Name']))
    args.log = SimpleNamespace(write=logs.append, finalize=lambda: finalized.append(True))
    # Every missing descriptor in this tiny CSV would otherwise be filtered out.
    monkeypatch.setattr('robert.utils.KNNImputer', lambda **kw: pytest.fail('Input reached imputation'))
    with pytest.raises(RobertError, match=r'empty values in row\(s\) 3'):
        load_database(SimpleNamespace(args=args), path, 'checkml', print_info=False)
    assert finalized == [True]
    assert 'Invalid CheckML input in input.csv' in logs[-1]
    assert path.read_bytes() == original


def test_loader_preserves_replicates_and_test_only_partition(data, tmp_path):
    data.loc[1, ['x', 'target']] = data.loc[0, ['x', 'target']]
    data['Set'] = [None, '   ', 'Test']
    path = tmp_path / 'input.csv'
    data.to_csv(path, index=False)
    args = set_options(dict(csv_name=str(path), names='Name', y='target',
                            checkml=True, ignore=['Name', 'Set']))
    args.log = SimpleNamespace(write=lambda message: None, finalize=lambda: None)
    loaded, x, y = load_database(SimpleNamespace(args=args), path, 'checkml', print_info=False)
    assert list(loaded.Name) == ['a', 'b', 'c']
    assert list(x.columns) == ['x']
    assert x.iloc[0].equals(x.iloc[1])
    assert y.iloc[0] == y.iloc[1]


def test_classification_target_cannot_be_a_whitespace_only_label(data):
    data['target'] = ['yes', '   ', 'no']
    assert 'target column (target) has empty values' in '\n'.join(checkml_input_issues(data, 'target', 'Name'))


def test_existing_case_insensitive_target_selection_is_preserved(data, tmp_path):
    assert checkml_input_issues(data, 'TARGET', 'Name') == []
    path = tmp_path / 'input.csv'
    data.to_csv(path, index=False)
    args = set_options(dict(csv_name=str(path), names='Name', y='TARGET',
                            checkml=True, ignore=['Name']))
    args.log = SimpleNamespace(write=lambda message: None, finalize=lambda: None)
    _, x, y = load_database(SimpleNamespace(args=args), path, 'checkml', print_info=False)
    assert args.y == 'target'
    assert list(x.columns) == ['x']
    assert list(y) == [1., 2., 3.]
