"""Spreadsheet parsing preserves punctuation, quoting, and the original file."""

import csv
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert._internal._api_preprocessing import InputEncoder
from robert._internal._csv import csv_header, read_csv
from robert.curate import curate
from robert.utils import external_input_encoder, load_database


@pytest.mark.parametrize('delimiter', [',', ';', '\t'])
def test_quote_aware_delimiters_and_decimals_preserve_text_and_bytes(tmp_path, delimiter):
    path = tmp_path / 'input.csv'
    labels = ['a,b', 'a;b', 'a"b', 'two\nlines']
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerow(['name', 'x', 'dot', 'y'])
        for i, label in enumerate(labels):
            writer.writerow([label, f'{i},25' if delimiter == ';' else f'{i}.25', f'{i}.5', i+1])
    original = path.read_bytes()
    frame = read_csv(path)
    assert frame.name.tolist() == labels
    assert frame.x.tolist() == [.25, 1.25, 2.25, 3.25]
    assert frame['dot'].tolist() == [.5, 1.5, 2.5, 3.5]
    assert csv_header(path) == list(frame.columns)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_semicolons_inside_comma_delimited_quoted_fields_do_not_change_format(tmp_path):
    path = tmp_path / 'quoted.csv'
    path.write_text('name,x,y\n"a;b;c;d",1.5,2\n"a,b",3.5,4\n', encoding='utf-8')
    frame = read_csv(path)
    assert frame.name.tolist() == ['a;b;c;d', 'a,b']
    assert frame.x.tolist() == [1.5, 3.5]


def test_external_header_detection_and_loading_use_the_same_parser(tmp_path):
    path = tmp_path / 'external.csv'
    path.write_text('name;x\n"a,b";1,25\n"a;b";2,25\n', encoding='utf-8')
    original = path.read_bytes()
    encoder = InputEncoder().fit(pd.DataFrame({'x': [0., 1., 2.]}))
    owner = SimpleNamespace(args=SimpleNamespace(y='y'))
    frame, X, y = load_database(owner, path, 'predict', external_test=True,
                               fitted_encoder=encoder, print_info=False)
    np.testing.assert_allclose(X['x'], [1.25, 2.25])
    assert frame.name.tolist() == ['a,b', 'a;b']
    assert y is None
    assert external_input_encoder(tmp_path, path, ['x']) is None
    assert path.read_bytes() == original


def test_real_curation_of_semicolon_input_is_nondestructive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = pd.DataFrame({'name': [f'a,{i};b' for i in range(20)],
                           'x': np.arange(20.), 'y': np.arange(20.)**2})
    path = tmp_path / 'input.csv'
    source.to_csv(path, sep=';', decimal=',', index=False)
    original = path.read_bytes()
    curate(csv_name=str(path), names='name', y='y', model=['MVL'], rfecv_filter=False)
    assert path.read_bytes() == original
    assert not (tmp_path / 'input_original.csv').exists()
    result = pd.read_csv(tmp_path / 'CURATE/input_CURATE.csv')
    assert set(result.name) == set(source.name)
    assert sorted(result.x) == source.x.tolist()
    assert 'Input file preserved unchanged' in (tmp_path / 'CURATE/CURATE_data.dat').read_text()
