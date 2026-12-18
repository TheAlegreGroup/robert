"""Real MolSSI workbook conversion, joins, validation and atomic CSV output."""

from pathlib import Path

import pandas as pd
import pytest

from gui_easyrob.utils import molssi_utils as molssi


def _convert(path):
    worker = molssi.ExcelToCSVWorker(str(path))
    finished, errors = [], []
    worker.finished.connect(finished.append)
    worker.error.connect(errors.append)
    worker.run()
    return finished, errors


@pytest.mark.parametrize('sheet', ['Descriptors', 'all_properties', 'DFT', 'single_dataset'])
def test_real_workbook_conversion_preserves_rows_and_normalizes_headers(tmp_path, sheet):
    path = tmp_path / 'library.xlsx'
    frame = pd.DataFrame({'canonical_smiles': ['OCC', 'CCN'], 'ID': ['A', 'B'],
                          'Alpha value': [1.25, 2.5], '\u03b2 BOLTZ': [3., 4.],
                          'LOWE': [5., 6.]})
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        frame.to_excel(writer, sheet_name=sheet, index=False)
    finished, errors = _convert(path)
    assert errors == []
    assert finished == [str(path.with_suffix('.csv'))]
    result = pd.read_csv(finished[0])
    assert result.columns.tolist() == ['SMILES', 'code_name', 'Alpha_value', 'beta_boltz', 'low_e']
    assert result.SMILES.tolist() == ['OCC', 'CCN']
    assert result.code_name.tolist() == ['A', 'B']
    assert result.Alpha_value.tolist() == [1.25, 2.5]
    assert result.beta_boltz.tolist() == [3., 4.]
    molssi.validate_molssi_test_csv(finished[0], ['Alpha_value', 'beta_boltz', 'low_e'])
    assert not list(tmp_path.glob('.molssi-*'))


def test_descriptor_identifier_join_and_delayed_header_are_real_excel_reads(tmp_path):
    path = tmp_path / 'library.xlsx'
    descriptors = pd.DataFrame({'Compound_Name': [' B ', 'A\xa0'], 'energy': [2., 1.]})
    identifiers = pd.DataFrame({'Compound_Name': ['A', 'B'], 'SMILES': ['CCO', 'CCN']})
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        pd.DataFrame([['Library descriptor data']]).to_excel(writer, sheet_name='Descriptors', index=False, header=False)
        descriptors.to_excel(writer, sheet_name='Descriptors', startrow=3, index=False)
        identifiers.to_excel(writer, sheet_name='Identifiers', index=False)
    finished, errors = _convert(path)
    assert errors == []
    result = pd.read_csv(finished[0])
    assert result.columns.tolist() == ['SMILES', 'code_name', 'energy']
    assert result.to_dict('list') == {'SMILES': ['CCN', 'CCO'], 'code_name': ['B', 'A'], 'energy': [2., 1.]}


@pytest.mark.parametrize('fault,message', [
    ('no_descriptor', 'No descriptor sheet'), ('no_identifiers', 'Identifiers sheet not found'),
    ('no_smiles', 'No SMILES column'), ('no_join_key', 'No valid join key'),
    ('duplicate_identifiers', 'not a many-to-one'), ('invalid_smiles', 'missing or invalid SMILES'),
    ('unmatched_identifier', 'missing or invalid SMILES'),
])
def test_invalid_workbooks_preserve_existing_csv_and_report_the_reason(tmp_path, fault, message):
    path = tmp_path / 'library.xlsx'
    target = path.with_suffix('.csv')
    original = b'SMILES,code_name,energy\nCCO,original,123\n'
    target.write_bytes(original)
    descriptors = pd.DataFrame({'ID': ['A', 'B'], 'energy': [1., 2.]})
    identifiers = pd.DataFrame({'ID': ['A', 'B'], 'SMILES': ['CCO', 'CCN']})
    if fault == 'no_smiles':
        identifiers = identifiers.drop(columns='SMILES')
    elif fault == 'no_join_key':
        identifiers = identifiers.rename(columns={'ID': 'unknown_id'})
    elif fault == 'duplicate_identifiers':
        identifiers.loc[1, 'ID'] = 'A'
    elif fault == 'invalid_smiles':
        identifiers.loc[1, 'SMILES'] = 'invalid[[['
    elif fault == 'unmatched_identifier':
        identifiers.loc[1, 'ID'] = 'absent'
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        if fault == 'no_descriptor':
            descriptors.to_excel(writer, sheet_name='unexpected', index=False)
            identifiers.to_excel(writer, sheet_name='also_unexpected', index=False)
        else:
            descriptors.to_excel(writer, sheet_name='Descriptors', index=False)
            if fault != 'no_identifiers':
                identifiers.to_excel(writer, sheet_name='Identifiers', index=False)
    finished, errors = _convert(path)
    assert finished == []
    assert len(errors) == 1 and message in errors[0]
    assert target.read_bytes() == original
    assert not list(tmp_path.glob('.molssi-*'))


def test_atomic_csv_write_failure_and_schema_validation(tmp_path, monkeypatch):
    target = tmp_path / 'export.csv'
    target.write_text('SMILES,code_name,x\nCCO,A,1\n', encoding='utf-8')
    original = target.read_bytes()
    def fail_replace(source, destination):
        assert Path(source).is_file() and Path(destination) == target
        raise PermissionError('replacement blocked')
    monkeypatch.setattr(molssi.os, 'replace', fail_replace)
    with pytest.raises(PermissionError, match='replacement blocked'):
        molssi.write_csv_atomic(pd.DataFrame({'x': [2]}), target)
    assert target.read_bytes() == original
    assert not list(tmp_path.glob('.molssi-*'))
    with pytest.raises(ValueError, match='missing 2 required columns: a, z'):
        molssi.validate_molssi_test_csv(target, ['z', 'a', 'x'])
