from pathlib import Path
import json
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest

import robert.aqme as aqme_module


def test_aqme_optimizations_move_with_other_raw_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'AQME').mkdir()
    for stage in ('CSEARCH', 'CMIN', 'QDESCP'):
        (tmp_path / stage).mkdir()
        (tmp_path / stage / 'calculation.dat').write_text(stage)
    source = tmp_path / 'molecules.csv'
    source.write_text('code_name,SMILES\na,CO\n')
    aqme_module.move_aqme()
    for stage in ('CSEARCH', 'CMIN', 'QDESCP'):
        assert not (tmp_path / stage).exists()
        assert (tmp_path / 'AQME' / stage / 'calculation.dat').read_text() == stage
    assert source.is_file()


def test_atomic_list_descriptors_are_filtered_with_pandas_string_columns(tmp_path):
    source = pd.DataFrame({'code_name': ['a', 'b'], 'SMILES': ['CO', 'CCO'],
                           'notes': ['[keep original metadata]', 'second molecule']})
    result = source.assign(HOMO=[-1.0, -2.0], atomic_charges=['[0.1, -0.1]', '[0.2, -0.2]'])
    path = tmp_path / 'descriptors.csv'
    result.to_csv(path, index=False)
    aqme_module.filter_atom_prop(path, source)
    filtered = pd.read_csv(path)
    assert 'atomic_charges' not in filtered
    assert filtered['notes'].tolist() == source['notes'].tolist()
    assert filtered['HOMO'].tolist() == [-1.0, -2.0]


def test_aqme_output_uses_csv_name_when_input_path_is_absolute(tmp_path, monkeypatch):
    """Keep an absolute input path out of the generated descriptor CSV name."""
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "external_test.csv"
    pd.DataFrame({
        "code_name": ["mol_1", "mol_2"],
        "SMILES": ["CCO", "CCC"],
        "target": [1.0, 2.0],
    }).to_csv(source, index=False)

    monkeypatch.setattr(
        aqme_module,
        "load_database",
        lambda _runner, csv_target, _job_type, print_info=False: (
            pd.read_csv(csv_target), None, None
        ),
    )

    def fake_run_aqme(_runner, command, _keywords):
        input_csv = command[command.index("--input") + 1]
        result = pd.read_csv(input_csv)
        result["HOMO"] = [-1.0, -2.0]
        result.to_csv("AQME-ROBERT_interpret_AQME_indiv.csv", index=False)

    monkeypatch.setattr(aqme_module.aqme, "run_aqme", fake_run_aqme)
    runner = object.__new__(aqme_module.aqme)
    runner.args = SimpleNamespace(
        descp_lvl="interpret",
        ignore=[],
        nprocs=1,
        qdescp_keywords="",
        log=SimpleNamespace(write=lambda _message: None),
    )

    runner.run_csearch_qdescp(str(source), aqme_test=True)

    output = tmp_path / "AQME-ROBERT_interpret_external_test.csv"
    assert output.is_file()
    assert pd.read_csv(output)["HOMO"].tolist() == [-1.0, -2.0]


@pytest.fixture
def aqme_case(tmp_path, monkeypatch):
    """Exercise the complete handoff while substituting only the external calculation."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        aqme_module, 'load_database',
        lambda _runner, path, _job_type, print_info=False: (
            pd.read_csv(path, converters={'code_name': str}), None, None
        ),
    )
    messages = []
    runner = object.__new__(aqme_module.aqme)
    runner.args = SimpleNamespace(
        descp_lvl='interpret', ignore=[], nprocs=1, qdescp_keywords='',
        log=SimpleNamespace(write=messages.append),
    )

    def run(frame, make_output, level='interpret'):
        runner.args.descp_lvl = level
        source = tmp_path / 'input.csv'
        frame.to_csv(source, index=False)

        def fake_run(_runner, command, _keywords):
            path = Path(command[command.index('--input') + 1])
            current = pd.read_csv(path, converters={'code_name': str})
            output = make_output(current, path.stem)
            if output is not None:
                output.to_csv(f'AQME-ROBERT_{level}_{path.stem}.csv', index=False)

        monkeypatch.setattr(aqme_module.aqme, 'run_aqme', fake_run)
        runner.run_csearch_qdescp(str(source), aqme_test=True)
        return pd.read_csv(f'AQME-ROBERT_{level}_input.csv', converters={'code_name': str})

    return run, messages


@pytest.mark.parametrize('level', ['interpret', 'denovo', 'full'])
@pytest.mark.parametrize('multiple_smiles', [False, True])
def test_descriptor_rows_follow_molecule_ids(aqme_case, level, multiple_smiles):
    run, _ = aqme_case
    source = pd.DataFrame({
        'code_name': ['mol_b', 'mol_a', 'mol_c'], 'target': [2., 1., 3.],
        'SMILES': ['CCC', 'CCO', 'CC'],
    })
    if multiple_smiles:
        source = source.rename(columns={'SMILES': 'SMILES_sub'})
        source['SMILES_solvent'] = ['O', 'CO', 'CCO']

    def reversed_output(current, stem):
        offset = 100 if stem.endswith('_solvent') else 0
        current['HOMO'] = [offset + 2., offset + 1., offset + 3.]
        # Column order also need not match AQME's input.
        return current[['HOMO', 'SMILES', 'code_name']].iloc[::-1]

    result = run(source, reversed_output, level)
    pd.testing.assert_frame_equal(result[source.columns], source)
    assert result['HOMO_sub' if multiple_smiles else 'HOMO'].tolist() == [2., 1., 3.]
    if multiple_smiles:
        assert result['HOMO_solvent'].tolist() == [102., 101., 103.]
    assert not Path('CSEARCH/sdf_temp').exists()


@pytest.mark.parametrize('multiple_smiles', [False, True])
def test_missing_calculations_preserve_rows_without_shifting_descriptors(aqme_case, multiple_smiles):
    run, messages = aqme_case
    source = pd.DataFrame({
        'code_name': ['a', 'b', 'c'], 'SMILES': ['CCO', 'CCC', 'CC'], 'target': [1., 2., 3.],
    })
    if multiple_smiles:
        source = source.rename(columns={'SMILES': 'SMILES_sub'})
        source['SMILES_solvent'] = ['O', 'CO', 'CCO']

    def partial_output(current, stem):
        current['HOMO'] = [10., 20., 30.]
        # Different calculations can fail for each descriptor block.
        return current.iloc[[1, 0] if stem.endswith('_solvent') else [2, 1]]

    result = run(source, partial_output)
    pd.testing.assert_frame_equal(result[source.columns], source)
    column = 'HOMO_sub' if multiple_smiles else 'HOMO'
    assert pd.isna(result.loc[0, column])
    assert result[column].iloc[1:].tolist() == [20., 30.]
    if multiple_smiles:
        assert result['HOMO_solvent'].iloc[:2].tolist() == [10., 20.]
        assert pd.isna(result.loc[2, 'HOMO_solvent'])
    assert any('retained with missing descriptor values' in message for message in messages)


def test_identical_smiles_keep_descriptor_fallback(aqme_case):
    run, _ = aqme_case
    source = pd.DataFrame({'code_name': ['a', 'b'], 'SMILES': ['CCO', 'CCO'], 'target': [1., 2.]})

    def one_calculation(current, _stem):
        current['HOMO'] = [10., 20.]
        return current.iloc[[1]]

    result = run(source, one_calculation)
    assert result['code_name'].tolist() == ['a', 'b']
    assert result['HOMO'].tolist() == [20., 20.]


def test_identical_smiles_with_different_charge_do_not_share_descriptors(aqme_case):
    run, _ = aqme_case
    source = pd.DataFrame({
        'code_name': ['a', 'b'], 'SMILES': ['CCO', 'CCO'],
        'charge': [0, 1], 'target': [1., 2.],
    })
    result = run(source, lambda current, _stem: current.assign(HOMO=[10., 20.]).iloc[[1]])
    assert pd.isna(result.loc[0, 'HOMO'])
    assert result.loc[1, 'HOMO'] == 20.


@pytest.mark.parametrize('bad_ids', [['a', 'a'], ['a', 'unexpected'], ['a', '']])
def test_invalid_output_identifiers_are_rejected(aqme_case, bad_ids):
    run, _ = aqme_case
    source = pd.DataFrame({'code_name': ['a', 'b'], 'SMILES': ['CCO', 'CCC'], 'target': [1., 2.]})

    def invalid_output(current, _stem):
        current['code_name'] = bad_ids
        current['HOMO'] = [10., 20.]
        return current

    with pytest.raises(ValueError, match='code_name'):
        run(source, invalid_output)
    assert not Path('AQME-ROBERT_interpret_input.csv').exists()


def test_stale_descriptor_outputs_do_not_enter_the_current_run(aqme_case):
    run, _ = aqme_case
    pd.DataFrame({'code_name': ['old'], 'STALE': [999.]}).to_csv(
        'AQME-ROBERT_interpret_AQME_indiv_old.csv', index=False,
    )
    source = pd.DataFrame({'code_name': ['a', 'b'], 'SMILES': ['CCO', 'CCC'], 'target': [1., 2.]})
    result = run(source, lambda current, _stem: current.assign(HOMO=[10., 20.]))
    assert 'STALE' not in result.columns
    assert result['HOMO'].tolist() == [10., 20.]


def test_success_without_new_output_cannot_reuse_a_stale_file(aqme_case):
    run, _ = aqme_case
    source = pd.DataFrame({'code_name': ['a', 'b'], 'SMILES': ['CCO', 'CCC'], 'target': [1., 2.]})
    source.assign(HOMO=[999., 999.]).to_csv('AQME-ROBERT_interpret_AQME_indiv.csv', index=False)
    with pytest.raises(FileNotFoundError, match='expected descriptor output'):
        run(source, lambda _current, _stem: None)


def test_failed_aqme_subprocess_is_propagated(monkeypatch):
    runner = object.__new__(aqme_module.aqme)

    def failed_run(command, **kwargs):
        assert kwargs['check'] is True
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(aqme_module.subprocess, 'run', failed_run)
    with pytest.raises(subprocess.CalledProcessError):
        runner.run_aqme(['python', '-m', 'aqme'], '--nprocs 1')


def test_successful_descriptor_generation_records_version_and_executed_commands(tmp_path, monkeypatch):
    import importlib.metadata
    import sys
    from robert._internal._provenance import find_feature_generation
    monkeypatch.chdir(tmp_path)
    pd.DataFrame(dict(code_name=['a', 'b'], SMILES=['CO', 'CCO'], target=[1., 2.])).to_csv('input.csv', index=False)
    monkeypatch.setattr(aqme_module, 'load_database', lambda _runner, path, *_args, **_kwargs:
                        (pd.read_csv(path), None, None))
    monkeypatch.setattr(importlib.metadata, 'version', lambda package: '2.0.1')
    monkeypatch.setitem(sys.modules, 'aqme', SimpleNamespace(__version__='2.1.0'))
    monkeypatch.setattr(sys, 'argv', ['robert', '--aqme', '--csv_name', 'input.csv', '--y', 'target'])
    calls = []
    def fake_subprocess(command, **kwargs):
        assert kwargs['check'] is True
        calls.append(list(command))
        assert command[-2:] == ['--sample', '7']
        input_path = Path(command[command.index('--input') + 1])
        frame = pd.read_csv(input_path).assign(HOMO=[-1., -2.])
        frame.to_csv(f'AQME-ROBERT_interpret_{input_path.stem}.csv', index=False)
    monkeypatch.setattr(aqme_module.subprocess, 'run', fake_subprocess)
    runner = object.__new__(aqme_module.aqme)
    runner.args = SimpleNamespace(descp_lvl='interpret', ignore=[], nprocs=1,
                                  qdescp_keywords='--sample 7', command_line=True,
                                  log=SimpleNamespace(write=lambda _message: None))
    runner.run_csearch_qdescp('input.csv')
    path = Path('AQME-ROBERT_interpret_input.csv')
    history = find_feature_generation(path)
    assert history['version'] == '2.1.0'
    assert history['commands'] == calls
    assert history['workflow_command'] == sys.argv
    assert history['options']['smiles_columns'] == ['SMILES']
    assert history['options']['descriptor_level'] == 'interpret'


def test_aqme_provenance_sidecar_rolls_back_with_its_descriptor_csv(tmp_path):
    from robert._internal._output import preserve_outputs
    path = tmp_path / 'AQME-ROBERT_interpret_input.aqme_methods.json'
    path.write_text(json.dumps({'previous': True}))
    with pytest.raises(RuntimeError, match='failed'):
        with preserve_outputs(tmp_path):
            path.write_text(json.dumps({'incomplete': True}))
            raise RuntimeError('failed')
    assert json.loads(path.read_text()) == {'previous': True}
