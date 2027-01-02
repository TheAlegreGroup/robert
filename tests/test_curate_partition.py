"""Holdout perturbations must not change fitted CURATE choices or CV data."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robert.curate import curate
from robert.generate import generate
from robert._internal._curate_partition import saved_test_points


@pytest.mark.parametrize('model,mode', [('MVL', 'standard'), ('RF', 'standard'), ('MVL', 'light')])
def test_curate_filters_and_pearson_ignore_test_rows(tmp_path, monkeypatch, model, mode):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(815)
    frame = pd.DataFrame(rng.normal(size=(45, 15)), columns=[f'x{i:02}' for i in range(15)])
    frame['target'] = 3*frame.x00 - frame.x01 + rng.normal(0, .1, 45)
    frame['Name'] = [f'row-{i:03}' for i in range(45)]
    frame['Set'] = ['Training']*36 + ['Test']*9
    frame.loc[2, 'x03'] = np.nan
    from robert import curate as module
    from robert import utils
    matrices = []
    original = module.pearson_map
    def capture(owner, data, *args, **kwargs):
        assert data.Set.eq('Training').all()
        matrices.append(original(owner, data, *args, **kwargs))
    monkeypatch.setattr(module, 'pearson_map', capture)
    outputs = []
    for iteration in range(2):
        changed = frame.copy()
        if iteration:
            changed.loc[36:, [f'x{i:02}' for i in range(15)]] *= 10000
            changed.loc[36:, 'target'] = np.arange(9)*-100000
        changed.to_csv('input.csv', index=False)
        destination = tmp_path / f'curate-{iteration}'
        curate(csv_name='input.csv', y='target', names='Name', model=[model], mvl_curation=mode,
               kfold=3, repeat_kfolds=1, output_mode='scores', ml_workers=1,
               destination=destination)
        result = pd.read_csv(destination / f'input_CURATE_{model}.csv').sort_values('Name').reset_index(drop=True)
        history = json.loads((destination / 'curation_methods.json').read_text())
        assert history['options']['partition_strategy'] == 'USER_SET'
        outputs.append(result.loc[result.Set.eq('Training')].reset_index(drop=True))
        assert result.Set.value_counts().to_dict() == {'Training': 36, 'Test': 9}
        assert not result.isna().any().any()
    pd.testing.assert_frame_equal(outputs[0], outputs[1])
    pd.testing.assert_frame_equal(matrices[0], matrices[1])


def test_generate_reuses_curate_partition_and_pfi_subset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(15)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=list('abcd'))
    X.assign(target=2*X.a + rng.normal(0, .1, 40), Name=[f'p{i:03}' for i in range(40)]).to_csv('input.csv', index=False)
    options = dict(names='Name', model=['MVL'], kfold=3, repeat_kfolds=1,
                   output_mode='scores', ml_workers=1)
    curate(csv_name='input.csv', y='target', **options)
    history = json.loads(Path('CURATE/curation_methods.json').read_text())
    assert history['options']['partition_strategy'] == 'EVEN'
    before = pd.read_csv('CURATE/input_CURATE_MVL.csv').set_index('Name').Set.sort_index()
    generate(seed=19, test_set=.4, pfi_epochs=1, **options)
    for variant, stem in [('No_PFI', 'MVL'), ('PFI', 'MVL_PFI')]:
        after = pd.read_csv(f'GENERATE/Raw_data/{variant}/{stem}_db.csv').set_index('Name').Set.sort_index()
        pd.testing.assert_series_equal(before, after)
    plain = pd.read_csv('GENERATE/Raw_data/No_PFI/MVL.csv').iloc[0]
    pfi = pd.read_csv('GENERATE/Raw_data/PFI/MVL_PFI.csv').iloc[0]
    assert set(ast.literal_eval(pfi.X_descriptors)) <= set(json.loads(plain.X_descriptors))
    assert 'Set' not in json.loads(plain.X_descriptors)
    # A raw input in the same folder need not carry CURATE's optional metadata.
    generate(csv_name='input.csv', y='target', mvl_search=False, pfi_epochs=1, **options)
    raw_run = pd.read_csv('GENERATE/Raw_data/No_PFI/MVL_db.csv')
    assert raw_run.Set.value_counts().to_dict() == {'Training': 32, 'Test': 8}


@pytest.mark.parametrize('labels', [['Test']*4, ['Training', '', 'Test'], ['Training', None]])
def test_invalid_saved_partitions_fail(labels):
    with pytest.raises(Exception, match='Set must'):
        saved_test_points(pd.DataFrame({'Set': labels}))


def test_missing_test_descriptors_do_not_change_curate_or_generate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(61)
    frame = pd.DataFrame(rng.normal(size=(48, 4)), columns=list('abcd'))
    frame['target'] = 3*frame.a - 2*frame.b + rng.normal(0, .1, len(frame))
    frame['Name'] = [f'p{i:03}' for i in range(len(frame))]
    frame['Set'] = ['Training']*36 + ['Test']*12
    frame.loc[2, 'c'] = np.nan
    options = dict(names='Name', y='target', model=['MVL'], auto_type=False,
                   corr_filter_x=False, corr_filter_y=False, rfecv_filter=False,
                   screening_controls=False, kfold=3, repeat_kfolds=1,
                   output_mode='scores', ml_workers=1)
    snapshots = []
    for iteration in range(2):
        changed = frame.copy()
        if iteration:
            changed.loc[changed.Set.eq('Test'), list('abcd')] = np.nan
            changed.loc[changed.Set.eq('Test'), 'target'] = -100000.
        changed.to_csv('input.csv', index=False)
        curate(csv_name='input.csv', **options)
        curated = pd.read_csv('CURATE/input_CURATE.csv')
        assert curated.Set.value_counts().to_dict() == {'Training': 36, 'Test': 12}
        generate(csv_name='CURATE/input_CURATE.csv', **options)
        snapshots.append((curated.loc[curated.Set.eq('Training')].reset_index(drop=True),
                          Path('GENERATE/Raw_data/PFI/MVL_pfi_selection.json').read_bytes()))
    pd.testing.assert_frame_equal(snapshots[0][0], snapshots[1][0])
    assert snapshots[0][1] == snapshots[1][1]


@pytest.mark.parametrize('auto_fill', [True, False])
def test_generate_loader_learns_missingness_and_imputation_from_training_only(tmp_path, auto_fill):
    from types import SimpleNamespace
    from robert import utils
    from robert._internal.argument_parser import set_options
    frame = pd.DataFrame({'a': np.arange(30.), 'b': np.arange(30.)**2,
                          'target': np.arange(30.), 'Name': [f'p{i:03}' for i in range(30)],
                          'Set': ['Training']*24 + ['Test']*6})
    if auto_fill:
        frame.loc[1, 'b'] = np.nan
    args = set_options(dict(y='target', names='Name', ignore=['Name', 'Set'],
                            auto_type=False, auto_fill=auto_fill, kfold=3, repeat_kfolds=1))
    args.log = SimpleNamespace(write=lambda message: None)
    obj = SimpleNamespace(args=args)
    outputs = []
    for iteration in range(2):
        changed = frame.copy()
        if iteration:
            changed.loc[24:, ['a', 'b']] = np.nan
        path = tmp_path / f'input-{iteration}.csv'
        changed.to_csv(path, index=False)
        result, X, y = utils.load_database(obj, path, 'generate', print_info=False)
        assert len(result) == len(frame)
        assert list(X) == ['a', 'b']
        outputs.append(X.iloc[:24])
    pd.testing.assert_frame_equal(outputs[0], outputs[1])


def test_curate_preserves_matching_aqme_descriptor_generation_history(tmp_path, monkeypatch):
    from robert._internal._provenance import record_feature_generation
    monkeypatch.chdir(tmp_path)
    frame = pd.DataFrame(dict(Name=[f'mol-{i}' for i in range(30)],
                              HOMO=np.arange(30.), target=np.arange(30.) * 2))
    source = Path('AQME-ROBERT_interpret_input.csv')
    frame.to_csv(source, index=False)
    origin = record_feature_generation(source, version='2.1.0',
        commands=[['python', '-m', 'aqme', '--qdescp', '--input', 'AQME_indiv.csv']],
        options={'descriptor_level': 'interpret'})
    curate(csv_name=str(source), y='target', names='Name', model=['MVL'],
           kfold=3, repeat_kfolds=1, output_mode='scores', ml_workers=1, rfecv_filter=False)
    history = json.loads(Path('CURATE/curation_methods.json').read_text())
    assert history['feature_generation'] == origin
    assert history['options']['partition_strategy'] == 'EVEN'
