"""Replicate identities and optional whole-group/chronological test holdouts."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert._internal._data_policy import curate_replicates, metadata_holdout, scaffold_groups
from robert._internal._errors import RobertError
from robert._internal.argument_parser import set_options
from robert.curate import curate
from robert.generate import generate


def _owner(tmp_path, **kwargs):
    args = set_options(dict(y='y', names='name', ignore=['name', 'note'], **kwargs))
    args.log = SimpleNamespace(write=lambda message: None)
    args.destination = tmp_path
    return SimpleNamespace(args=args)


@pytest.mark.parametrize('policy,expected', [('drop_exact', 3), ('keep', 4), ('mean', 2)])
def test_identifiers_and_ignored_metadata_do_not_hide_replicates(tmp_path, policy, expected):
    frame = pd.DataFrame({'name': ['a', 'b', 'c', 'd'], 'note': list('abcd'),
                          'x': [1., 1., 1., 2.], 'y': [2., 2., 5., 8.]})
    original = frame.copy()
    result = curate_replicates(_owner(tmp_path, replicate_policy=policy), frame)
    assert len(result) == expected
    if policy == 'mean':
        assert result.y.tolist() == [3., 8.]
    audit = pd.read_csv(tmp_path / 'replicates.csv')
    assert audit.name.tolist() == ['a', 'b', 'c']
    pd.testing.assert_frame_equal(frame, original)


def test_error_policy_rejects_repeated_predictors_with_conflicting_targets(tmp_path):
    frame = pd.DataFrame({'name': ['a', 'b'], 'x': [1., 1.], 'y': [2., 3.]})
    with pytest.raises(RobertError, match='Repeated predictor rows'):
        curate_replicates(_owner(tmp_path, replicate_policy='error'), frame)
    with pytest.raises(RobertError, match='classification labels cannot be averaged'):
        curate_replicates(_owner(tmp_path, replicate_policy='mean', type='clas'), frame)


def test_partition_metadata_prevents_merging_different_experiments(tmp_path):
    frame = pd.DataFrame({'name': ['a', 'b'], 'x': [1., 1.], 'y': [2., 2.], 'batch': ['A', 'B']})
    owner = _owner(tmp_path, group_column='batch')
    owner.args.ignore.append('batch')
    assert len(curate_replicates(owner, frame)) == 2


@pytest.mark.parametrize('policy', ['drop_exact', 'mean', 'error'])
def test_fixed_test_rows_cannot_define_training_replicates(tmp_path, policy):
    frame = pd.DataFrame({'name': ['a', 'b', 'c'], 'x': [1., 1., 1.],
                          'y': [2., 2., 2.], 'Set': ['Training', 'Test', 'Test']})
    result = curate_replicates(_owner(tmp_path, replicate_policy=policy), frame)
    pd.testing.assert_frame_equal(result, frame)


@pytest.mark.parametrize('mode,column,values', [
    ('group', 'group_column', ['A']*7+['B']*4+['C']*9),
    ('time', 'time_column', [3]*7+[1]*4+[2]*9),
    ('time', 'time_column', ['2024-03-01']*7+['2024-01-01']*4+['2024-02-01']*9),
])
def test_metadata_holdout_preserves_groups_and_time_ties(tmp_path, mode, column, values):
    frame = pd.DataFrame({'meta': values})
    options = _owner(tmp_path, split=mode, **{column: 'meta'}).args
    test = metadata_holdout(frame, options, 4)
    train = np.setdiff1d(np.arange(len(frame)), test)
    assert set(frame.meta.iloc[train]).isdisjoint(frame.meta.iloc[test])
    if mode == 'time':
        assert max(frame.meta.iloc[train]) < min(frame.meta.iloc[test])
    np.testing.assert_array_equal(test, metadata_holdout(frame, options, 4))


def test_scaffold_related_molecules_and_acyclics_remain_together(tmp_path):
    pytest.importorskip('rdkit')
    values = ['Cc1ccccc1', 'Oc1ccccc1', 'c1ccncc1', 'CC', 'CCC', 'CCCC']
    groups = scaffold_groups(values)
    assert groups[0] == groups[1]
    assert groups[3] == groups[4] == groups[5]
    options = _owner(tmp_path, split='scaffold', smiles_column='SMILES').args
    selected = metadata_holdout(pd.DataFrame({'SMILES': values}), options, 2)
    remaining = np.setdiff1d(np.arange(len(values)), selected)
    assert set(np.array(groups)[selected]).isdisjoint(np.array(groups)[remaining])
    with pytest.raises(RobertError, match='Invalid SMILES'):
        scaffold_groups(['not-a-molecule'])


@pytest.mark.parametrize('mode,key', [('group', 'group_column'), ('time', 'time_column')])
def test_single_group_is_rejected_instead_of_divided(tmp_path, mode, key):
    options = _owner(tmp_path, split=mode, **{key: 'meta'}).args
    with pytest.raises(RobertError, match='at least two distinct'):
        metadata_holdout(pd.DataFrame({'meta': [1]*10}), options, 2)


@pytest.mark.parametrize('mode,key', [('group', 'group_column'), ('time', 'time_column')])
def test_real_curation_generate_retains_metadata_and_saved_test_assignments(tmp_path, monkeypatch, mode, key):
    monkeypatch.chdir(tmp_path)
    frame = pd.DataFrame({'name': [f'row-{i:02}' for i in range(40)],
                          'x': np.arange(40.), 'y': np.arange(40.)**2, 'meta': np.repeat(range(8), 5)})
    frame.to_csv('input.csv', index=False)
    curate(csv_name='input.csv', names='name', y='y', model=['MVL'], rfecv_filter=False,
           split=mode, **{key: 'meta'})
    # No repeat of metadata arguments: load them from the CURATE options artifact.
    generate(model=['MVL'], pfi_filter=False, kfold=3, repeat_kfolds=1, all_models=False)
    db = pd.read_csv('GENERATE/Best_model/No_PFI/MVL_db.csv')
    params = pd.read_csv('GENERATE/Best_model/No_PFI/MVL.csv')
    assert params['split'][0] == mode
    assert 'meta' not in __import__('json').loads(params.X_descriptors[0])
    test = db[db.Set == 'Test']
    train = db[db.Set != 'Test']
    assert set(train.meta).isdisjoint(test.meta)
    if mode == 'time':
        assert train.meta.max() < test.meta.min()


def test_api_can_use_group_metadata_without_requiring_it_for_new_predictions(tmp_path):
    from robert import RobertModel

    X = pd.DataFrame({'x': np.arange(30.), 'batch': np.repeat(list('ABCDEF'), 5)})
    y = pd.Series(2*X.x+np.sin(X.x), name='response')
    model = RobertModel(checkml=False, workdir=tmp_path, model=['MVL'], filter_mode='no_pfi', pfi_filter=False,
                        rfecv_filter=False, kfold=3, repeat_kfolds=1,
                        split='group', group_column='batch').fit(X, y)
    assert model.input_features_ == ['x']
    assert np.isfinite(model.predict(X[['x']])).all()
    db = pd.read_csv(tmp_path / 'GENERATE/Best_model/No_PFI/MVL_db.csv')
    assert set(db.loc[db.Set == 'Test', 'batch']).isdisjoint(db.loc[db.Set != 'Test', 'batch'])
