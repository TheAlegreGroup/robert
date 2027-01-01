"""Strict reduced outputs, bounded search and preservation of old reduced controls."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert import utils
from robert.generate import generate
from robert.curate import curate
from robert.verify import verify
from robert.predict import predict
from robert._internal.argument_parser import set_options
from robert._internal._pfi_search import select_candidate, subset_sizes


def owner(tmp_path, **options):
    args = set_options(options)
    args.destination = tmp_path
    args.log = SimpleNamespace(write=lambda message: None)
    (tmp_path / 'Raw_data/PFI').mkdir(parents=True)
    return SimpleNamespace(args=args)


@pytest.mark.parametrize('metric,sign', [('rmse', 1), ('mcc', -1)])
def test_five_extra_subsets_preserve_retuned_controls_and_objective(tmp_path, monkeypatch, metric, sign):
    import robert._internal._pfi_search as search
    obj = owner(tmp_path, pfi_mode='validate', pfi_retune=2)
    X = pd.DataFrame(np.arange(100.).reshape(10, 10), columns=list('abcdefghij'))
    data = dict(X_train=X, X_train_scaled=X, y_train=pd.Series(np.arange(10.)))
    base = dict(model='RF', type='reg' if sign == 1 else 'clas', error_type=metric,
                params={}, X_descriptors=list(X), **{f'combined_{metric}': sign*.1})
    proposed = dict(base, X_descriptors=['a', 'b'], **{f'combined_{metric}': sign*5.})
    monkeypatch.setattr(search, 'local_parameters', lambda *args: iter([{'tag': 1}, {'tag': 2}]))
    calls = []
    def evaluate(obj, model, selected):
        columns = model['X_descriptors']
        assert list(selected['X_train_scaled']) == columns
        calls.append((tuple(columns), model['params']))
        loss = {9: 1., 1: 100., 5: 2., 7: 3., 3: 1.005}.get(len(columns), 5.)
        if model['params']:
            loss = 3. if model['params']['tag'] == 1 else 4.
        return dict(model, **{f'combined_{metric}': sign*loss})
    monkeypatch.setattr(utils, 'BO_metrics', evaluate)
    selected, _ = select_candidate(obj, base, proposed, data, ranked=list(reversed(X.columns)))
    audit = json.loads((tmp_path / 'Raw_data/PFI/RF_pfi_selection.json').read_text())
    assert audit['additional_subsets'] == audit['subset_budget'] == 5
    assert len(calls) == 7  # Two original retunings, five subsets; no new BO runs.
    assert len({columns for columns, params in calls if not params}) == 5
    assert audit['previous_reduced_loss'] == 3.
    assert sign*selected[f'combined_{metric}'] <= 3.
    assert set(selected['X_descriptors']) < set(X)
    assert selected['X_descriptors'] == [c for c in X if c in selected['X_descriptors']]
    assert [row['origin'] for row in audit['candidates']].count('pruned_retuned') == 2


def test_simplicity_tolerance_cannot_worsen_old_reduced_objective(tmp_path, monkeypatch):
    obj = owner(tmp_path)
    X = pd.DataFrame(np.zeros((12, 4)), columns=list('abcd'))
    data = dict(X_train=X, X_train_scaled=X, y_train=pd.Series(np.arange(12.)))
    base = dict(model='MVL', type='reg', error_type='rmse', params={},
                X_descriptors=list(X), combined_rmse=.5)
    proposed = dict(base, X_descriptors=['a', 'b'], combined_rmse=1.)
    monkeypatch.setattr(utils, 'BO_metrics', lambda obj, model, data: dict(model, combined_rmse=1.005))
    selected, _ = select_candidate(obj, base, proposed, data)
    assert selected['X_descriptors'] == ['a', 'b']
    assert selected['combined_rmse'] == 1.


def test_small_search_space_never_repeats_a_size():
    assert list(subset_sizes(1, [1], 5)) == []
    assert sorted(subset_sizes(4, [2], 5)) == [1, 3, 4]
    assert len(list(subset_sizes(40, [3], 5))) == 5


@pytest.mark.parametrize('width', [1, 2])
def test_real_mvl_search_reuses_objectives_and_handles_unavailable_reduction(tmp_path, monkeypatch, width):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(30, width)), columns=list('ab')[:width])
    y = X.sum(axis=1) + rng.normal(0, .03, len(X))
    X.assign(target=y, Name=[f'p{i:03}' for i in range(len(X))],
             Set=['Training']*24 + ['Test']*6).to_csv('input.csv', index=False)
    calls = []
    original = utils.load_n_predict
    def evaluate(obj, model, data, **kwargs):
        if kwargs.get('BO_opt'):
            calls.append(tuple(model['X_descriptors']))
        return original(obj, model, data, **kwargs)
    monkeypatch.setattr(utils, 'load_n_predict', evaluate)
    generate(csv_name='input.csv', names='Name', y='target', model=['MVL'], auto_type=False,
             screening_controls=False, kfold=3, repeat_kfolds=1, output_mode='scores', ml_workers=1)
    audit = json.loads(Path('GENERATE/Raw_data/PFI/MVL_pfi_selection.json').read_text())
    assert len(calls) == len(set(calls))  # Search and PFI share the same exact evaluations.
    path = Path('GENERATE/Raw_data/PFI/MVL_PFI.csv')
    if width == 1:
        assert audit['status'] == 'reduction_unavailable'
        assert not path.exists()
        assert not list(Path('GENERATE/All_models/PFI').rglob('*.csv'))
    else:
        assert audit['status'] == 'selected'
        assert len(audit['selected_columns']) == 1
        assert path.exists()


@pytest.mark.parametrize('all_models', [True, False])
def test_single_descriptor_workflow_skips_pfi_and_never_calculates_checkml(tmp_path, monkeypatch, all_models):
    import checkml.report as report_module
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(report_module.report, '__init__',
                        lambda *a, **k: pytest.fail('A training/prediction stage calculated CheckML scores'))
    rng = np.random.default_rng(815)
    x = rng.normal(size=24)
    pd.DataFrame(dict(x=x, target=2*x+rng.normal(0, .1, len(x)),
                      Name=[f'p{i:03}' for i in range(len(x))])).to_csv('input.csv', index=False)
    settings = dict(names='Name', y='target', model=['MVL'], auto_type=False,
                    all_models=all_models, kfold=3, repeat_kfolds=1,
                    output_mode='scores', explanations=False, ml_workers=1)
    curate(csv_name='input.csv', **settings)
    generate(csv_name='CURATE/input_CURATE.csv', **settings)
    verify(all_models=all_models, output_mode='scores', explanations=False)
    predict(all_models=all_models, output_mode='scores', explanations=False)
    assert Path('PREDICT/MVL_No_PFI.csv').is_file()
    assert not Path('PREDICT/MVL_PFI.csv').exists()
    assert not Path('PREDICT/evaluation_results.json').exists()
    assert not Path('GENERATE/Best_model/PFI').exists()


def test_api_identifies_no_pfi_fallback_when_reduction_is_unavailable(tmp_path):
    from robert import RobertModel
    X = pd.DataFrame({'x': np.arange(24.)})
    y = (2*X.x + np.sin(X.x)).rename('target')
    model = RobertModel(checkml=False, workdir=tmp_path, model=['MVL'],
                        kfold=3, repeat_kfolds=1, output_mode='scores',
                        explanations=False, ml_workers=1)
    with pytest.warns(UserWarning, match='PFI reduction unavailable'):
        model.fit(X, y)
    assert model.filter_mode == 'pfi'
    assert model.filter_mode_ == model.best_model_info()['filter_mode'] == 'no_pfi'
    assert not list((tmp_path / 'GENERATE/Best_model/PFI').glob('*.csv'))
    assert np.isfinite(model.predict(X)).all()
