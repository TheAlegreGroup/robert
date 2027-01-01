"""Development-only PFI ranking, retuning budgets and saved candidate controls."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert._internal.argument_parser import set_options
from robert._internal._pfi_search import importance_mode, selection_mode, validation_importance, select_candidate
from robert._internal._mvl_search import subset_data
from robert import utils


@pytest.mark.parametrize('kind,model', [('reg', m) for m in ('RF','GB','NN','ADAB','GP','RIDGE')] +
                         [('clas', m) for m in ('RF','GB','NN','ADAB','GP','LOGISTIC')])
@pytest.mark.parametrize('policy', ['explicit', 'auto'])
def test_pfi_models_preserve_control_and_ignore_test(tmp_path, kind, model, policy):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(48, 4)), columns=list('abcd'))
    y = pd.Series(3*X.a-X.b+rng.normal(0,.15,len(X)))
    if kind == 'clas':
        y = pd.Series((y > y.median()).astype(int))
    settings = dict(type=kind, y='target', names='Name', kfold=3, repeat_kfolds=1,
                    pfi_epochs=2, ml_workers=1)
    if policy == 'explicit':
        settings.update(pfi_retune=2, pfi_mode='validate', pfi_importance='cv')
    args = set_options(settings)
    args.destination = tmp_path
    args.log = SimpleNamespace(write=lambda message: None)
    (tmp_path/'Raw_data/PFI').mkdir(parents=True)
    owner = SimpleNamespace(args=args)
    bounds = utils.BO_hyperparams(model)
    params = {name:(lower[0]+lower[1])/2 for name,lower in bounds.items()}
    if 'n_estimators' in params:
        params['n_estimators'] = 10
    if model == 'GP':
        params['n_restarts_optimizer'] = 0
    params = utils.model_adjust_params(owner, model, params)
    frame = X.assign(target=y, Name=[f'p{i:03}' for i in range(len(X))])
    data = utils.prepare_sets(owner, frame, X, y, list(range(8)), 'Name', None,None,None, BO_opt=True)
    metric = 'rmse' if kind == 'reg' else 'mcc'
    base = dict(model=model,type=kind,params=params,error_type=metric,kfold=3,repeat_kfolds=1,
                seed=0,y='target',names='Name',X_descriptors=list(X),
                generation=json.dumps(dict(schema_version=1)))
    base = utils.BO_metrics(owner,base,data)
    discarded, ranked = utils.PFI_filter(owner,data,base)
    # Force a meaningful candidate membership while leaving the CV fits real.
    proposed = copy.deepcopy(base)
    proposed['X_descriptors'] = ['a','b']
    proposed = utils.BO_metrics(owner,proposed,subset_data(data,['a','b']))
    selected, selected_data = select_candidate(owner,base,proposed,data)
    audit = json.loads((tmp_path/f'Raw_data/PFI/{model}_pfi_selection.json').read_text())
    assert 2 <= len(audit['candidates']) <= 2 + args.pfi_retune + 5
    assert audit['additional_subsets'] <= 5
    assert audit['candidates'][0]['origin'] == 'unpruned'
    assert audit['candidates'][0]['params'] == params
    assert audit['mode'] == selection_mode(args, base)
    assert audit['importance'] == importance_mode(args, base)
    assert audit['retune_budget'] == args.pfi_retune
    history = json.loads(selected['generation'])['pfi']
    assert history['selected_origin'] == audit['selected_origin']
    assert history['evaluations'] == len(audit['candidates'])
    assert history['retuned_candidates'] == sum(row['origin'] == 'pruned_retuned' for row in audit['candidates'])
    if policy == 'auto':
        assert history['retuned_candidates'] == 0  # No automatic extra tuning fits.
    sign = 1 if kind == 'reg' else -1
    reduced = [row for row in audit['candidates'] if set(row['columns']) < set(base['X_descriptors'])]
    best = min(row['loss'] for row in reduced)
    allowance = .01*abs(best) if kind == 'reg' else .01
    assert sign*selected[f'combined_{metric}'] <= best+allowance+1e-12
    assert sign*selected[f'combined_{metric}'] <= audit['previous_reduced_loss']
    assert set(selected['X_descriptors']) < set(base['X_descriptors'])
    mutated = copy.deepcopy(data)
    mutated['y_test'] = mutated['y_test']*10000
    mutated['X_test'] = mutated['X_test']*10000
    mutated['X_test_scaled'] = mutated['X_test_scaled']*10000
    assert utils.PFI_filter(owner,mutated,base) == (discarded,ranked)
    again,_ = select_candidate(owner,base,proposed,mutated)
    assert again['params'] == selected['params']
    assert again['X_descriptors'] == selected['X_descriptors']
    assert list(selected_data['X_train_scaled']) == selected['X_descriptors']


@pytest.mark.parametrize('kind,model,importance,mode', [
    ('reg','RF','cv','validate'), ('reg','GB','cv','validate'),
    ('reg','ADAB','cv','validate'), ('reg','GP','cv','validate'),
    ('reg','RIDGE','cv','validate'), ('reg','NN','train','legacy'),
    ('clas','RF','cv','legacy'), ('clas','GP','cv','legacy'),
    ('clas','GB','train','legacy'), ('clas','NN','train','legacy'),
    ('clas','ADAB','train','legacy'), ('clas','LOGISTIC','train','legacy'),
    ('reg','MVL','cv','validate'), ('reg','UNBENCHMARKED','train','legacy'),
    ('clas','RIDGE','train','legacy'), ('reg','LOGISTIC','train','legacy'),
    ('reg','AdaB','cv','validate'),
])
def test_pfi_defaults_are_specific_to_model_and_task(kind, model, importance, mode):
    # The saved model type is authoritative even when run options differ.
    args = set_options(dict(type='clas' if kind == 'reg' else 'reg'))
    before = copy.deepcopy(vars(args))
    saved = dict(model=model,type=kind)
    assert importance_mode(args,saved) == importance
    assert selection_mode(args,saved) == mode
    assert args.pfi_retune == 0
    assert vars(args) == before


def test_pfi_explicit_overrides_are_independent():
    args = set_options({})
    model = dict(model='RF',type='reg')
    args.pfi_mode = 'legacy'
    assert selection_mode(args,model) == 'legacy'
    assert importance_mode(args,model) == 'cv'
    args.pfi_importance = 'train'
    assert importance_mode(args,model) == 'train'
    args.pfi_mode = 'auto'
    assert selection_mode(args,model) == 'validate'
    args.mvl_pfi_mode = 'legacy'
    assert selection_mode(args,dict(model='MVL',type='reg')) == 'legacy'


def test_pfi_folds_never_fit_importance_rows(monkeypatch):
    args = set_options(dict(kfold=3,pfi_epochs=1))
    args.log = SimpleNamespace(write=lambda message: None)
    owner = SimpleNamespace(args=args)
    X = pd.DataFrame({'a':np.arange(24.),'b':np.arange(24.)**2})
    class Estimator:
        def fit(self,X,y):
            self.seen = X.copy()
            return self
    import robert._internal._pfi_search as search
    monkeypatch.setattr(utils,'load_model',lambda *a,**kw:Estimator())
    monkeypatch.setattr(search,'get_scorer',lambda _:lambda *a:1.)
    calls = []
    def importance(estimator,values,*args,**kwargs):
        assert not any(np.allclose(a,b) for a in estimator.seen for b in values)
        calls.append(len(values))
        return SimpleNamespace(importances_mean=np.array([.5,.1]))
    monkeypatch.setattr(search,'permutation_importance',importance)
    validation_importance(owner,dict(X_train=X,y_train=np.arange(24.)),
                          dict(model='MVL',type='reg',error_type='rmse',params={}))
    assert calls == [8,8,8]


def test_fixed_gp_classifier_restart_trials_are_redundant():
    from robert._internal._pfi_search import local_parameters
    owner = SimpleNamespace(args=SimpleNamespace(type='clas',seed=0))
    X = np.random.default_rng(42).normal(size=(24,2))
    y = (X[:,0] > 0).astype(int)
    predictions = []
    for restarts in (0,3):
        estimator = utils.load_model(owner,'GP',n_restarts_optimizer=restarts,random_state=0)
        estimator.fit(X,y)
        assert estimator.kernel_.n_dims == 0
        predictions.append(estimator.predict_proba(X))
    np.testing.assert_array_equal(*predictions)
    model = dict(model='GP',type='clas',params=dict(n_restarts_optimizer=0,random_state=0))
    assert list(local_parameters(owner,model,3)) == []
