import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert._internal.argument_parser import set_options
from robert.utils import prepare_sets
from robert._internal._mvl_search import search, choose_with_tolerance, floating_refine


@pytest.mark.parametrize('p,budget,error', [(5, 128, 'rmse'), (30, 48, 'rmse'),
                                         (5, 128, 'mae'), (5, 128, 'r2'),
                                         (7, 128, 'rmse'), (8, 256, 'rmse')])
def test_bounded_search_finds_signal_and_ignores_test(tmp_path, p, budget, error):
    rng = np.random.default_rng(33)
    X = pd.DataFrame(rng.normal(size=(90, p)), columns=[f'x{i:02}' for i in range(p)])
    y = 4*X.x00 + rng.normal(0, .03, len(X))
    args = set_options(dict(y='target', names='Name', model=['MVL'],
        kfold=3, repeat_kfolds=2, mvl_max_subsets=budget, ml_workers=1, error_type=error,
        mvl_exhaustive_max=min(p, 8)))
    args.log = SimpleNamespace(write=lambda message: None)
    args.destination = tmp_path
    (tmp_path / 'Raw_data/No_PFI').mkdir(parents=True)
    owner = SimpleNamespace(args=args)
    frame = X.assign(target=y, Name=[f'p{i:03}' for i in range(len(X))])
    data = prepare_sets(owner, frame, X, y, None, 'Name', None, None, None, BO_opt=True)
    model = dict(model='MVL', params={}, type='reg', error_type=error,
                 kfold=3, repeat_kfolds=2, seed=0, X_descriptors=list(X),
                 generation=dict(schema_version=1))
    result, selected = search(owner, model, data)
    assert 'x00' in result['X_descriptors']
    assert len(result['X_descriptors']) < p
    trace = json.loads((tmp_path / 'Raw_data/No_PFI/MVL_search.json').read_text())
    assert len(trace['screened']) <= budget
    assert len(trace['evaluated']) <= args.mvl_finalists
    assert result['generation']['evaluations'] == len(trace['evaluated'])
    assert result['generation']['screened_subsets'] == len(trace['screened'])
    if p <= 8:
        assert len(trace['screened']) == 2**p - 1
    else:
        assert {'forward', 'backward', 'regularization'} <= {r['origin'] for r in trace['screened']}
    data['y_test'] = data['y_test'] * 100000
    data['X_test_scaled'] = data['X_test_scaled'] * -100000
    repeated, _ = search(owner, model, data)
    assert repeated == result


def test_tolerance_prefers_simpler_subset():
    rows = [dict(columns=['a', 'b'], loss=1.), dict(columns=['a'], loss=1.005),
            dict(columns=['c'], loss=1.1)]
    assert choose_with_tolerance(rows, 'rmse', .01)['columns'] == ['a']
    assert choose_with_tolerance(rows, 'rmse', 0)['columns'] == ['a', 'b']


def test_floating_search_can_undo_an_early_choice_with_a_fixed_budget():
    losses = {(0,): 1., (0, 1): .7, (1,): .2, (0, 2): .8, (2,): .1}
    edges = {(0,): [((0, 1), 'floating_add')],
             (0, 1): [((1,), 'floating_drop'), ((0, 2), 'swap')],
             (1,): [((2,), 'swap')]}
    cache = {(0,): dict(loss=1., origin='seed')}
    def evaluate(key, origin):
        if key not in cache and len(cache) < 5:
            cache[key] = dict(loss=losses[key], origin=origin)
        return cache.get(key)
    floating_refine(evaluate, cache, 5, lambda key: edges.get(key, []), [(0,)])
    assert len(cache) == 5
    assert min(cache, key=lambda key: cache[key]['loss']) == (2,)
    assert cache[(1,)]['origin'] == 'floating_drop'
    assert cache[(2,)]['origin'] == 'swap'
