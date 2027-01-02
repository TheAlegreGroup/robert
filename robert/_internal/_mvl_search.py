"""Deterministic, bounded descriptor search followed by ordinary MVL refits.

Cheap OLS screening reuses the production fold memberships. Only a small
shortlist reaches the full ROBERT objective, retaining custom objective adapters.
No test targets or test descriptors participate in proposal generation/ranking.
"""

import copy
import itertools
import json
import warnings

import numpy as np
from sklearn.linear_model import enet_path
from sklearn.metrics import r2_score

from robert._internal._cv import make_cv
from robert._internal._errors import RobertError


def subset_data(data, columns):
    result = data.copy()
    for key in ('X_train', 'X_train_scaled', 'X_test', 'X_test_scaled',
                'X_external', 'X_external_scaled'):
        if key in data:
            result[key] = data[key].loc[:, columns].copy()
    result['X_descriptors'] = list(columns)
    return result


def choose_with_tolerance(candidates, error_type, tolerance):
    """Use relative loss tolerance; R2 uses an absolute score tolerance."""
    best = min(row['loss'] for row in candidates)
    allowance = tolerance * max(abs(best), np.finfo(float).eps) if error_type in ('mae', 'rmse') else tolerance
    eligible = [row for row in candidates if row['loss'] <= best + allowance]
    return min(eligible, key=lambda row: (len(row['columns']), row['loss'], tuple(row['columns'])))


def floating_refine(evaluate, cache, budget, neighbors, seeds, rounds=4):
    """Share a fixed remaining budget across distinct starting subsets.

    Neighbors interleave additions, deletions and swaps. Moving only to a
    strictly better (loss, size, membership) tuple prevents revisiting cycles.
    """
    seeds = list(dict.fromkeys(tuple(key) for key in seeds))
    for number, seed in enumerate(seeds):
        quota = (budget - len(cache)) // (len(seeds) - number)
        stop = len(cache) + quota
        current = seed
        for _ in range(rounds):
            if len(cache) >= stop:
                break
            choices = [(cache[current]['loss'], len(current), current)]
            for key, origin in neighbors(current):
                if len(cache) >= stop:
                    break
                key = tuple(sorted(key))
                row = evaluate(key, origin)
                if row is not None:
                    choices.append((row['loss'], len(key), key))
            winner = min(choices)
            if winner >= (cache[current]['loss'], len(current), current):
                break
            current = winner[2]


def search(owner, model_data, data):
    from robert.utils import BO_metrics

    args = owner.args
    budget = getattr(args, 'mvl_max_subsets', 256)
    finalists = getattr(args, 'mvl_finalists', 8)
    exhaustive = getattr(args, 'mvl_exhaustive_max', 8)
    tolerance = getattr(args, 'mvl_tolerance', .01)
    refine = getattr(args, 'mvl_refine', True)
    if not isinstance(refine, bool):
        raise RobertError('mvl_refine must be True or False.')
    for name, value in (('mvl_max_subsets', budget), ('mvl_finalists', finalists),
                        ('mvl_exhaustive_max', exhaustive)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RobertError(f'{name} must be a positive integer.')
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 1:
        raise RobertError('mvl_tolerance must be between 0 and 1.')
    columns = list(data['X_train_scaled'].columns)
    X = data['X_train_scaled'].to_numpy(dtype=float)
    y = np.asarray(data['y_train'], dtype=float)
    p = len(columns)
    folds = [pair for repeat in range(args.repeat_kfolds)
             for pair in make_cv(y, 'reg', args.kfold, repeats=None, random_state=repeat).split(X)]
    order = np.argsort(y, kind='stable')
    sorted_folds = list(make_cv(y, 'reg', args.kfold, repeats=None, shuffle=False).split(X))
    metric = args.error_type.lower()

    def loss(actual, predicted):
        if metric == 'mae':
            return float(np.mean(np.abs(actual - predicted)))
        if metric == 'rmse':
            return float(np.sqrt(np.mean((actual - predicted)**2)))
        return -float(r2_score(actual, predicted))

    cache = {}

    def evaluate(indices, origin):
        key = tuple(sorted(indices))
        if not key or key in cache or len(cache) >= budget:
            return cache.get(key)
        design = X[:, key]
        def predict(train, valid):
            # Centering mirrors sklearn LinearRegression and handles rank deficiency.
            center = design[train].mean(axis=0)
            target_mean = y[train].mean()
            coef = np.linalg.lstsq(design[train] - center, y[train] - target_mean, rcond=None)[0]
            return (design[valid] - center) @ coef + target_mean
        actual, predicted = [], []
        for train, valid in folds:
            actual.extend(y[valid])
            predicted.extend(predict(train, valid))
        ordinary = loss(np.asarray(actual), np.asarray(predicted))
        boundary = max(loss(y[order[valid]], predict(order[train], order[valid]))
                       for train, valid in (sorted_folds[0], sorted_folds[-1]))
        row = dict(columns=[columns[i] for i in key], loss=(ordinary + boundary)/2,
                   origin=origin)
        if np.isfinite(row['loss']):
            cache[key] = row
        else:
            raise RobertError('MVL subset screening produced a nonfinite validation loss.')
        return row

    evaluate(range(p), 'all')
    if p <= exhaustive and 2**p - 1 <= budget:
        for size in range(1, p + 1):
            for indices in itertools.combinations(range(p), size):
                evaluate(indices, 'exhaustive')
    else:
        # Local refinement gets a reserved quarter of the total screening
        # budget, rather than adding an unbounded second search.
        greedy_budget = max(1, budget - budget//4) if refine else budget
        # Regularization proposes supports; all candidates are refitted with OLS.
        centered = X - X.mean(axis=0)
        target = y - y.mean()
        path_proposals = []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for ratio in (1., .5):
                _, coefs, _ = enet_path(centered, target, l1_ratio=ratio,
                                        n_alphas=24, eps=1e-3, max_iter=500)
                for coef in coefs.T:
                    key = tuple(np.flatnonzero(np.abs(coef) > 1e-10))
                    if key and key not in path_proposals:
                        path_proposals.append(key)
        # Reserve at least half the budget for bidirectional greedy selection.
        for indices in path_proposals[:max(1, budget//4)]:
            if len(cache) >= greedy_budget:
                break
            evaluate(indices, 'regularization')
        correlations = np.abs(centered.T @ target)
        ranked = sorted(range(p), key=lambda i: (-correlations[i], columns[i]))
        # Bound the greedy neighborhood too; p can greatly exceed n.
        pool = ranked[:min(p, 24)]
        forward = []
        backward = list(pool)
        forward_limit = max(len(cache), greedy_budget * 2//3)
        while len(forward) < len(pool) and len(cache) < forward_limit:
            choices = []
            for i in pool:
                if i not in forward:
                    row = evaluate(forward + [i], 'forward')
                    if row is not None:
                        choices.append((row['loss'], i))
                    if len(cache) >= forward_limit:
                        break
            if not choices:
                break
            forward.append(min(choices)[1])
        if len(cache) < greedy_budget:
            evaluate(backward, 'backward')
        while len(backward) > 1 and len(cache) < greedy_budget:
            choices = []
            for i in backward:
                row = evaluate([j for j in backward if j != i], 'backward')
                if row is not None:
                    choices.append((row['loss'], i))
                if len(cache) >= greedy_budget:
                    break
            if not choices:
                break
            backward.remove(min(choices)[1])

        if refine and len(cache) < budget:
            def neighbors(key):
                inside = set(key)
                design = centered[:, key]
                coef = np.linalg.lstsq(design, target, rcond=None)[0]
                residual = target - design @ coef
                residual_scores = np.abs(centered.T @ residual)
                outside = sorted((i for i in range(p) if i not in inside),
                                 key=lambda i: (-residual_scores[i], columns[i]))
                drops = sorted(key, key=lambda i: (abs(coef[key.index(i)]), columns[i]))
                additions = ((tuple(key) + (i,), 'floating_add') for i in outside)
                deletions = ((tuple(j for j in key if j != i), 'floating_drop')
                             for i in drops if len(key) > 1)
                swaps = ((tuple(j for j in key if j != old) + (new,), 'swap')
                         for new in outside for old in drops)
                for group in itertools.zip_longest(additions, deletions, swaps):
                    for neighbor in group:
                        if neighbor is not None:
                            yield neighbor
            ranked_keys = sorted(cache, key=lambda key: (cache[key]['loss'], len(key), key))
            seeds, sizes = [], set()
            for key in ranked_keys:
                if len(key) not in sizes:
                    seeds.append(key)
                    sizes.add(len(key))
                if len(seeds) == 3:
                    break
            floating_refine(evaluate, cache, budget, neighbors, seeds)

    ranked = sorted(cache.values(), key=lambda row: (row['loss'], len(row['columns']), row['columns']))
    # Include the simplest near-optimal screening subset and the all-feature control.
    simple = choose_with_tolerance(ranked, metric, tolerance)
    shortlist = [simple, cache[tuple(range(p))]]
    shortlist.extend(ranked)
    evaluated, seen = [], set()
    for proposal in shortlist:
        key = tuple(proposal['columns'])
        if key in seen:
            continue
        seen.add(key)
        candidate = copy.deepcopy(model_data)
        candidate.update(params={}, X_descriptors=list(key))
        candidate = BO_metrics(owner, candidate, subset_data(data, list(key)))
        objective = candidate[f'combined_{metric}']
        evaluated.append(dict(columns=list(key), loss=-objective if metric == 'r2' else objective, model=candidate))
        if len(evaluated) >= finalists:
            break
    chosen = choose_with_tolerance(evaluated, metric, tolerance)
    trace = dict(protocol='bounded_mvl_subsets_v2', screening_budget=budget,
                 refinement=refine, exhaustive_max=exhaustive,
                 finalists_budget=finalists, tolerance=tolerance, screened=ranked,
                 evaluated=[{k: row[k] for k in ('columns', 'loss')} for row in evaluated],
                 selected=chosen['columns'])
    path = args.destination / 'Raw_data/No_PFI/MVL_search.json'
    path.write_text(json.dumps(trace, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if isinstance(chosen['model'].get('generation'), dict):
        chosen['model']['generation'].update(evaluations=len(evaluated), screened_subsets=len(cache),
                                              subset_budget=budget, finalists_budget=finalists)
    from robert._internal._mvl_candidates import save_search
    save_search(owner, evaluated, chosen, columns)
    args.log.write(f'\no  MVL descriptor search: {len(cache)}/{budget} subsets screened; '
                   f'{len(evaluated)}/{finalists} full-objective refits; '
                   f'{len(chosen["columns"])}/{p} descriptors retained (tolerance {tolerance:g}).')
    return chosen['model'], subset_data(data, chosen['columns'])
