"""Validation-fold permutation rankings and bounded post-selection retuning.

All inputs come from the development pool. Selection objectives are tuning
scores, not unbiased estimates of the complete feature-selection procedure.
The saved test partition is reserved for subsequent assessment.
"""

import copy
import json
from numbers import Integral
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.preprocessing import StandardScaler

from robert._internal._cv import make_cv
from robert._internal._errors import RobertError
from robert._internal._mvl_search import choose_with_tolerance, subset_data


# Reviewed original/fresh cohorts: promote only model/task combinations with
# positive mean changes in both draws. Unlisted pairs retain the legacy policy.
# No additional hyperparameter trials are enabled by these defaults.
PFI_DEFAULTS = {
    **{('reg', model): ('cv', 'validate') for model in ('RF', 'GB', 'ADAB', 'GP', 'RIDGE')},
    **{('clas', model): ('cv', 'legacy') for model in ('RF', 'GP')},
}


def default_policy(model):
    """Resolve by the evaluated model, without mutating shared run options."""
    return PFI_DEFAULTS.get((model.get('type'), model['model'].upper()), ('train', 'legacy'))


def importance_mode(args, model):
    mode = getattr(args, 'pfi_importance', 'auto')
    if mode == 'auto':
        return 'cv' if model['model'].upper() == 'MVL' else default_policy(model)[0]
    return mode


def selection_mode(args, model):
    if model['model'].upper() == 'MVL':
        return args.mvl_pfi_mode
    mode = args.pfi_mode
    return default_policy(model)[1] if mode == 'auto' else mode


def validation_importance(owner, data, model):
    """One shuffled CV pass; each importance uses unseen fold observations."""
    from robert.utils import get_scoring_key, load_model
    X = data['X_train']
    y = np.asarray(data['y_train'])
    scoring = get_scoring_key(model['type'], model['error_type'])
    scorer = get_scorer(scoring)
    cv = make_cv(y, model['type'], owner.args.kfold, repeats=None, random_state=owner.args.seed,
                 context='PFI validation folds')
    values, baselines, weights = [], [], []
    for train, valid in cv.split(X, y):
        # Fit scaling within the ranking fold as well as the estimator.
        scaler = StandardScaler().fit(X.iloc[train])
        fit_X = scaler.transform(X.iloc[train])
        valid_X = scaler.transform(X.iloc[valid])
        estimator = load_model(owner, model['model'], **copy.deepcopy(model['params']))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            estimator.fit(fit_X, y[train])
        importance = permutation_importance(estimator, valid_X, y[valid], scoring=scoring,
            n_repeats=owner.args.pfi_epochs, random_state=owner.args.seed, n_jobs=1)
        values.append(importance.importances_mean)
        baselines.append(scorer(estimator, valid_X, y[valid]))
        weights.append(len(valid))
    means = np.average(values, axis=0, weights=weights)
    baseline = float(np.average(baselines, weights=weights))
    threshold = owner.args.pfi_threshold * max(abs(baseline), abs(float(means.max())))
    columns = list(X.columns)
    ranked = sorted(columns, key=lambda col: (-means[columns.index(col)], col))
    discarded = [col for col in ranked if means[columns.index(col)] < threshold]
    owner.args.log.write(f'   o PFI rankings calculated on {owner.args.kfold} internal validation folds.')
    return discarded, ranked


def local_parameters(owner, model, count):
    """Deterministic local proposals, with integer grid and original BO bounds."""
    from robert.utils import BO_hyperparams, model_adjust_params, round_int_param
    # The default GP classifier has no free kernel parameters. Optimizer
    # restarts cannot change its fit, so do not spend CV trials on that knob.
    if (model['model'] == 'GP' and model['type'] == 'clas' and
            model['params'].get('kernel') is None):
        return
    bounds = BO_hyperparams(model['model'])
    rng = np.random.default_rng(owner.args.seed)
    seen = {json.dumps(model['params'], sort_keys=True)}
    for _ in range(count * 10):
        params = copy.deepcopy(model['params'])
        for name, limits in bounds.items():
            lower, upper = limits[:2]
            value = params.get(name, (lower+upper)/2)
            # Multiplicative changes preserve useful scales for regularization.
            if name in ('alpha', 'C', 'learning_rate') and value > 0:
                value *= np.exp(rng.uniform(-np.log(3), np.log(3)))
            else:
                value += rng.uniform(-.15, .15) * (upper-lower)
            value = float(np.clip(value, lower, upper))
            params[name] = round_int_param(value, limits) if len(limits) >= 3 else value
        params = model_adjust_params(owner, model['model'], params)
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            yield params
            if len(seen)-1 >= count:
                break


def select_candidate(owner, base, proposed, data, proposed_data=None):
    """Compare unpruned, pruned and locally retuned pruned candidates by CV."""
    from robert.utils import BO_metrics
    args = owner.args
    is_mvl = base['model'] == 'MVL'
    mode = selection_mode(args, base)
    tolerance = args.mvl_tolerance if is_mvl else args.pfi_tolerance
    if mode not in ('legacy', 'validate'):
        raise RobertError('PFI mode must be auto, legacy or validate (MVL: legacy or validate).')
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 1:
        raise RobertError('PFI tolerance must be between 0 and 1.')
    count = args.pfi_retune
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise RobertError('pfi_retune must be a nonnegative integer.')
    metric = base['error_type'].lower()
    sign = 1 if metric in ('rmse', 'mae') else -1
    def candidate(model, origin, evaluated_data):
        return dict(columns=list(model['X_descriptors']),
                    loss=sign*float(model[f'combined_{metric}']), model=model, origin=origin,
                    data=copy.deepcopy(evaluated_data))
    candidates = [candidate(base, 'unpruned', data), candidate(proposed, 'pruned',
        proposed_data if proposed_data is not None else subset_data(data, proposed['X_descriptors']))]
    changed = list(base['X_descriptors']) != list(proposed['X_descriptors'])
    if changed and not is_mvl and mode == 'validate':
        selected_data = subset_data(data, proposed['X_descriptors'])
        for params in local_parameters(owner, base, count):
            model = copy.deepcopy(proposed)
            model['params'] = params
            model = BO_metrics(owner, model, selected_data)
            candidates.append(candidate(model, 'pruned_retuned', selected_data))
    # Explicit caps constrain every eligible candidate, including the control.
    eligible = candidates
    if args.pfi_max > 0:
        eligible = [row for row in candidates if len(row['columns']) <= args.pfi_max]
    chosen = choose_with_tolerance(eligible, metric, tolerance) if mode == 'validate' else candidates[1]
    audit = dict(protocol='pfi_validation_v2', mode=mode, importance=importance_mode(args, base),
        requested_mode=args.mvl_pfi_mode if is_mvl else args.pfi_mode,
        requested_importance=getattr(args, 'pfi_importance', 'auto'), retune_budget=count,
        explicit_cap=args.pfi_max, error_type=metric, tolerance=tolerance,
        base_columns=candidates[0]['columns'], proposed_columns=candidates[1]['columns'],
        base_loss=candidates[0]['loss'], proposed_loss=candidates[1]['loss'],
        selected_columns=chosen['columns'], selected_origin=chosen['origin'],
        candidates=[{k: row[k] for k in ('columns', 'loss', 'origin')} |
                    {'params': row['model']['params']} for row in candidates])
    path = args.destination / f'Raw_data/PFI/{base["model"]}_pfi_selection.json'
    path.write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    generation = chosen['model'].get('generation')
    if generation:
        generation = json.loads(generation) if isinstance(generation, str) else copy.deepcopy(generation)
        generation['pfi'] = {key: audit[key] for key in (
            'mode', 'importance', 'retune_budget', 'selected_origin')}
        generation['pfi']['evaluations'] = len(candidates)
        generation['pfi']['retuned_candidates'] = sum(row['origin'] == 'pruned_retuned' for row in candidates)
        chosen['model']['generation'] = json.dumps(generation)
    args.log.write(f'   o {base["model"]} PFI: {len(candidates)} CV candidates compared; '
                   f'{chosen["origin"]}, {len(chosen["columns"])} descriptors retained.')
    # Keep the already evaluated model/data pair; selecting it needs no extra fits.
    return chosen['model'], subset_data(chosen['data'], chosen['columns'])
