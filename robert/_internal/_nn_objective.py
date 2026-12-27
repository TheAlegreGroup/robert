"""NN screening objective, calculated from training-pool CV predictions only."""
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import json
import math
from pathlib import Path

import numpy as np


NN_WEIGHTS = (.6, .2, 0., .2)
PROTOCOL = 'nn_cv_stress_consistency_v1'
_legacy = ContextVar('robert_legacy_nn_objective', default=False)


@contextmanager
def legacy_objective():
    """Let benchmark adapters explicitly evaluate other weight combinations."""
    token = _legacy.set(True)
    try:
        yield
    finally:
        _legacy.reset(token)


def enabled(model_data):
    return (not _legacy.get() and model_data.get('model', '').upper() == 'NN'
            and (model_data.get('type'), model_data.get('error_type'))
            in (('reg', 'rmse'), ('clas', 'mcc')))


def target(model_data, data):
    """Match W090 exactly; no extra fits, in-fold predictions or test access."""
    from robert.utils import get_prediction_results, _classification_vote

    y = np.asarray(data['y_train'])
    oof = np.asarray(data['y_pred_train_all'])
    repeats = [float(get_prediction_results(model_data, y, oof[:, i])[2])
               for i in range(oof.shape[1])]
    if model_data['type'] == 'reg':
        scale = float(np.ptp(y))
        if not math.isfinite(scale) or scale <= 0:
            return None
        relative_sd = (float(np.std(repeats, ddof=1)) / float(np.mean(repeats))
                       if len(repeats) > 1 and np.mean(repeats) > 1e-12 * scale else 0.)
        consistency = (math.exp(-relative_sd / .25) + math.exp(
            -(4 * float(np.mean(np.std(oof, axis=1))) / scale) / .5)) / 2
        values = (-float(data['rmse_train']), -float(data['rmse_up_bottom']),
                  0., -.2 * scale * (1 - consistency))
    else:
        if data['classification_validation']['status'] != 'available':
            return None
        votes = np.asarray([_classification_vote(row) for row in oof])
        disagreement = np.mean(oof != votes[:, None], axis=1)
        macro = float(np.mean([np.mean(disagreement[y == label]) for label in np.unique(y)]))
        consistency = (math.exp(-float(np.std(repeats)) / .15) + math.exp(-macro / .25)) / 2
        values = (float(data['mcc_train']), float(data['mcc_leverage']), 0., 2 * consistency - 1)
    result = float(sum(weight * value for weight, value in zip(NN_WEIGHTS, values) if weight))
    if not math.isfinite(result):
        raise ValueError('NN screening produced a nonfinite objective.')
    return result


def single_layer_control(owner, model_data, data, params, best_target):
    """Cover a regularized one-layer topology the adaptive search can miss."""
    from robert import utils

    if (not getattr(owner.args, 'nn_control', True) or model_data['model'] != 'NN'
            or (model_data['type'], model_data['error_type'])
            not in (('reg', 'rmse'), ('clas', 'mcc'))):
        return params, best_target
    bounds = utils.BO_hyperparams('NN')
    candidate = dict(
        hidden_layer_1=int(sum(bounds['hidden_layer_1'][:2]) / 2),
        hidden_layer_2=0,
        max_iter=utils.round_int_param(sum(bounds['max_iter'][:2]) / 2, bounds['max_iter']),
        alpha=bounds['alpha'][1])
    before = utils.model_adjust_params(owner, 'NN', dict(params))
    adjusted = utils.model_adjust_params(owner, 'NN', dict(candidate))
    if before == adjusted:
        return params, best_target
    # Do not even copy held-out values into the control evaluation.
    training = copy.deepcopy({key: value for key, value in data.items()
                              if 'test' not in key.lower() and 'external' not in key.lower()})
    training['X_test_scaled'] = training['X_train_scaled'].iloc[:0].copy()
    training['y_test'] = training['y_train'].iloc[:0].copy()
    trial = copy.deepcopy(model_data)
    trial['params'] = adjusted
    control_target = float(utils.load_n_predict(owner, trial, training, BO_opt=True))
    selected = bool(control_target > best_target + 1e-12)
    if isinstance(model_data.get('generation'), dict):
        model_data['generation']['additional_control'] = dict(
            method='regularized single-layer NN', params=adjusted, selected=selected)
    owner.args.log.write(f'   o NN regularized single-layer control: objective={control_target:.8g}; '
                         f'selected={selected}')
    path = Path(owner.args.destination) / 'Raw_data' / 'No_PFI' / 'NN_control.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(before=before, candidate=adjusted, before_target=float(best_target),
                                    candidate_target=control_target, selected=selected),
                               indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return (candidate, control_target) if selected else (params, best_target)
