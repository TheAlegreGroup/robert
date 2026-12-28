"""Fixed, reproducible randomization controls for a submitted model specification."""

import copy
import json

import numpy as np

from robert._internal._errors import RobertError
from robert._internal._cv import cv_repeat_seeds

# Reuse the first five seeds of the standard ten-repeat CV schedule.
# These control data randomization only; estimator parameters and CV seeds stay fixed.
RANDOMIZATION_SEEDS = cv_repeat_seeds()[:5]
RANDOMIZATION_LOG_PREFIX = 'Randomization controls: '


def randomized_data(data, kind, seed):
    """Randomize only the development/CV pool, retaining positional alignment."""
    result = copy.deepcopy(data)
    rng = np.random.default_rng(seed)
    n = len(data['y_train'])
    if kind == 'y_shuffle':
        order = rng.permutation(n)
        labels = data['y_train']
        if hasattr(labels, 'iloc'):
            result['y_train'].iloc[:] = np.asarray(labels)[order]
        else:
            result['y_train'] = np.asarray(labels)[order].copy()
    elif kind == 'x_shuffle':
        width = data['X_train_scaled'].shape[1]
        orders = [rng.permutation(n) for _ in range(width)]
        # Apply the same column permutations to raw/scaled copies; never mutate the inputs.
        for key in ('X_train', 'X_train_scaled'):
            if key not in data:
                continue
            if hasattr(result[key], 'iloc'):
                for column, order in enumerate(orders):
                    # Preserve each column's dtype instead of forming a mixed
                    # object array, which Pandas 3 rejects for numeric columns.
                    result[key].isetitem(column, data[key].iloc[order, column].array.copy())
            else:
                original = np.asarray(data[key])
                for column, order in enumerate(orders):
                    result[key][:, column] = original[order, column]
    else:
        raise ValueError(f'Unknown randomization control: {kind}')
    return result


def evaluate_control(owner, data, model_data, kind):
    """One pooled repeated-CV metric per draw; average metrics, never predictions."""
    from robert.utils import load_model, repeated_kfold_cv, get_prediction_results

    metric_names = ('r2', 'mae', 'rmse') if model_data['type'] == 'reg' else ('acc', 'f1', 'mcc')
    metric = model_data['error_type'].lower()
    values = []
    for seed in RANDOMIZATION_SEEDS:
        randomized = randomized_data(data, kind, seed)
        randomized['_ml_workers'] = getattr(getattr(owner, 'args', None), 'ml_workers', 1)
        model = load_model(owner, model_data['model'], **model_data['params'])
        evaluated = repeated_kfold_cv(model_data, model, randomized, BO_opt=True, reuse=False)
        predictions = np.asarray(evaluated['y_pred_train_all'])
        observed = np.repeat(np.asarray(evaluated['y_train']), predictions.shape[1])
        measured = get_prediction_results(model_data, observed, predictions.reshape(-1))
        value = float(dict(zip(metric_names, measured))[metric])
        if not np.isfinite(value):
            raise RobertError(f'VERIFY {kind}, randomization seed {seed}: nonfinite {metric.upper()}; '
                              'the five-seed control cannot be summarized.')
        values.append(value)
    with np.errstate(over='ignore', invalid='ignore'):
        mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
    if not np.isfinite([mean, sd]).all():
        raise RobertError(f'VERIFY {kind}: mean/SD overflow; inspect the five randomization results.')
    return {'values': values, 'mean': mean, 'sd': sd}


def read_control_summary(lines, suffix):
    """Read exact control metrics from new logs; old logs legitimately have no summary."""
    active = None
    result = None
    for line in lines:
        if '------- ' in line and '(No PFI)' in line:
            active = 'No PFI'
        elif '------- ' in line and 'with PFI' in line:
            active = 'PFI'
        if active == suffix and RANDOMIZATION_LOG_PREFIX in line:
            result = json.loads(line.split(RANDOMIZATION_LOG_PREFIX, 1)[1])
    return result
