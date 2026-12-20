"""RF's W055 screening objective, using training-pool predictions only."""
from contextlib import contextmanager
from contextvars import ContextVar
import math

import numpy as np


# PDF policy W055: ordinary CV, stress validation, gap, consistency.
RF_WEIGHTS = (.6, .2, .2, 0.)
PROTOCOL = 'rf_cv_stress_gap_v1'
_legacy = ContextVar('robert_legacy_rf_objective', default=False)


@contextmanager
def legacy_objective():
    """Allow benchmark adapters to evaluate the original 50/50 objective."""
    token = _legacy.set(True)
    try:
        yield
    finally:
        _legacy.reset(token)


def enabled(model_data):
    return (not _legacy.get() and model_data.get('model', '').upper() == 'RF'
            and (model_data.get('type'), model_data.get('error_type'))
            in (('reg', 'rmse'), ('clas', 'mcc')))


def training_predictions(model_data, estimator, data):
    """Collect in-fold and OOF predictions from the same CV fits, without test rows."""
    from robert.utils import repeated_kfold_cv

    training = {key: value for key, value in data.items()
                if 'test' not in key.lower() and 'external' not in key.lower()}
    training['X_test_scaled'] = data['X_train_scaled'].iloc[:0].copy()
    training['y_test'] = data['y_train'].iloc[:0].copy()
    training['_reuse_evaluation'] = False
    predictions = repeated_kfold_cv(model_data, estimator, training, False, reuse=False)
    for key in ('y_pred_train_all', 'y_pred_train', 'y_pred_train_sd', 'y_pred_train_infold'):
        data[key] = predictions[key]
    return data


def target(model_data, data):
    """Match W055's measured component definitions and maximization convention."""
    from robert.utils import get_prediction_results

    y = np.asarray(data['y_train'])
    cv = float(data[f"{model_data['error_type']}_train"])
    train = float(get_prediction_results(model_data, y, data['y_pred_train_infold'])[2])
    if model_data['type'] == 'reg':
        scale = float(np.ptp(y))
        if not math.isfinite(scale) or scale <= 0:
            return None
        gap_quality = min(1., train / cv) if cv > 1e-12 * scale else 1.
        values = (-cv, -float(data['rmse_up_bottom']), -.2 * scale * (1-gap_quality), 0.)
    else:
        if data['classification_validation']['status'] != 'available':
            return None
        gap_quality = math.exp(-max(0., train-cv) / .3)
        values = (cv, float(data['mcc_leverage']), 2*gap_quality-1, 0.)
    result = float(sum(weight * value for weight, value in zip(RF_WEIGHTS, values) if weight))
    if not math.isfinite(result):
        raise ValueError('RF screening produced a nonfinite objective.')
    return result
