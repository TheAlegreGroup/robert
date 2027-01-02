"""Exact, bounded, in-memory prediction reuse for one workflow."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Integral
import pickle
from functools import wraps

_cache = ContextVar('robert_evaluation_cache', default=None)
_MAX_BYTES = 64 * 1024 * 1024


@contextmanager
def evaluation_scope():
    if _cache.get() is not None:
        yield
        return
    token = _cache.set({'items': OrderedDict(), 'bytes': 0})
    try:
        yield
    finally:
        _cache.reset(token)


def repeatable(estimator):
    """Preserve explicitly stateful/unseeded imported estimators' fit behavior."""
    if not hasattr(estimator, 'get_params'):
        return False
    return all(not (key.endswith('warm_start') and value) and
               not (key.endswith('random_state') and not isinstance(value, Integral))
               for key, value in estimator.get_params(deep=True).items())


def prediction_key(model_data, estimator, data, full):
    if _cache.get() is None or not repeatable(estimator):
        return None
    from joblib import hash
    # DataFrame/Series hashes include column names, indices, values and dtypes.
    # Fold seeds remain repeat positions 0..repeats-1, not the PFI seed policy.
    inputs = {key: data.get(key) for key in ('X_train_scaled', 'y_train', 'names_train')}
    if full:
        inputs.update({key: data.get(key) for key in ('X_test_scaled', 'X_external_scaled')})
    try:
        return hash(('ordinary-pooled-v1', model_data['type'], int(model_data['kfold']),
                     int(model_data['repeat_kfolds']), type(estimator), estimator.get_params(), inputs, full))
    except (TypeError, pickle.PicklingError):
        return None


def get(key):
    if key is None or key not in _cache.get()['items']:
        return None
    items = _cache.get()['items']
    items.move_to_end(key)
    return pickle.loads(items[key])  # only this process's own numeric predictions


def put(key, predictions):
    if key is None:
        return
    payload = pickle.dumps(predictions, protocol=pickle.HIGHEST_PROTOCOL)
    if len(payload) > _MAX_BYTES:
        if not isinstance(predictions, dict):
            return
        predictions = {key: value for key, value in predictions.items() if key != '_cv_models'}
        payload = pickle.dumps(predictions, protocol=pickle.HIGHEST_PROTOCOL)
        if len(payload) > _MAX_BYTES:
            return
    state = _cache.get()
    old = state['items'].pop(key, b'')
    state['bytes'] -= len(old)
    while state['items'] and state['bytes'] + len(payload) > _MAX_BYTES:
        _, removed = state['items'].popitem(last=False)
        state['bytes'] -= len(removed)
    state['items'][key] = payload
    state['bytes'] += len(payload)


def retention_id(model_data):
    from joblib import hash
    return hash((model_data['model'], model_data['type'], model_data['params'], model_data['X_descriptors']))


def fitted_id(model_data, X, y):
    from joblib import hash
    import numpy as np
    return hash((retention_id(model_data), np.ascontiguousarray(X), np.ascontiguousarray(y)))


def reuse_objective(function):
    """Reuse exact development evaluations, independently of labels and holdouts."""
    @wraps(function)
    def run(owner, model, data):
        from robert.utils import load_model
        from robert._internal._rf_objective import enabled as rf_enabled
        from robert._internal._nn_objective import enabled as nn_enabled
        from joblib import hash
        estimator = load_model(owner, model['model'], **model['params'])
        key = None
        if _cache.get() is not None and repeatable(estimator):
            inputs = {name: data.get(name) for name in (
                'X_train', 'X_train_scaled', 'y_train', 'names_train',
                'classification_validation')}
            protocol = {name: model.get(name) for name in (
                'model', 'type', 'error_type', 'kfold', 'repeat_kfolds', 'seed',
                'X_descriptors', 'classification_validation')}
            for name in ('kfold', 'repeat_kfolds', 'seed'):
                if protocol[name] is not None:
                    protocol[name] = int(protocol[name])
            key = hash(('development-objective-v1', protocol, type(estimator),
                        estimator.get_params(), inputs, rf_enabled(model), nn_enabled(model)))
        cached = get(key)
        if cached is not None:
            fields, diagnostics = cached
            model.update(fields)
            data.update(diagnostics)
            return model
        result = function(owner, model, data)
        fields = {name: value for name, value in result.items()
                  if name.startswith('combined_') or name in (
                      'classification_validation', 'ordinary_cv_score', 'leverage_score',
                      'objective_weights', 'optimization_protocol')}
        diagnostics = {name: value for name, value in data.items()
                       if ('test' not in name.lower() and 'external' not in name.lower()) and
                       (name.startswith(('y_pred_train', 'y_sorted_cv', 'y_pred_sorted_cv',
                                           'rmse_', 'mae_', 'r2_', 'acc_', 'f1_', 'mcc_'))
                        or name == 'classification_validation')}
        put(key, (fields, diagnostics))
        return result
    return run
