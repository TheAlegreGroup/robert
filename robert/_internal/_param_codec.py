"""Typed JSON parameters, with explicit opt-in for legacy executable payloads."""

import ast
import base64
from functools import lru_cache
import json
import math
import pickle

import numpy as np

from robert._internal._errors import RobertError

FORMAT_KEY = '__robert_safe_params__'
PICKLE_KEY = '__robert_pickled_param__'


@lru_cache(maxsize=1)
def _constructors():
    from sklearn.utils import all_estimators
    from sklearn.gaussian_process import kernels
    registry = {f'{cls.__module__}.{cls.__name__}': cls for _, cls in all_estimators()}
    for name in ('RBF', 'WhiteKernel', 'ConstantKernel', 'Matern', 'RationalQuadratic',
                 'ExpSineSquared', 'DotProduct', 'Exponentiation', 'Sum', 'Product', 'CompoundKernel', 'PairwiseKernel'):
        cls = getattr(kernels, name)
        registry[f'{cls.__module__}.{cls.__name__}'] = cls
    return registry


def _pickle_value(value, trusted):
    if trusted is not True:
        raise RobertError('This parameter artifact contains an executable pickle payload. Loading is blocked. '
                          'Only if you trust its creator and contents, pass trust_artifacts=True (CLI: '
                          '--trust_artifacts True), or deserialize_model_params(..., allow_unsafe_pickle=True). '
                          'Prefer regenerating the artifact with the current typed JSON format.')
    return pickle.loads(base64.b64decode(value, validate=True))


def encode(value, allow_unsafe_pickle=False):
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {'kind': 'float', 'value': str(value)}
    if type(value) is list:
        return {'kind': 'list', 'items': [encode(item, allow_unsafe_pickle) for item in value]}
    if type(value) is tuple:
        return {'kind': 'tuple', 'items': [encode(item, allow_unsafe_pickle) for item in value]}
    if type(value) is dict:
        return {'kind': 'dict', 'items': [[encode(key, allow_unsafe_pickle), encode(item, allow_unsafe_pickle)]
                                        for key, item in value.items()]}
    if isinstance(value, np.ndarray):
        return {'kind': 'array', 'dtype': str(value.dtype), 'items': encode(value.tolist(), allow_unsafe_pickle)}
    if isinstance(value, np.random.RandomState):
        return {'kind': 'random_state', 'state': encode(value.get_state(), allow_unsafe_pickle)}
    name = f'{type(value).__module__}.{type(value).__name__}'
    if _constructors().get(name) is type(value):
        return {'kind': 'sklearn', 'class': name, 'params': encode(value.get_params(deep=False), allow_unsafe_pickle)}
    if allow_unsafe_pickle is True:
        return {'kind': 'pickle', 'payload': base64.b64encode(pickle.dumps(value)).decode('ascii')}
    raise RobertError(f'Parameter type {name} has no supported JSON representation. Use supported sklearn '
                      'estimators/kernels and plain data, or explicitly enable trust_artifacts for trusted Python objects.')


def decode(value, allow_unsafe_pickle=False):
    if not isinstance(value, dict):
        return value
    kind = value.get('kind')
    if kind in ('list', 'tuple') and set(value) == {'kind', 'items'}:
        items = [decode(item, allow_unsafe_pickle) for item in value['items']]
        return tuple(items) if kind == 'tuple' else items
    if kind == 'dict' and set(value) == {'kind', 'items'}:
        return {decode(key, allow_unsafe_pickle): decode(item, allow_unsafe_pickle) for key, item in value['items']}
    if kind == 'float' and set(value) == {'kind', 'value'} and value['value'] in ('nan', 'inf', '-inf'):
        return float(value['value'])
    if kind == 'array' and set(value) == {'kind', 'dtype', 'items'}:
        return np.asarray(decode(value['items'], allow_unsafe_pickle), dtype=value['dtype'])
    if kind == 'random_state' and set(value) == {'kind', 'state'}:
        result = np.random.RandomState()
        result.set_state(decode(value['state'], allow_unsafe_pickle))
        return result
    if kind == 'sklearn' and set(value) == {'kind', 'class', 'params'}:
        constructor = _constructors().get(value['class'])
        if constructor is None:
            raise RobertError(f'Unsupported parameter constructor: {value["class"]!r}. Arbitrary imports are forbidden.')
        return constructor(**decode(value['params'], allow_unsafe_pickle))
    if kind == 'pickle' and set(value) == {'kind', 'payload'}:
        return _pickle_value(value['payload'], allow_unsafe_pickle)
    raise RobertError('Malformed or unsupported typed JSON parameter artifact.')


def serialize(params, *, allow_unsafe_pickle=False):
    return json.dumps({FORMAT_KEY: 2, 'params': encode(params, allow_unsafe_pickle)}, allow_nan=False)


def deserialize(params, *, allow_unsafe_pickle=False):
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except (json.JSONDecodeError, TypeError):
            params = ast.literal_eval(params)
    if isinstance(params, dict) and FORMAT_KEY in params:
        if set(params) != {FORMAT_KEY, 'params'} or params[FORMAT_KEY] != 2:
            raise RobertError('Unsupported typed JSON parameter format version.')
        result = decode(params['params'], allow_unsafe_pickle)
        if not isinstance(result, dict):
            raise RobertError('Model parameters must decode to a dictionary.')
        return result
    if not isinstance(params, dict):
        return params
    restored = {}
    for key, value in params.items():
        if isinstance(value, dict) and set(value) == {PICKLE_KEY}:
            value = _pickle_value(value[PICKLE_KEY], allow_unsafe_pickle)
        elif isinstance(value, dict):
            from robert.utils import _restore_numeric_keys
            value = _restore_numeric_keys(value)
        restored[key] = value
    return restored
