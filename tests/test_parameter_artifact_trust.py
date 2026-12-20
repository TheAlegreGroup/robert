"""Model parameter imports block executable payloads unless explicitly trusted."""

import base64
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.tree import DecisionTreeRegressor

from robert._internal._errors import RobertError
from robert._internal.argument_parser import set_options
from robert.checkml import checkml
from robert.utils import deserialize_model_params, load_params, serialize_model_params


class Payload:
    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        # A harmless local marker demonstrates whether deserialization executes.
        return (eval, (f'__import__("pathlib").Path({self.path!r}).write_text("executed")',))


def _legacy(value):
    return json.dumps({'kernel': {'__robert_pickled_param__':
                      base64.b64encode(pickle.dumps(value)).decode('ascii')}})


def test_legacy_payload_is_rejected_before_execution(tmp_path):
    marker = tmp_path / 'marker'
    text = _legacy(Payload(marker))
    for trust in (False, None, 'True', 1):
        with pytest.raises(RobertError, match='executable pickle payload'):
            deserialize_model_params(text, allow_unsafe_pickle=trust)
        assert not marker.exists()
    deserialize_model_params(text, allow_unsafe_pickle=True)
    assert marker.read_text() == 'executed'


def test_typed_parameters_round_trip_without_pickle(monkeypatch):
    kernel = RBF([1., 2.]) + WhiteKernel(.1)
    tree = DecisionTreeRegressor(max_depth=2)
    params = dict(kernel=kernel, estimator=tree, class_weight={0: 1, 1: 3},
                  hidden_layer_sizes=(20, 10), random_state=np.random.RandomState(17),
                  array=np.arange(4).reshape(2, 2), max_depth=np.int64(3),
                  infinity=float('inf'), literal={'kind': 'pickle', 'payload': 'ordinary user data'})
    def forbidden(*args, **kwargs):
        raise AssertionError('pickle must not be used for supported typed parameters')
    monkeypatch.setattr(pickle, 'loads', forbidden)
    monkeypatch.setattr(pickle, 'dumps', forbidden)
    text = serialize_model_params(params)
    json.loads(text)
    restored = deserialize_model_params(text)
    assert restored['kernel'] == kernel
    assert restored['estimator'].get_params() == tree.get_params()
    assert restored['class_weight'] == params['class_weight']
    assert restored['hidden_layer_sizes'] == (20, 10)
    np.testing.assert_equal(restored['array'], params['array'])
    np.testing.assert_equal(restored['random_state'].rand(4), params['random_state'].rand(4))
    assert restored['literal'] == params['literal']
    assert restored['max_depth'] == 3


def test_arbitrary_constructor_cannot_be_imported_from_typed_json(tmp_path):
    text = {'__robert_safe_params__': 2, 'params': {'kind': 'dict', 'items': [
        ['kernel', {'kind': 'sklearn', 'class': 'os.system', 'params': {'kind': 'dict', 'items': []}}]]}}
    with pytest.raises(RobertError, match='Arbitrary imports are forbidden'):
        deserialize_model_params(json.dumps(text))


def test_parameter_csv_loading_propagates_trust_flag(tmp_path):
    kernel = RBF(2.)
    path = tmp_path / 'params.csv'
    pd.DataFrame([dict(model='GaussianProcessRegressor', params=_legacy(kernel), type='reg')]).to_csv(path, index=False)
    options = set_options({})
    options.log = SimpleNamespace(write=lambda message: None)
    owner = SimpleNamespace(args=options)
    with pytest.raises(RobertError, match='trust_artifacts=True'):
        load_params(owner, path)
    options.trust_artifacts = True
    assert load_params(owner, path)['params']['kernel'] == kernel


def test_explicit_model_file_import_keeps_compatibility_and_warns(tmp_path):
    import joblib

    path = tmp_path / 'imported.joblib'
    joblib.dump(DecisionTreeRegressor(max_depth=2), path)
    owner = checkml.__new__(checkml)
    owner.args = set_options(dict(model_file=str(path)))
    messages = []
    owner.args.log = SimpleNamespace(write=messages.append)
    params = owner.resolve_eval_model()
    assert params['max_depth'] == 2
    assert any('can execute code' in message for message in messages)


def test_unsupported_python_values_require_opt_in_and_remain_blocked_on_import(tmp_path):
    value = Payload(tmp_path / 'marker')
    with pytest.raises(RobertError, match='no supported JSON representation'):
        serialize_model_params({'custom': value})
    text = serialize_model_params({'custom': value}, allow_unsafe_pickle=True)
    with pytest.raises(RobertError, match='executable pickle payload'):
        deserialize_model_params(text)
    assert not (tmp_path / 'marker').exists()


def test_explicit_pickle_import_can_round_trip_custom_python_hyperparameters(tmp_path, monkeypatch):
    import joblib
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import r2_score

    monkeypatch.chdir(tmp_path)
    model = RandomForestRegressor(n_estimators=5, oob_score=r2_score)
    joblib.dump(model, 'trusted.joblib')
    owner = checkml.__new__(checkml)
    owner.args = set_options(dict(model_file='trusted.joblib', y='y', names='name'))
    owner.args.log = SimpleNamespace(write=lambda message: None)
    owner.model_params_dict = owner.resolve_eval_model()
    frame = pd.DataFrame({'name': ['a', 'b'], 'x': [1., 2.], 'y': [1., 2.]})
    owner.save_generate(frame, {'test_points': [], 'X_descriptors': ['x']})
    params = pd.read_csv('GENERATE/Best_model/No_PFI/RandomForestRegressor.csv')['params'][0]
    # This caller explicitly trusted a pickle model. Its fresh workflow may
    # retain custom Python objects, while a later independent CSV import must
    # make its own trust decision.
    with pytest.raises(RobertError, match='executable pickle payload'):
        deserialize_model_params(params)
    assert deserialize_model_params(params, allow_unsafe_pickle=True)['oob_score'] is r2_score
