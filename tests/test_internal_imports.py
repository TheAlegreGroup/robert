"""Package reorganization must preserve saved models and shared helper state."""

import importlib
import pickle

import pytest


@pytest.mark.parametrize('name', ['_api_preprocessing', '_errors', '_evaluation', '_parallel',
                                 'checkml_results', 'checkml_score', 'argument_parser', 'reproducibility'])
def test_legacy_import_is_the_canonical_module_with_shared_identity(name):
    canonical_name = f'robert._internal.{name}'
    canonical = importlib.import_module(canonical_name)
    legacy = importlib.import_module(f'robert.{name}')
    assert legacy is canonical
    assert canonical.__name__ == canonical.__spec__.name == canonical_name


@pytest.mark.parametrize(('module', 'symbol'), [('_api_preprocessing', 'InputEncoder'),
                                               ('_api_preprocessing', 'DescriptorSelector'),
                                               ('_errors', 'RobertError'),
                                               ('checkml_results', 'CheckMLResults')])
def test_pre_reorganization_pickle_globals_resolve_to_current_classes(module, symbol):
    # Protocol-0 GLOBAL records exercise the old import path without fitting a
    # replacement model or manufacturing numerical expectations.
    historical = f'crobert.{module}\n{symbol}\n.'.encode('ascii')
    expected = getattr(importlib.import_module(f'robert._internal.{module}'), symbol)
    assert pickle.loads(historical) is expected
