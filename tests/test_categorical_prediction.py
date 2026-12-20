"""Prediction reuses training categories, including legacy-model boundaries."""

import joblib
import numpy as np
import pandas as pd
import pytest

from robert._internal._api_preprocessing import InputEncoder
from robert.utils import categorical_transform, external_input_encoder, load_input_encoder


@pytest.mark.parametrize('mode', ['onehot', 'numbers'])
@pytest.mark.parametrize('folder_name', ['GENERATE', 'saved_models'])
def test_persisted_mapping_survives_category_subset_and_missing_values(tmp_path, mode, folder_name):
    training = pd.DataFrame({'solvent': ['a', 'b', 'c'], 'catalyst': ['a', 'b', 'a'],
                             'solvent=a': [1., 2., 3.]})
    encoder = InputEncoder(mode, allow_missing_categories=True).fit(training)
    folder = tmp_path / folder_name
    model = folder / 'All_models/No_PFI/MVL'
    model.mkdir(parents=True)
    joblib.dump(encoder, folder / 'input_encoder.joblib')
    batch = training.iloc[[1]].copy()
    path = tmp_path / 'external.csv'
    batch.to_csv(path, index=False)
    restored = external_input_encoder(model, path, encoder.get_feature_names_out())
    pd.testing.assert_frame_equal(restored.transform(batch), encoder.transform(training).iloc[[1]])
    columns = restored.get_feature_names_out()
    assert len(set(name.casefold() for name in columns)) == len(columns)
    missing = batch.assign(solvent=None)
    encoded = restored.transform(missing)[restored.output_columns_['solvent']]
    np.testing.assert_array_equal(encoded, 0. if mode == 'onehot' else -1.)
    with pytest.raises(ValueError, match='categorical predictor'):
        restored.transform(batch.assign(solvent='new-solvent'))


def test_exported_encoder_is_found_beside_model(tmp_path):
    encoder = InputEncoder('numbers').fit(pd.DataFrame({'kind': ['a', 'b']}))
    joblib.dump(encoder, tmp_path / 'input_encoder.joblib')
    assert load_input_encoder(tmp_path).transform(pd.DataFrame({'kind': ['b']})).iat[0, 0] == 1.


def test_legacy_raw_input_fails_instead_of_inventing_categories(tmp_path):
    path = tmp_path / 'external.csv'
    pd.DataFrame({'kind': ['b']}).to_csv(path, index=False)
    with pytest.raises(ValueError, match='rerun CURATE and GENERATE'):
        external_input_encoder(tmp_path, path, ['a', 'b'])
    with pytest.raises(ValueError, match='fitted CURATE'):
        categorical_transform(None, pd.DataFrame({'kind': ['b']}), 'predict')


def test_explicit_numeric_descriptor_schema_remains_supported(tmp_path):
    path = tmp_path / 'external.csv'
    pd.DataFrame({'kind=a': [0.], 'kind=b': [1.]}).to_csv(path, index=False)
    assert external_input_encoder(tmp_path, path, ['kind=a', 'kind=b']) is None
