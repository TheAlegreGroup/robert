"""A separately supplied target must never replace a predictor in the API."""

import numpy as np
import pandas as pd
import pytest

from robert.api import RobertModel


@pytest.mark.parametrize('collision', ['signal', 'SIGNAL', '__robert_y__'])
def test_target_collision_rejected_before_outputs_or_predictors_change(tmp_path, collision):
    key = '__robert_y__' if collision == '__robert_y__' else 'signal'
    X = pd.DataFrame({key: [1., 2., 3.]})
    before = X.copy()
    y = pd.Series([3., 6., 9.], name=collision)
    model = RobertModel(workdir=tmp_path / 'output')
    with pytest.raises(ValueError, match='Target name'):
        model.fit(X, y)
    assert not model.workdir_.exists()
    pd.testing.assert_frame_equal(X, before)


def test_array_target_name_cannot_replace_generated_predictor(tmp_path):
    X = np.array([[1., 2.], [3., 4.], [5., 6.]])
    y = pd.Series([10., 20., 30.], name='x0')
    model = RobertModel(workdir=tmp_path / 'output')
    with pytest.raises(ValueError, match='Target name'):
        model.fit(X, y)
    np.testing.assert_array_equal(X[:, 0], [1., 3., 5.])
    assert not model.workdir_.exists()


def test_training_frame_builder_defends_against_direct_overwrite():
    X = pd.DataFrame({'signal': [1., 2.]})
    y = pd.Series([10., 20.], name='signal')
    with pytest.raises(ValueError, match='overwrite'):
        RobertModel()._build_train_frame(X, y)
    assert X.signal.tolist() == [1., 2.]


def test_target_extraction_removes_the_target_before_building_training_frame():
    table = pd.DataFrame({'signal': [1., 2.], 'response': [10., 20.]})
    model = RobertModel(y_column='response')
    X, y, _ = model._coerce_xy(table, None, None)
    assert 'response' not in X
    result = model._build_train_frame(X, y)
    assert result.signal.tolist() == [1., 2.]
    assert result.response.tolist() == [10., 20.]
    assert table.columns.tolist() == ['signal', 'response']
