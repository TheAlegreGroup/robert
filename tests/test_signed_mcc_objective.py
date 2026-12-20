"""Negative association must stay negative throughout model optimization."""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from robert import utils
from robert.generate_utils import detect_best


class ControlledClassifier(ClassifierMixin, BaseEstimator):
    """A deterministic classifier with perfect, inverse or mixed predictions."""

    def __init__(self, mode='inverse'):
        self.mode = mode

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        values = np.asarray(X)
        labels = values[:, 0].astype(int)
        flip = np.ones(len(values), dtype=bool) if self.mode == 'inverse' else (
            values[:, 1] < 20 if self.mode == 'mixed' else np.zeros(len(values), dtype=bool))
        return np.where(flip, 1-labels, labels)


def _data():
    y = np.tile([0, 1], 25)
    return {'X_train_scaled': np.column_stack([y, np.arange(len(y))]), 'y_train': y,
            'X_test_scaled': np.empty((0, 2)), 'y_test': np.array([], dtype=int)}


def _model(metric='mcc'):
    return dict(model='ControlledClassifier', type='clas', error_type=metric,
                params={}, seed=0, kfold=5, repeat_kfolds=2)


@pytest.mark.parametrize('mode', ['inverse', 'perfect', 'mixed'])
@pytest.mark.parametrize('metric', ['mcc', 'acc', 'f1'])
def test_sorted_classification_uses_signed_fold_performance(mode, metric):
    result = utils.sorted_kfold_cv(ControlledClassifier(mode), _model(metric), _data(),
                                   {'clas': ('acc', 'f1', 'mcc')})
    scorer = {'mcc': matthews_corrcoef, 'acc': accuracy_score, 'f1': f1_score}[metric]
    reference = [scorer(truth, predicted) for truth, predicted in
                 zip(result['y_sorted_cv'], result['y_pred_sorted_cv'])]
    assert result[f'{metric}_up_bottom'] == pytest.approx(np.mean(reference))
    if mode == 'inverse' and metric == 'mcc':
        np.testing.assert_array_equal(reference, [-1.]*5)
        assert result['mcc_up_bottom'] == -1.


def test_actual_optimization_path_and_saved_winner_keep_mcc_direction(tmp_path, monkeypatch):
    owner = SimpleNamespace(args=SimpleNamespace())
    scores = {}
    raw = tmp_path / 'GENERATE/Raw_data/No_PFI'
    best = tmp_path / 'GENERATE/Best_model/No_PFI'
    raw.mkdir(parents=True)
    best.mkdir(parents=True)
    for mode in ('inverse', 'perfect'):
        monkeypatch.setattr(utils, 'load_model', lambda *args, **kwargs: ControlledClassifier(mode))
        result = utils.BO_metrics(owner, _model(), copy.deepcopy(_data()))
        scores[mode] = result['combined_mcc']
        pd.DataFrame([{'model': mode, 'error_type': 'mcc',
                       'combined_mcc': scores[mode]}]).to_csv(raw / f'{mode}.csv', index=False)
        pd.DataFrame({'target': [0, 1]}).to_csv(raw / f'{mode}_db.csv', index=False)
    assert scores == {'inverse': -1., 'perfect': 1.}
    detect_best(str(raw))
    assert (best / 'perfect.csv').is_file()
    assert not (best / 'inverse.csv').exists()
