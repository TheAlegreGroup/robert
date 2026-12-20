"""Plotting feature importance must never refit the supplied estimator."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance

from robert import utils
from robert._internal.reproducibility import reproducible


@pytest.mark.parametrize('task', ['reg', 'clas'])
@reproducible
def test_plot_preserves_importances_without_cv(tmp_path, monkeypatch, task):
    X = pd.DataFrame(np.random.default_rng(17).normal(size=(30, 3)), columns=list('abc'))
    y = X.a + X.b if task == 'reg' else (X.a > 0).astype(int)
    cls = RandomForestRegressor if task == 'reg' else RandomForestClassifier
    model = cls(n_estimators=10, random_state=17, n_jobs=1).fit(X, y)
    metric = 'rmse' if task == 'reg' else 'mcc'
    expected = permutation_importance(model, X, y,
        scoring=utils.get_scoring_key(task, metric), random_state=17, n_repeats=3, n_jobs=1)
    captured = {}
    real_importance = utils.permutation_importance
    def importance(*args, **kwargs):
        captured['result'] = real_importance(*args, **kwargs)
        return captured['result']
    def forbidden(*args, **kwargs):
        pytest.fail('PFI plotting must not fit or cross-validate the estimator')
    monkeypatch.setattr(utils, 'permutation_importance', importance)
    monkeypatch.setattr(utils, 'scoring_n_score', forbidden)
    monkeypatch.setattr(model, 'fit', forbidden)
    messages = []
    owner = SimpleNamespace(args=SimpleNamespace(pfi_epochs=3, pfi_show=3,
                                                 log=SimpleNamespace(write=messages.append)))
    utils.PFI_plot(owner, {'X_train_scaled': X, 'y_train': y},
                   dict(type=task, error_type=metric, seed=17), str(tmp_path / 'model'), model)
    np.testing.assert_array_equal(captured['result'].importances, expected.importances)
    assert (tmp_path / 'PFI_model.png').is_file()
    assert f'Influence on {metric.upper()}' in messages[0]
