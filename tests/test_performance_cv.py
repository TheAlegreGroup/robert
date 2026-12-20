"""Process CV must preserve every per-repeat/fold prediction and model order."""
import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert import utils
from robert._internal._parallel import execution_scope


@pytest.mark.parametrize('classes', [None, 2, 3])
@pytest.mark.parametrize('bo_only', [False, True])
def test_parallel_cv_exact_repeat_and_fold_order(classes, bo_only):
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(45, 4)), columns=list('abcd'))
    y = X.a + X.b**2
    if classes:
        y = pd.qcut(y, classes, labels=False)
    data = dict(X_train_scaled=X.iloc[:36], y_train=y.iloc[:36], X_test_scaled=X.iloc[36:],
                y_test=y.iloc[36:], X_external=X.iloc[:2], X_external_scaled=X.iloc[:2],
                _retain_models=True)
    kind = 'clas' if classes else 'reg'
    params = dict(n_estimators=20, random_state=17, n_jobs=1, max_features=.7)
    model_data = dict(model='RF', type=kind, kfold=3, repeat_kfolds=3, seed=17, params=params)
    owner = SimpleNamespace(args=SimpleNamespace(type=kind))
    results = []
    with execution_scope():
        for workers in (1, 2, 2):
            inputs = copy.deepcopy(data)
            inputs['_ml_workers'] = workers
            model = utils.load_model(owner, 'RF', **params)
            results.append(utils.repeated_kfold_cv(model_data, model, inputs, bo_only, reuse=False))
    for result in results[1:]:
        for key in results[0]:
            if key.startswith('y_pred_'):
                np.testing.assert_array_equal(result[key], results[0][key])
        for baseline, candidate in zip(results[0]['_cv_models'], result['_cv_models']):
            np.testing.assert_array_equal(baseline.predict(X), candidate.predict(X))
