"""Parallel RFECV retains every fold score and the selected descriptor order."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LinearRegression, LogisticRegression

from robert._internal._curation_execution import fit_rfecv
from robert._internal._cv import make_cv
from robert._internal.reproducibility import reproducible
from robert import utils
from robert._internal.argument_parser import set_options
from types import SimpleNamespace


@pytest.mark.parametrize('model,kind', [('RF', 'reg'), ('RF', 'clas'), ('MVL', 'reg'), ('LOGISTIC', 'clas')])
@reproducible
def test_rfecv_fold_scores_match(model, kind):
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(30, 12)))
    y = X[0] + X[1]**2
    if kind == 'clas':
        y = pd.qcut(y, 3, labels=False)
    owner = SimpleNamespace(args=SimpleNamespace(type=kind))
    params = {} if model == 'MVL' else dict(random_state=17)
    if model == 'RF':
        params.update(n_estimators=10, n_jobs=1)
    if model == 'LOGISTIC':
        params.update(max_iter=1000)
    results = []
    for workers in (1, 2, 2):
        selector = RFECV(utils.load_model(owner, model, **params), step=1,
                        min_features_to_select=2, scoring=utils.get_scoring_key(kind, 'mcc' if kind == 'clas' else 'rmse'),
                        cv=make_cv(y, kind, 3, repeats=1, random_state=17), n_jobs=1)
        results.append(fit_rfecv(selector, X, y, workers))
    for result in results[1:]:
        np.testing.assert_array_equal(result.support_, results[0].support_)
        np.testing.assert_array_equal(result.ranking_, results[0].ranking_)
        for key in results[0].cv_results_:
            np.testing.assert_array_equal(result.cv_results_[key], results[0].cv_results_[key])


def test_target_correlations_are_computed_once_and_ties_preserved(monkeypatch):
    X = np.arange(30.)
    frame = pd.DataFrame(dict(a=X, b=X, c=-X, target=3*X, Name=range(30)))
    args = set_options(dict(y='target', names='Name', ignore=['Name'], model=['MVL'],
                            corr_filter_y=True, rfecv_filter=False, thres_x=.7))
    args.log = SimpleNamespace(write=lambda message: None)
    calls = []
    original = utils.stats.linregress
    def correlation(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(utils.stats, 'linregress', correlation)
    filtered, _ = utils.correlation_filter(SimpleNamespace(args=args), frame)
    assert len(calls) == 3
    assert list(filtered.columns) == ['a', 'target', 'Name']
