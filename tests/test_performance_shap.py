"""Fast explainers must preserve the explained output and background."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression

from robert._internal._shap import explain
from robert._internal.reproducibility import reproducible


@pytest.mark.parametrize('cls', [RandomForestRegressor, GradientBoostingRegressor,
                               LinearRegression, Ridge, LogisticRegression])
@reproducible
def test_explanations_match_predict_shapley_values(cls):
    import shap
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(18, 3)), columns=list('abc'))
    y = X.a + X.b**2
    if cls is LogisticRegression:
        y = pd.qcut(y, 3, labels=False)
    model = cls(**({'random_state': 17} if cls in (RandomForestRegressor,
        GradientBoostingRegressor, LogisticRegression) else {})).fit(X, y)
    expected = shap.Explainer(model.predict, X, seed=17, algorithm='exact')(X)
    actual = explain(model, X, cls.__name__, 17)
    np.testing.assert_allclose(actual.values, expected.values, atol=2e-7, rtol=2e-7)
    np.testing.assert_allclose(actual.base_values, expected.base_values, atol=2e-7, rtol=2e-7)
    np.testing.assert_allclose(actual.values.sum(axis=1) + actual.base_values, model.predict(X), atol=2e-7)
