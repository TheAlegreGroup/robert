"""Specialized explanations only when their output and background match predict."""


def explain(estimator, X, model_name, seed):
    import shap
    from sklearn.base import is_regressor
    from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                                  GradientBoostingRegressor)
    from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor
    from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

    code = model_name.upper()
    # Keep ROBERT's established short-code explanations, including their tree
    # background/output policy. Supplied models below previously used predict.
    if code in ('RF', 'GB'):
        try:
            return shap.TreeExplainer(estimator)(X)
        except Exception:
            pass
    elif code == 'MVL':
        return shap.LinearExplainer(estimator, X)(X)

    background = shap.sample(X, nsamples=100, random_state=seed) if len(X) > 100 else X
    if is_regressor(estimator):
        if isinstance(estimator, (RandomForestRegressor, ExtraTreesRegressor,
                                  GradientBoostingRegressor, DecisionTreeRegressor, ExtraTreeRegressor)):
            try:
                # Interventional values reproduce the independent-background
                # black-box predict explanation, rather than tree-path counts.
                return shap.TreeExplainer(estimator, data=background,
                    feature_perturbation='interventional', model_output='raw')(X)
            except Exception:
                pass
        elif isinstance(estimator, (LinearRegression, Ridge, Lasso, ElasticNet)):
            try:
                return shap.LinearExplainer(estimator, background)(X)
            except Exception:
                pass
    # Hard classifier predictions cannot be replaced by logits/probabilities
    # without changing the meaning of the explanation.
    explainer = shap.Explainer(estimator.predict, background, seed=seed)
    try:
        return explainer(X)
    except ValueError:
        return explainer(X, max_evals=2 * X.shape[1] + 1)
