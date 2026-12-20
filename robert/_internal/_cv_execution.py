"""One independent CV repeat per job; parent aggregates in repeat/fold order."""
from sklearn.base import clone


def worthwhile(estimator):
    """Avoid paying process startup for tiny linear/neighbor-based fits."""
    from sklearn.ensemble import BaseEnsemble
    from sklearn.gaussian_process import GaussianProcessRegressor, GaussianProcessClassifier
    from sklearn.neural_network import MLPRegressor, MLPClassifier
    from sklearn.svm import SVR, SVC
    from robert._internal._evaluation import repeatable
    params = estimator.get_params(deep=True) if hasattr(estimator, 'get_params') else {}
    return (repeatable(estimator) and
            all(value in (1, None) for key, value in params.items() if key.endswith('n_jobs')) and
            isinstance(estimator, (BaseEnsemble, GaussianProcessRegressor, GaussianProcessClassifier,
                                   MLPRegressor, MLPClassifier, SVR, SVC)))


def run_repeat(job):
    estimator, model_data, data, repeat, bo_only, retain = job
    from robert.utils import kfold_cv
    n = len(data['y_train'])
    retained = [] if retain else None
    result = kfold_cv([[] for _ in range(n)], [[] for _ in range(n)],
        [[] for _ in range(len(data['y_test']))],
        [[] for _ in range(len(data.get('X_external', [])))],
        model_data, clone(estimator), data, repeat, BO_opt=bo_only,
        y_pred_global_train_infold=[[] for _ in range(n)], retained_models=retained)
    return result, retained
