"""Use sklearn's fold-parallel RFECV without altering its elimination policy."""
import os


def fit_rfecv(selector, X, y, workers):
    from robert._parallel import worker_budget
    workers = min(worker_budget(workers), os.cpu_count() or 1, selector.cv.get_n_splits())
    if workers == 1:
        return selector.fit(X, y)
    from joblib import parallel_config
    selector.set_params(n_jobs=workers)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        return selector.fit(X, y)
