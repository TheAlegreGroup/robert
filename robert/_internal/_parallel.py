"""Bounded process execution with one numerical thread per worker."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar
import multiprocessing
from numbers import Integral
import os
from robert._internal._resources import available_cpus

_scope = ContextVar('robert_execution', default=None)
_in_worker = False
_limits = None


def validate_workers(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError('ml_workers must be a positive integer (use 1 for serial execution).')
    return int(value)


def resolve_workers(value):
    """Respect the request, OS allocation, and an administrator's hard cap."""
    requested = validate_workers(value)
    cap = os.environ.get('ROBERT_MAX_ML_WORKERS')
    if cap is not None:
        try:
            limit = int(cap)
            if limit < 1:
                raise ValueError()
        except ValueError as error:
            raise ValueError('ROBERT_MAX_ML_WORKERS must be a positive integer.') from error
        requested = min(requested, limit)
    return min(requested, available_cpus())


def worker_budget(value):
    return 1 if _in_worker else resolve_workers(value)


def _initialize():
    global _in_worker, _limits
    _in_worker = True
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = '1'
    from threadpoolctl import threadpool_limits, threadpool_info
    from robert._internal.reproducibility import validate_openblas_kernel
    _limits = threadpool_limits(limits=1)
    validate_openblas_kernel(threadpool_info())


@contextmanager
def execution_scope():
    """Reuse a pool across nested modules; close it even when a workflow fails."""
    if _scope.get() is not None:
        yield
        return
    state = {'pools': {}}
    token = _scope.set(state)
    try:
        yield
    finally:
        for pool in state['pools'].values():
            pool.shutdown(wait=True, cancel_futures=True)
        _scope.reset(token)


def ordered_map(function, jobs, workers=1, completed=None):
    """Return input order, while the parent can report completed task indices."""
    jobs = list(jobs)
    workers = min(worker_budget(workers), len(jobs))
    if workers <= 1 or _in_worker:
        results = []
        for index, job in enumerate(jobs):
            results.append(function(job))
            if completed is not None:
                completed(index)
        return results
    if _scope.get() is None:
        with execution_scope():
            return ordered_map(function, jobs, workers, completed)
    pools = _scope.get()['pools']
    if workers not in pools:
        pools[workers] = ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'), initializer=_initialize)
    pool = pools[workers]
    futures = {pool.submit(function, job): index for index, job in enumerate(jobs)}
    results = [None] * len(jobs)
    try:
        for future in as_completed(futures):
            index = futures[future]
            results[index] = future.result()
            if completed is not None:
                completed(index)
    except BaseException:
        for future in futures:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        pools.pop(workers, None)
        raise
    return results
