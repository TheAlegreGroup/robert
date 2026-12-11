"""Automatic, fixed descriptor-space holdouts for classification optimization."""

import hashlib
import json

import numpy as np
from sklearn.preprocessing import StandardScaler

PROTOCOL = 'leverage_holdout_v1'


def pool_signature(y, names=None):
    labels = [str(value) for value in np.asarray(y)]
    ids = [str(value) for value in names] if names is not None else list(range(len(labels)))
    return hashlib.sha256(json.dumps([ids, labels], ensure_ascii=True).encode()).hexdigest()


def _leverage(reference, query):
    """Centered ridge leverage; the small fixed ridge bounds singular directions."""
    center = reference.mean(axis=0)
    reference, query = reference-center, query-center
    gram = reference.T @ reference
    ridge = 1e-6 * max(float(np.trace(gram)) / gram.shape[0], 1.)
    inverse_query = np.linalg.solve(gram + ridge*np.eye(gram.shape[0]), query.T)
    return 1./len(reference) + np.einsum('ij,ji->i', query, inverse_query)


def _tail(scores, labels, size):
    """Take the most extreme rows, retaining each class on both sides."""
    order = np.argsort(-scores, kind='stable')
    classes, counts = np.unique(labels, return_counts=True)
    chosen = set()
    used = {value: 0 for value in classes}
    for value in classes:
        index = next(int(i) for i in order if labels[i] == value)
        chosen.add(index)
        used[value] = 1
    capacity = dict(zip(classes, counts-1))
    for index in order:
        value = labels[index]
        if len(chosen) == size:
            break
        if int(index) not in chosen and used[value] < capacity[value]:
            chosen.add(int(index))
            used[value] += 1
    return np.asarray(sorted(chosen), dtype=int)


def make_leverage_plan(X, y, names=None, descriptors=None):
    """Choose a deterministic ~20% holdout using training-pool descriptors only.

    Labels constrain class coverage, never the geometry or model performance.
    Save the returned JSON-compatible plan so PFI and later verification reuse it.
    """
    values, labels = np.asarray(X, dtype=float), np.asarray(y)
    plan = dict(protocol=PROTOCOL, status='unavailable', pool_size=len(labels),
                pool_signature=pool_signature(labels, names),
                reference_descriptors=list(descriptors or []), reason='')
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or np.any(counts < 2):
        plan['reason'] = 'Every class needs an observation in both the fitting and leverage holdout sets.'
        return plan
    if values.ndim != 2 or len(values) != len(labels) or not values.shape[1] or not np.isfinite(values).all():
        plan['reason'] = 'A finite descriptor matrix is required for leverage ranking.'
        return plan
    values = StandardScaler().fit_transform(values)
    size = min(max(round(.2*len(labels)), len(classes)), len(labels)-len(classes))
    scores = _leverage(values, values)
    if np.ptp(scores) <= 1e-10 * max(1., float(np.max(scores))):
        plan['reason'] = 'The descriptor geometry does not distinguish high-leverage observations.'
        return plan
    provisional = _tail(scores, labels, size)
    core = np.ones(len(labels), dtype=bool)
    core[provisional] = False
    scores = _leverage(values[core], values)
    holdout = _tail(scores, labels, size)
    fitting = np.setdiff1d(np.arange(len(labels)), holdout)
    # Displayed leverages refer to the final fitting set, not the provisional set.
    final_scores = _leverage(values[fitting], values)
    unconstrained = set(np.argsort(-scores, kind='stable')[:size].tolist())
    plan.update(status='available', fit_positions=fitting.tolist(),
                holdout_positions=holdout.tolist(), leverage=final_scores.tolist(),
                class_coverage_adjusted=set(holdout.tolist()) != unconstrained,
                holdout_fraction=len(holdout)/len(labels))
    return plan


def read_plan(value, y, names=None):
    """Reject stale/corrupt saved partitions rather than changing the exam silently."""
    plan = json.loads(value) if isinstance(value, str) else value
    if plan['protocol'] != PROTOCOL or plan['pool_signature'] != pool_signature(y, names):
        raise ValueError('Saved leverage validation does not match the model training pool.')
    if plan['status'] == 'available':
        fit, holdout = plan['fit_positions'], plan['holdout_positions']
        if not fit or not holdout or sorted(fit+holdout) != list(range(len(y))):
            raise ValueError('Saved leverage validation contains invalid row positions.')
        if len(np.unique(np.asarray(y)[fit])) != len(np.unique(y)) or len(np.unique(np.asarray(y)[holdout])) != len(np.unique(y)):
            raise ValueError('Saved leverage validation does not preserve class coverage.')
    return plan
