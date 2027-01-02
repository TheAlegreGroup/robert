"""Deterministic full-data geometry for regression boundary evaluations."""

import numpy as np
from sklearn.preprocessing import StandardScaler


def boundary_data(data):
    """Reunite internal rows in canonical order, independently of their Set labels.

    Raw descriptors are preferred so the primary training pool's scaler cannot
    define a different boundary geometry. External prediction rows are excluded.
    Names break target/leverage ties; numeric row contents resolve duplicate or
    missing names. Truly identical records are interchangeable.
    """
    raw = all(key in data for key in ('X_train', 'X_test'))
    keys = ('X_train', 'X_test') if raw else ('X_train_scaled', 'X_test_scaled')
    X = np.concatenate([np.asarray(data[key], dtype=float) for key in keys])
    y = np.concatenate([np.asarray(data[key]) for key in ('y_train', 'y_test')])
    names = None
    if all(key in data for key in ('names_train', 'names_test')):
        names = np.concatenate([np.asarray(data[key]).astype(str)
                                for key in ('names_train', 'names_test')])
    # lexsort's last key is primary: name, target, then descriptor contents.
    keys = [X[:, i] for i in reversed(range(X.shape[1]))] + [y]
    if names is not None:
        keys.append(names)
    order = np.lexsort(keys)
    X, y = X[order], y[order]
    if names is not None:
        names = names[order]
    # Fit once on the canonical complete internal database, matching CheckML's
    # full-data boundary geometry, rather than inheriting the primary split.
    X = StandardScaler().fit_transform(X)
    return X, y, names


def classical_leverage(reference, query):
    """Return generalized hat-matrix leverages using the reference matrix's SVD.

    For full column rank this is x (X.T X)^-1 x.T. For deficient rank it is
    ||x X^+||^2, retaining singular values above eps * max(shape) * s_max.
    No ridge term is introduced. Forming X.T X would square the condition number.
    Query leverages may exceed one; sums of squares ensure nonnegative results.
    """
    reference = np.asarray(reference, dtype=float)
    query = np.asarray(query, dtype=float)
    if not np.isfinite(reference).all() or not np.isfinite(query).all():
        raise ValueError('Leverage requires finite descriptor values.')
    _, singular, right = np.linalg.svd(reference, full_matrices=False)
    tolerance = np.finfo(float).eps * max(reference.shape) * singular[0] if singular.size else 0.
    keep = singular > tolerance
    coordinates = (query @ right[keep].T) / singular[keep]
    leverage = np.sum(coordinates**2, axis=1)
    if not np.isfinite(leverage).all():
        raise ValueError('Leverage calculation produced nonfinite values.')
    return leverage


def leverage_reference_status(reference):
    """Check whether an affine reference design is saturated by its row rank.

    Include the intercept: centered references can have rank n-1 while still
    saturating all n observations in an affine model. Redundant descriptors
    alone do not make a lower-rank reference unusable.
    """
    reference = np.asarray(reference, dtype=float)
    if reference.ndim != 2 or not np.isfinite(reference).all():
        raise ValueError('Leverage requires a finite two-dimensional reference matrix.')
    design = np.column_stack([np.ones(len(reference)), reference])
    rank = int(np.linalg.matrix_rank(design))
    saturated = rank >= len(reference)
    return dict(status='unavailable' if saturated else 'available',
                reason='rank-saturated reference design' if saturated else '',
                rank=rank, reference_rows=len(reference), descriptors=reference.shape[1])
