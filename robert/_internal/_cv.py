"""Shared, explicitly validated cross-validation policies."""

from numbers import Integral

import pandas as pd
from sklearn.model_selection import (
    KFold, RepeatedKFold, RepeatedStratifiedKFold, StratifiedKFold,
)

from robert._internal._errors import RobertError
from robert._internal.argument_parser import DEFAULT_CV_FOLDS, DEFAULT_CV_REPEATS


def cv_repeat_seeds(repeats=DEFAULT_CV_REPEATS):
    """Ordinary CV uses each repeat's index as its fold-shuffling seed."""
    return tuple(range(repeats))


def validate_cv(y, problem_type, folds, repeats=1, context='CV training pool'):
    """Reject infeasible partitions before fitting, using the actual pool labels."""
    if isinstance(folds, bool) or not isinstance(folds, Integral) or folds < 2:
        raise RobertError(f'{context}: kfold must be an integer of at least 2; received {folds!r}.')
    if isinstance(repeats, bool) or not isinstance(repeats, Integral) or repeats < 1:
        raise RobertError(f'{context}: repeat_kfolds must be a positive integer; received {repeats!r}.')
    labels = pd.Series(y)
    if len(labels) < folds:
        raise RobertError(
            f'{context}: kfold={folds} requires at least {folds} rows, but this pool has '
            f'{len(labels)}. Lower kfold (at least 2), reduce the test fraction, or add data.')
    if str(problem_type).lower() == 'clas':
        counts = labels.value_counts(dropna=False)
        if labels.isna().any() or len(counts) < 2:
            raise RobertError(f'{context}: classification CV requires at least two classes and no missing labels.')
        if counts.min() < folds:
            raise RobertError(
                f'{context}: stratified kfold={folds} requires at least {folds} observations '
                f'per class in this pool; counts are {counts.to_dict()}. Lower kfold to at most '
                f'{counts.min()} (at least 2), reduce the test fraction, or add minority-class data.')


def make_cv(y, problem_type, folds=DEFAULT_CV_FOLDS, *, repeats=DEFAULT_CV_REPEATS,
            shuffle=True, random_state=None,
            context='CV training pool'):
    """Use stratification for every classification CV, including feature selection.

    ROBERT defaults explicitly to 5 folds and 10 repetitions. Both values are
    passed to sklearn, independently of sklearn's own defaults. Configured values
    override these defaults. Pass ``repeats=None`` for a single pass, including
    callers that manage repeat-index seeds themselves or require sorted folds.
    """
    validate_cv(y, problem_type, folds, 1 if repeats is None else repeats, context)
    classification = str(problem_type).lower() == 'clas'
    if repeats is not None:
        kind = RepeatedStratifiedKFold if classification else RepeatedKFold
        return kind(n_splits=folds, n_repeats=repeats, random_state=random_state)
    kind = StratifiedKFold if classification else KFold
    return kind(n_splits=folds, shuffle=shuffle, random_state=random_state if shuffle else None)
