"""One persistent holdout, selected before fitted CURATE transformations."""

import numpy as np
import pandas as pd

from robert._internal._errors import RobertError


def saved_test_points(frame):
    """None means no partition; an empty list means explicitly no test rows."""
    if 'Set' not in frame:
        return None
    labels = frame['Set'].astype(str).str.strip().str.lower()
    if not labels.isin(['training', 'cv', 'test']).all():
        raise RobertError('Set must contain only Training (or CV) and Test, with no missing values.')
    if not labels.ne('test').any():
        raise RobertError('Set must include training/CV observations.')
    return frame.index[labels.eq('test')].tolist()


def partition(owner, frame):
    from robert.utils import test_select, scale_df
    from robert._internal._cv import validate_cv

    args = owner.args
    if 'Set' not in args.ignore:
        args.ignore.append('Set')
    test = saved_test_points(frame)
    supplied = test is not None
    if test is None:
        test = []
        fraction = args.test_set
        if args.auto_test and 0 < fraction < .2:
            fraction = args.test_set = .2
        if fraction > 0:
            # Only KN needs descriptor geometry to define the split. This
            # temporary representation is never used for model fitting.
            X = frame.drop(columns=args.ignore + [args.y], errors='ignore')
            if args.split.lower() == 'kn':
                X = pd.get_dummies(X, dtype=float)
                X = X.fillna(X.median()).fillna(0.)
                X, _ = scale_df(X, None)
            test = test_select(owner, X, frame[args.y], frame)
    result = frame.copy()
    result['Set'] = np.where(result.index.isin(test), 'Test', 'Training')
    training = result['Set'].eq('Training')
    owner._curate_partition_strategy = ('USER_SET' if supplied else
                                        args.split.upper() if test else 'NO_HOLDOUT')
    validate_cv(result.loc[training, args.y], args.type, args.kfold,
                args.repeat_kfolds, context='CURATE CV pool after the test split')
    owner.args.log.write(f'\no  Persistent CURATE partition: {training.sum()} CV rows; '
                         f'{(~training).sum()} test rows. Filters and Pearson correlations use CV rows only.')
    return result


def prepare_columns(owner, frame):
    """Learn missing-column exclusions from the CV pool, before encoding."""
    args = owner.args
    columns = [c for c in frame if c not in args.ignore + [args.y]]
    pool = frame.loc[frame.Set.eq('Training'), columns]
    minimum = int(.9 * len(pool))
    dropped = [c for c in columns if pool[c].notna().sum() < minimum or
               (not args.auto_fill and pool[c].isna().any())]
    if dropped:
        args.log.write(f'\n   - Removed {len(dropped)} column(s) using missingness in the CV pool only')
    result = frame.drop(columns=dropped)
    if not [c for c in columns if c not in dropped]:
        raise RobertError('No descriptors remain after CV-pool missingness filtering.')
    return result
