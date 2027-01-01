"""Development-only proposals retained alongside GENERATE's native winners.

Internal alternatives are assessed numerically; REPORT publishes at most one
No_PFI and one PFI PDF per algorithm. Native CV recommendations stay intact.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from robert._internal._errors import RobertError
from robert._internal._mvl_search import subset_data

POOL = 'screening_pool.csv'
POOL_INFO = 'screening_pool.json'
MAX_POOL = 128
MAX_LINEAR = 8


def enabled(args):
    return getattr(args, 'screening_controls', True) and args.type.lower() == 'reg'


def save_pool(owner, frame):
    """Export the already fitted CURATE representation before correlation pruning."""
    if not enabled(owner.args):
        return
    args = owner.args
    if args.names not in frame or not frame[args.names].is_unique:
        return
    columns = [c for c in frame if c not in args.ignore + [args.y, args.names, 'Set']]
    if not columns or len(columns) > MAX_POOL:
        return
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in columns):
        return
    frame.to_csv(args.destination / POOL, index=False)
    info = dict(protocol='screening_pool_v1', basename=Path(args.csv_name).stem,
                names=args.names, y=args.y, columns=sorted(columns))
    (args.destination / POOL_INFO).write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')


def pool(owner, frame, data):
    """Align the processed pool to the model's rows and its existing split."""
    if not enabled(owner.args):
        return frame, data
    path = Path(owner.args.csv_name).resolve().parent
    manifest = path / POOL_INFO
    if not manifest.is_file():
        return frame, data
    info = json.loads(manifest.read_text(encoding='utf-8'))
    name = Path(owner.args.csv_name).stem
    if not name.startswith(info['basename'] + '_CURATE'):
        return frame, data
    if info.get('protocol') != 'screening_pool_v1' or (info['names'], info['y']) != (owner.args.names, owner.args.y):
        raise RobertError('CURATE screening pool does not match the model input.')
    expanded = pd.read_csv(path / POOL)
    names = owner.args.names
    if expanded[names].duplicated().any() or frame[names].duplicated().any():
        raise RobertError('Screening-pool identifiers must be unique.')
    try:
        expanded = expanded.set_index(names).loc[frame[names]].reset_index()
    except KeyError as error:
        raise RobertError('Screening-pool rows do not match the curated input.') from error
    expanded.index = frame.index
    train_index = data['X_train'].index
    if not np.allclose(expanded.loc[train_index, owner.args.y], data['y_train'], equal_nan=False):
        raise RobertError('Screening-pool development targets differ from the curated input.')
    if 'Set' not in expanded or 'Set' not in frame or not expanded.Set.eq('Test').equals(frame.Set.eq('Test')):
        raise RobertError('Screening pool would change the saved test partition.')
    common = [column for column in data['X_train'] if column in expanded]
    if not np.allclose(expanded.loc[train_index, common], data['X_train'][common], rtol=1e-10, atol=1e-12):
        raise RobertError('Screening-pool development descriptors differ from the curated input.')
    columns = info['columns']
    if not columns or len(columns) > MAX_POOL or any(c not in expanded for c in columns):
        raise RobertError('Invalid CURATE screening-pool columns.')
    # Constants and missingness are judged only on development rows.
    cv = expanded.loc[train_index, columns]
    columns = [c for c in columns if np.isfinite(cv[c]).all() and cv[c].nunique() > 1]
    if not columns:
        return frame, data
    if 'X_external' in data and len(data['X_external']) and not set(columns) <= set(data['X_external']):
        return frame, data
    result = data.copy()
    result['X_descriptors'] = columns
    scaler = StandardScaler().fit(expanded.loc[train_index, columns])
    for kind in ('train', 'test'):
        index = data[f'X_{kind}'].index
        values = expanded.loc[index, columns].copy()
        result[f'X_{kind}'] = values
        scaled = scaler.transform(values) if len(values) else np.empty((0, len(columns)))
        result[f'X_{kind}_scaled'] = pd.DataFrame(scaled, columns=columns, index=index)
    if 'X_external' in data:
        values = data['X_external'].loc[:, columns].copy()
        result['X_external'] = values
        result['X_external_scaled'] = pd.DataFrame(scaler.transform(values) if len(values) else
            np.empty((0, len(columns))), columns=columns, index=values.index)
    # Retain metadata from the actual model input, not a separately ordered CSV.
    merged = frame.copy()
    for column in columns:
        merged[column] = expanded[column].to_numpy()
    return merged, result


def training_only(data):
    """Do not even copy held-out values into an objective/control evaluation."""
    result = copy.deepcopy({key: value for key, value in data.items()
                            if 'test' not in key.lower() and 'external' not in key.lower()})
    for key in ('X_train', 'X_train_scaled'):
        result[key.replace('train', 'test')] = result[key].iloc[:0].copy()
    result['y_test'] = result['y_train'].iloc[:0].copy()
    return result


def evaluate(owner, model, data):
    from robert.utils import BO_metrics
    return BO_metrics(owner, copy.deepcopy(model), training_only(data))


def no_pfi(owner, model, frame, data, original_data=None):
    if (not enabled(owner.args) or model['model'] != 'MVL' or
            not getattr(owner.args, 'mvl_candidates', True) or not getattr(owner.args, 'mvl_search', True)):
        return model, frame, data
    expanded_frame, expanded = pool(owner, frame, original_data if original_data is not None else data)
    columns = list(expanded['X_train'].columns)
    n = len(expanded['y_train'])
    if (columns == model['X_descriptors'] or not 1 <= len(columns) <= MAX_LINEAR or
            n - int(np.ceil(n / owner.args.kfold)) <= len(columns) + 1):
        return model, frame, data
    control = copy.deepcopy(model)
    control['X_descriptors'] = columns
    # The post-CURATE full support may already have reached the MVL finalists.
    trace = owner.args.destination / 'Raw_data/No_PFI/MVL_search.json'
    cached = None
    if trace.is_file():
        cached = next((row for row in json.loads(trace.read_text(encoding='utf-8'))['evaluated']
                       if row['columns'] == columns), None)
    if cached:
        control[f'combined_{model["error_type"]}'] = (-cached['loss'] if model['error_type']=='r2' else cached['loss'])
    else:
        control = evaluate(owner, control, expanded)
    from robert._internal._mvl_candidates import retain
    retain(owner, control, expanded_frame, expanded, 'No_PFI', 'raw-full')
    return model, frame, data


def pfi(owner, model, frame, data, original_data=None):
    """Retain a PFI control without replacing the native PFI recommendation."""
    args = owner.args
    if (not enabled(args) or model['error_type'] != 'rmse' or model['model'] not in ('NN', 'RF') or
            getattr(args, 'pfi_mode', 'auto') == 'legacy'):
        return model, frame, data
    control = copy.deepcopy(model)
    if model['model'] == 'NN':
        if not getattr(args, 'nn_control', True):
            return model, frame, data
        from robert.utils import model_adjust_params
        params = dict(hidden_layer_1=min(10, len(model['X_descriptors'])), hidden_layer_2=0,
                      max_iter=200, alpha=.0001)
        control['params'] = model_adjust_params(owner, 'NN', params)
        if control['params'] == model['params']:
            return model, frame, data
        candidate_frame, candidate_data = frame, data
        origin = 'simple_nn'
    else:
        if getattr(args, 'pfi_importance', 'auto') not in ('auto', 'cv'):
            return model, frame, data
        candidate_frame, candidate_data = pool(owner, frame, original_data if original_data is not None else data)
        # A control can change RF parameters, but cannot leave the native No PFI support.
        base_columns = list((original_data if original_data is not None else data)['X_train'].columns)
        candidate_data = subset_data(candidate_data, base_columns)
        columns = list(candidate_data['X_train'].columns)
        if not 3 < len(columns) <= MAX_POOL:
            return model, frame, data
        from robert._internal._pfi_search import validation_importance
        control['params'].update(max_features=.7, max_samples=.5)
        control['X_descriptors'] = columns
        _, ranked = validation_importance(owner, training_only(candidate_data), control)
        count = min(3, len(base_columns)-1, args.pfi_max if args.pfi_max > 0 else 3)
        selected = set(ranked[:count])
        control['X_descriptors'] = [column for column in columns if column in selected]
        candidate_data = subset_data(candidate_data, control['X_descriptors'])
        origin = 'compact_rf'
    control = evaluate(owner, control, candidate_data)
    from robert._internal._mvl_candidates import retain
    retain(owner, control, candidate_frame, candidate_data, 'PFI', origin.replace('_', '-'))
    return model, frame, data
