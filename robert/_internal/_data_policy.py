"""Explicit replicate handling and optional metadata-based test holdouts."""

import numpy as np
import pandas as pd

from robert._internal._errors import RobertError


HOLDOUTS = {'group', 'scaffold', 'time'}
POLICIES = {'drop_exact', 'keep', 'error', 'mean'}


def metadata_columns(options):
    return list(dict.fromkeys(getattr(options, key, '') for key in
                             ('group_column', 'smiles_column', 'time_column')
                             if getattr(options, key, '')))


def validate_policy(options, frame=None):
    if getattr(options, 'replicate_policy', 'drop_exact') not in POLICIES:
        raise RobertError(f'replicate_policy must be one of {sorted(POLICIES)}.')
    for key in ('group_column', 'smiles_column', 'time_column'):
        value = getattr(options, key, '')
        if not isinstance(value, str):
            raise RobertError(f'{key} must be a column name or an empty string.')
    if frame is not None:
        for column in metadata_columns(options):
            if column not in frame or column in (options.y, options.names):
                raise RobertError(f'Split metadata column {column!r} must exist and differ from names and target.')
            if column in options.discard:
                raise RobertError(f'Split metadata column {column!r} cannot also be discarded.')


def curate_replicates(owner, frame):
    options = owner.args
    validate_policy(options, frame)
    descriptors = [c for c in frame if c not in options.ignore + options.discard + [options.y, options.names, 'Set']]
    # Keep experiments from different explicit groups/times separate. Identifiers
    # and other ignored metadata never decide whether measurements are replicates.
    keys = list(dict.fromkeys(descriptors + metadata_columns(options)))
    if not keys:
        raise RobertError('Replicate handling requires at least one predictor.')
    # A supplied holdout is immutable; its measurements cannot define training replicates.
    fixed_holdout = ('Set' in frame and not getattr(options, 'checkml', False))
    training = (~frame.Set.astype(str).str.strip().str.lower().eq('test') if fixed_holdout
                else pd.Series(True, index=frame.index))
    development = frame.loc[training]
    repeated = development.duplicated(keys, keep=False).reindex(frame.index, fill_value=False)
    exact = development.duplicated(keys + [options.y], keep='first').reindex(frame.index, fill_value=False)
    policy = options.replicate_policy
    if policy == 'mean' and options.type.lower() != 'reg':
        raise RobertError('replicate_policy="mean" requires regression; classification labels cannot be averaged.')
    if policy == 'error' and repeated.any():
        raise RobertError('Repeated predictor rows found (identifiers are ignored). Choose replicate_policy '
                          'drop_exact, keep, or mean for regression after reviewing the measurements.')
    audit = frame.loc[repeated, [c for c in (options.names, options.y) if c in frame]].copy()
    audit.insert(0, 'curation_row_position', np.flatnonzero(repeated))
    audit['policy'] = policy
    audit['action'] = ['drop_exact' if policy == 'drop_exact' and value else
                       'averaged' if policy == 'mean' else 'kept' for value in exact[repeated]]
    if len(audit):
        audit.to_csv(options.destination / 'replicates.csv', index=False)
    if policy == 'drop_exact':
        result = frame.loc[~exact].copy()
    elif policy == 'mean':
        aggregations = {c: 'mean' if c == options.y else 'first' for c in frame if c not in keys}
        result = development.groupby(keys, dropna=False, sort=False, as_index=False).agg(aggregations)[frame.columns]
        if fixed_holdout:
            result.index = development.drop_duplicates(keys).index
            result = pd.concat([result, frame.loc[~training]]).sort_index()
    else:
        result = frame.copy()
    removed = len(frame) - len(result)
    owner.args.log.write(f'\no  Duplication filters activated\n   Replicate policy: {policy}; '
                         f'{removed} datapoint(s) removed. Identifiers and ignored metadata are excluded from matching.')
    if len(audit):
        owner.args.log.write('   Replicate audit saved in CURATE/replicates.csv. Repeated predictors retained '
                             'by the policy can cross ordinary CV folds; a held-out group split only protects its test set.')
    if not removed:
        owner.args.log.write('   -  No datapoints were removed')
    return result.reset_index(drop=True)


def scaffold_groups(smiles):
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as error:
        raise RobertError('SCAFFOLD splitting requires RDKit. Install rdkit or use GROUP with precomputed scaffold IDs.') from error
    groups = []
    for position, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(str(value)) if pd.notna(value) else None
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise RobertError(f'Invalid SMILES at curation row position {position}; cannot assign a scaffold.')
        # All acyclic molecules share the empty Murcko scaffold. Never divide
        # that group by silently substituting individual molecular identities.
        groups.append(MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False) or '<acyclic>')
    return groups


def metadata_holdout(frame, options, size):
    mode = options.split.lower()
    key = {'group': 'group_column', 'scaffold': 'smiles_column', 'time': 'time_column'}[mode]
    column = getattr(options, key, '')
    if not column or column not in frame:
        raise RobertError(f'{mode.upper()} requires {key}=<column name>. This column is metadata, not a predictor.')
    values = frame[column]
    if values.isna().any():
        raise RobertError(f'{column!r} contains missing split metadata; fill it before using {mode.upper()}.')
    if values.astype(str).str.strip().eq('').any():
        raise RobertError(f'{column!r} contains blank split metadata; fill it before using {mode.upper()}.')
    if mode == 'time':
        numeric = pd.to_numeric(values, errors='coerce')
        try:
            ordered = numeric if numeric.notna().all() else pd.to_datetime(values, errors='raise', utc=True)
        except (ValueError, TypeError) as error:
            raise RobertError('TIME requires numeric times or consistently formatted dates.') from error
        if pd.api.types.is_numeric_dtype(ordered) and not np.isfinite(ordered).all():
            raise RobertError('TIME requires finite time values.')
        unique = np.sort(ordered.unique())
        candidates = [np.flatnonzero(np.asarray(ordered >= cutoff)) for cutoff in unique[1:]]
    else:
        groups = scaffold_groups(values) if mode == 'scaffold' else values.astype(str).tolist()
        codes, unique = pd.factorize(pd.Index(groups), sort=True)
        order = np.random.default_rng(options.seed).permutation(len(unique))
        candidates = []
        for count in range(1, len(unique)):
            selected = np.isin(codes, order[:count])
            candidates.extend((np.flatnonzero(selected), np.flatnonzero(~selected)))
    if not candidates:
        raise RobertError(f'{mode.upper()} requires at least two distinct groups or times. '
                          'No group or tied time will be divided across train and test.')
    chosen = min(candidates, key=lambda positions: (abs(len(positions)-size), len(positions)))
    options.log.write(f'   o {mode.upper()} holdout: {len(chosen)}/{len(frame)} rows. Whole groups/tied times '
                      'are preserved. This changes the test set only; CV remains ordinary repeated CV.')
    return chosen
