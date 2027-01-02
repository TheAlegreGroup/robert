"""Validate required CheckML values without changing rows or optional metadata."""

from decimal import Decimal, InvalidOperation

import pandas as pd


def missing_mask(values):
    """Include empty and whitespace-only strings in pandas' missing values."""
    return values.isna() | values.astype('string').str.strip().eq('').fillna(False)


def _rows(mask, limit=8):
    # Report positions in the original CSV, including its header, not index labels.
    positions = [position + 2 for position, missing in enumerate(mask) if missing]
    text = ', '.join(map(str, positions[:limit]))
    return text + (f' and {len(positions) - limit} more' if len(positions) > limit else '')


def _identifier_key(value):
    try:
        number = Decimal(value)
        if number.is_finite():
            return ('number', number)
    except InvalidOperation:
        pass
    return ('text', value)


def checkml_input_issues(frame, target, names, *, ignored_columns=()):
    """Return actionable errors for the raw evaluation CSV.

    Repeated descriptors/targets are valid replicate measurements with distinct
    IDs. Set and SMILES metadata need not be complete and never decide whether
    required model inputs are missing.
    """
    if not target or not names:
        return ['Select both the Target and Name/ID columns before evaluating.']
    # The backend already accepts an unambiguous case-insensitive target name.
    # Preserve that behavior when validating before its normal target checks.
    if target not in frame.columns:
        matches = [column for column in frame.columns
                   if str(column).casefold() == str(target).casefold()]
        if len(matches) == 1:
            target = matches[0]
    if target == names:
        return ['The Target and Name/ID columns must be different.']
    absent = [column for column in (target, names) if column not in frame.columns]
    if absent:
        return [f'Columns missing from the dataset: {", ".join(map(str, absent))}. Correct the column selections.']
    if any(str(column).strip().casefold() == 'set' for column in (target, names)):
        return ['Set is reserved for partition information and cannot be selected as Target or Name/ID.']

    issues = []
    for column, role in ((names, 'name/ID'), (target, 'target')):
        missing = missing_mask(frame[column])
        if missing.any():
            issues.append(
                f'The {role} column ({column}) has empty values in row(s) {_rows(missing)}. '
                'Fill in the missing values in the CSV before evaluating.'
            )

    present = frame[names].notna() & ~missing_mask(frame[names])
    identifiers = frame.loc[present, names].astype(str)
    text = identifiers.str.strip()
    padded = identifiers.ne(text)
    if padded.any():
        mask = pd.Series(False, index=frame.index)
        mask.loc[present] = padded.to_numpy()
        issues.append(
            f'The Name/ID column ({names}) contains leading or trailing whitespace '
            f'in row(s) {_rows(mask)}. Remove that whitespace in the CSV.'
        )
    repeated = text.map(_identifier_key).duplicated(keep=False)
    if repeated.any():
        mask = pd.Series(False, index=frame.index)
        mask.loc[present] = repeated.to_numpy()
        examples = list(dict.fromkeys(text[repeated]))
        shown = ', '.join(repr(value[:70]) for value in examples[:6])
        issues.append(
            f'Duplicate or ambiguous Name/ID values: {shown}, in row(s) {_rows(mask)}. '
            'Every datapoint must have a unique ID, including replicate measurements '
            '(for example, sample_1 and sample_2). Numeric equivalents such as 1, 01, '
            'and 1.0 count as the same ID. Correct the CSV; CheckML does not rename, '
            'remove, or merge rows.'
        )

    excluded = set(ignored_columns) | {target, names}
    for column in frame.columns:
        key = str(column).strip().casefold()
        if column in excluded or key == 'set' or key == 'smiles' or (key.startswith('smiles_') and len(key) > 7):
            continue
        missing = missing_mask(frame[column])
        if missing.any():
            issues.append(
                f'The descriptor column ({column}) has empty values in row(s) {_rows(missing)}. '
                'CheckML does not fill in missing descriptors automatically. Complete '
                'the missing values in the CSV before evaluating.'
            )
    return issues
