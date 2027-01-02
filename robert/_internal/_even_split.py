"""Fixed quantile binning for EVEN, compatible with pandas 3.1.2/NumPy 2.5.5.

The evaluation protocol depends on the selected rows, including floating-point
boundary decisions. Keep the operation order below: mathematically equivalent
quantile formulas can select different rows. Frozen row fixtures guard this.
"""

import math

import numpy as np
import pandas as pd


def even_quantile_bins(values, count):
    """Return right-closed quantile-bin labels with duplicate boundaries dropped.

    Only the binning step is defined here. EVEN's extreme exclusion, stable
    representative selection, adaptive bin count and seeded fill stay unchanged.
    """
    if not isinstance(count, (int, np.integer)) or isinstance(count, (bool, np.bool_)) or count < 1:
        raise ValueError('EVEN quantile-bin count must be a positive integer.')
    count = int(count)
    if isinstance(values.dtype, pd.api.extensions.ExtensionDtype):
        raw = values.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        raw = values.to_numpy()
    # The captured pandas implementation rejects native float16 input.
    if raw.dtype == np.dtype('float16'):
        raise NotImplementedError('float16 indexes are not supported')
    if raw.dtype.kind == 'b':
        raw = raw.astype(np.int64)
    if raw.dtype.kind not in 'iuf':
        raise TypeError('EVEN quantile bins require numeric target values.')
    ordered = np.sort(raw[~np.isnan(raw)])
    edges = []
    step = 1.0 / count
    for position in range(count + 1):
        # Match the pinned linspace grid and its upward adjustment exactly.
        probability = position * step if position < count else 1.0
        if count * probability != position:
            probability = math.nextafter(probability, 1.0)
        if not len(ordered):
            edge = math.nan
        else:
            rank = (len(ordered) - 1) * probability
            lower = min(math.floor(rank), len(ordered) - 1)
            upper = min(lower + 1, len(ordered) - 1)
            weight = rank - lower
            # Preserve input-dtype subtraction (including float32 rounding),
            # then the pinned linear interpolation's two numerical branches.
            with np.errstate(over='ignore', invalid='ignore'):
                difference = float(np.subtract(ordered[upper], ordered[lower]))
            if weight >= .5:
                edge = float(ordered[upper]) - difference * (1.0 - weight)
            else:
                edge = float(ordered[lower]) + difference * weight
        edges.append(edge)

    # Ordered de-duplication, including one NaN, matches duplicate='drop'.
    # A single requested bin retains both endpoints, even if they coincide.
    if len(edges) != 2:
        unique, seen, seen_nan = [], set(), False
        for edge in edges:
            if math.isnan(edge):
                if seen_nan:
                    continue
                seen_nan = True
            elif edge in seen:
                continue
            seen.add(edge)
            unique.append(edge)
        edges = unique
    edges = np.asarray(edges, dtype=np.float64)
    ids = np.searchsorted(edges, raw, side='left')
    ids[raw == edges[0]] = 1  # Include the lowest endpoint in the first bin.
    missing = np.isnan(raw) | (ids == 0) | (ids == len(edges))
    labels = ids - 1
    if missing.any():
        labels = labels.astype(np.float64)
        labels[missing] = np.nan
    return pd.Series(labels, index=values.index, name=values.name)
