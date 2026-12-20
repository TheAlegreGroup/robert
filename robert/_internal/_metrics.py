"""Small shared checks for numeric metrics and rankings."""

import math


def finite_metric(value):
    """Whether a scalar is a usable finite numeric metric (including zero)."""
    try:
        return value is not None and math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def score_protocol_available(data, suffix):
    """Whether the evaluation protocol permits scores, independently of missing metrics."""
    return data.get(f'score_protocol_available_{suffix}', data.get(f'score_available_{suffix}', True))


def sum_scores(data, suffix, keys):
    """An unavailable component makes its parent unavailable, without changing siblings."""
    values = [data.get(f'{key}_{suffix}', 0) for key in keys]
    return sum(values) if all(finite_metric(value) for value in values) else None
