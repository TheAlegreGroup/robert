"""Small shared checks for numeric metrics and rankings."""

import math


TRAIN_VALIDATION_GAP_WORST_RATIO = 1.75


def train_validation_gap(train_rmse, cv_rmse, response_range):
    """Use raw errors; distinguish numerical zero from a large validation gap.

    Errors below sqrt(machine epsilon) times the response range are treated as
    numerical zero. Two such errors do not establish overfitting. A finite CV
    error above that scale and a training error below it can establish a severe
    gap, using the same worst-score ratio as the ordinary gap assessment.
    """
    if not all(finite_metric(value) and value >= 0 for value in (train_rmse, cv_rmse)):
        return float('nan'), False
    scale = abs(response_range) if finite_metric(response_range) else 0.
    if scale == 0:
        scale = max(train_rmse, cv_rmse)
    tolerance = math.sqrt(math.ulp(1.0)) * scale
    if max(train_rmse, cv_rmse) <= tolerance:
        return 0., False
    ratio = cv_rmse / train_rmse if train_rmse > 0 else float('inf')
    large_zero_fit_gap = (train_rmse <= tolerance and cv_rmse > tolerance
                          and ratio >= TRAIN_VALIDATION_GAP_WORST_RATIO)
    return float(ratio), bool(large_zero_fit_gap)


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
