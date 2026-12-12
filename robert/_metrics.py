"""Small shared checks for numeric metrics and rankings."""

import math


def finite_metric(value):
    """Whether a scalar is a usable finite numeric metric (including zero)."""
    try:
        return value is not None and math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False
