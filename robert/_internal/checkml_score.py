"""Shared CheckML score rounding and muted presentation colors."""

from decimal import Decimal, ROUND_HALF_UP
from robert._internal._metrics import finite_metric

_TIER_COLORS = {
    'VERY WEAK': {'rgb': (197 / 255, 102 / 255, 102 / 255), 'text_hex': '#9e3a3a'},
    'WEAK': {'rgb': (204 / 255, 153 / 255, 123 / 255), 'text_hex': '#a45f3d'},
    'MODERATE': {'rgb': (197 / 255, 197 / 255, 125 / 255), 'text_hex': '#6f6f2c'},
    'STRONG': {'rgb': (148 / 255, 181 / 255, 201 / 255), 'text_hex': '#4f7087'},
    'VERY STRONG': {'rgb': (155 / 255, 165 / 255, 227 / 255), 'text_hex': '#4a5596'},
    'UNKNOWN': {'rgb': (0.4, 0.4, 0.4), 'text_hex': '#666666'},
}


def round_checkml_score(score):
    """Round a 0-10 CheckML score to its displayed integer, using half-up rounding."""
    return int(Decimal(str(score)).quantize(Decimal('1'), rounding=ROUND_HALF_UP))


def checkml_score_tier(score):
    """Return the legacy categorical band for internal assessments and old clients."""
    if not finite_metric(score):
        return 'UNKNOWN'
    score = round_checkml_score(score)
    if score <= 2:
        return 'VERY WEAK'
    if score <= 4:
        return 'WEAK'
    if score <= 6:
        return 'MODERATE'
    if score <= 8:
        return 'STRONG'
    return 'VERY STRONG'


def checkml_tier_color(tier, output='rgb'):
    """Return a score tier/status fill RGB, CSS hex equivalent, or darker text hex."""
    if tier not in _TIER_COLORS:
        raise ValueError(f'unknown CheckML score tier: {tier!r}')
    palette = _TIER_COLORS[tier]
    if output == 'rgb':
        return palette['rgb']
    if output == 'text_hex':
        return palette['text_hex']
    if output == 'hex':
        return '#{:02x}{:02x}{:02x}'.format(*(round(channel * 255) for channel in palette['rgb']))
    raise ValueError("output must be 'rgb', 'hex', or 'text_hex'")


def checkml_score_color(score, output='rgb'):
    """Blend the shared muted palette continuously using the unrounded score.

    Integer tiers remain available for legacy assessment logic, but the displayed
    score bar changes smoothly rather than jumping at a rounded-score boundary.
    """
    if not finite_metric(score):
        return checkml_tier_color('UNKNOWN', output=output)
    if output not in ('rgb', 'hex', 'text_hex'):
        raise ValueError("output must be 'rgb', 'hex', or 'text_hex'")
    position = max(0.0, min(10.0, float(score))) / 2.5
    lower = min(int(position), 3)
    weight = position - lower
    stops = ('VERY WEAK', 'WEAK', 'MODERATE', 'STRONG', 'VERY STRONG')
    if output == 'text_hex':
        def channels(tier):
            value = _TIER_COLORS[tier]['text_hex']
            return tuple(int(value[index:index + 2], 16) / 255 for index in (1, 3, 5))
        start, end = channels(stops[lower]), channels(stops[lower + 1])
    else:
        start = _TIER_COLORS[stops[lower]]['rgb']
        end = _TIER_COLORS[stops[lower + 1]]['rgb']
    color = tuple(left + (right - left) * weight for left, right in zip(start, end))
    if output == 'rgb':
        return color
    return '#{:02x}{:02x}{:02x}'.format(*(round(channel * 255) for channel in color))
