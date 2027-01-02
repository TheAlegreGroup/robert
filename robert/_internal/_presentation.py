"""Presentation choices are independent of numerical validation settings."""


def figures_enabled(owner):
    return getattr(owner.args, 'output_mode', 'full') == 'full'


def record(owner, key, value):
    diagnostics = getattr(owner, '_diagnostics_current', None)
    if diagnostics is not None:
        if isinstance(value, str):
            from robert._internal._output import public_text
            value = public_text(value)
        diagnostics[key] = value


def record_relevance(owner, message, shap=False):
    from checkml.report import _has_low_relevance_descp
    lines = message.splitlines()
    start = next(index for index, line in enumerate(lines) if line.strip())
    low = _has_low_relevance_descp(lines, start, shap=shap)
    current = getattr(owner, '_diagnostics_current', {})
    record(owner, 'low_relevance', current.get('low_relevance', False) or low)


def validate_presentation(options):
    if options.output_mode not in ('full', 'scores'):
        raise ValueError("output_mode must be 'full' or 'scores'.")
    if not isinstance(options.explanations, bool):
        raise TypeError('explanations must be True or False.')
    if not options.explanations and options.output_mode != 'scores':
        raise ValueError("explanations=False requires output_mode='scores'.")
