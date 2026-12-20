"""
Results of a CHECKML run, for scripts and Jupyter notebooks.

    from robert.checkml import checkml

    results_checkml = checkml(csv_name="checkml_example.csv", names="Name", y="Target_values")

    results_checkml.score_interpolation        # 0-10, one decimal (None when unavailable)
    results_checkml.score_boundary             # regression only
    results_checkml.subscores.flawed           # each bar of the PDF's radar plots
    results_checkml.cv_test                    # CV-Test Split Diagnostic, one row per check
    results_checkml.warnings.severe            # the warnings listed on the PDF's page 2
    results_checkml.to_dict()                  # everything as plain JSON-ready values

The same values are written to CHECKML/checkml_results.json, so a program that runs CheckML
as a separate process (i.e. through the command line) can read them without parsing the PDF.
Every value comes from the same dictionaries REPORT uses to draw the PDF: nothing is
recalculated here.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

RESULTS_FILE = 'CHECKML/checkml_results.json'
SCHEMA_VERSION = 1

# (attribute, data_score key) of each sub-score, as numbered in the PDF's Section B
INTERPOLATION_SUBSCORES = (
    ('flawed', 'flawed_mod_score'),
    ('cv', 'cv_score_combined'),
    ('test', 'test_score_combined'),
    ('train_val_gap', 'train_val_gap_score'),
    ('cv_vs_test', None),   # diff_scaled_rmse_score (regression) or diff_mcc_score (classification)
    ('stability', 'cv_sd_score'),
)
BOUNDARY_SUBSCORES = (
    ('high_prediction', 'sorted_cv_high_score'),
    ('high_spearman', 'spearman_score_high'),
    ('high_degradation', 'degradation_score_high'),
    ('low_prediction', 'sorted_cv_low_score'),
    ('low_spearman', 'spearman_score_low'),
    ('low_degradation', 'degradation_score_low'),
    ('leverage', 'applicability_domain_score'),
)


def _plain(value):
    """numpy numbers, NaN and nested containers as values json.dumps() accepts."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, 'item') and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (TypeError, ValueError):
            return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _one_decimal(value):
    value = _plain(value)
    return None if value is None else round(float(value), 1)


@dataclass
class Subscores:
    flawed: float | None = None
    cv: float | None = None
    test: float | None = None
    train_val_gap: float | None = None
    cv_vs_test: float | None = None
    stability: float | None = None
    high_prediction: float | None = None
    high_spearman: float | None = None
    high_degradation: float | None = None
    low_prediction: float | None = None
    low_spearman: float | None = None
    low_degradation: float | None = None
    leverage: float | None = None


@dataclass
class Warnings:
    severe: list = field(default_factory=list)
    moderate: list = field(default_factory=list)


@dataclass
class CheckMLResults:
    """One PDF's results (No PFI, or PFI when the descriptors were filtered)."""
    model_type: str = ''                  # 'reg' or 'clas'
    model: str = ''                       # i.e. 'MVL', 'RandomForestRegressor'
    score_available: bool = True          # True when all applicable totals are available
    score_unavailable_reason: str | None = None
    score_interpolation: float | None = None
    score_boundary: float | None = None   # regression only
    score_interpolation_available: bool = False
    score_boundary_available: bool = False
    subscores: Subscores = field(default_factory=Subscores)
    cv_test: list = field(default_factory=list)   # [{'check', 'status', 'difference_pct'}]
    warnings: Warnings = field(default_factory=Warnings)
    pdf: str | None = None
    robert_version: str = ''
    raw: dict = field(default_factory=dict)       # every value REPORT computed (data_score)

    def to_dict(self) -> dict:
        return _plain(asdict(self))


def build(data_score: dict, warnings_dict: dict, suffix: str, pred_type: str, model: str = '',
          pdf: str | None = None, robert_version: str = '') -> CheckMLResults:
    """Collect one PDF's results from REPORT's data_score and warnings dictionaries."""
    from robert.report import report
    from robert._internal._metrics import finite_metric, score_protocol_available

    def get(key):
        return data_score.get(f'{key}_{suffix}')

    calibrated = score_protocol_available(data_score, suffix)
    interpolation_available = calibrated and finite_metric(get('interp_score'))
    boundary_available = calibrated and pred_type == 'reg' and finite_metric(get('extrap_score'))
    available = interpolation_available and (pred_type != 'reg' or boundary_available)
    unavailable_reason = get('score_unavailable_reason')
    if calibrated and not available:
        unavailable_reason = unavailable_reason or 'nonfinite_metrics'
    sub = {}
    for name, key in INTERPOLATION_SUBSCORES:
        if key is None:
            key = 'diff_scaled_rmse_score' if pred_type == 'reg' else 'diff_mcc_score'
        sub[name] = _one_decimal(get(key))
    if pred_type == 'reg':
        for name, key in BOUNDARY_SUBSCORES:
            sub[name] = _one_decimal(get(key))

    _, _, rows = report.cv_test_diagnostic(data_score, suffix, pred_type)
    cv_test = [{'check': label, 'status': status,
                'difference_pct': None if value in ('unavailable', 'unbounded')
                else float(value.rstrip('%'))}
               for status, _, _, label, value in rows]

    return CheckMLResults(
        model_type=pred_type, model=model, score_available=available,
        score_unavailable_reason=unavailable_reason,
        score_interpolation=_one_decimal(get('interp_score')) if interpolation_available else None,
        score_boundary=_one_decimal(get('extrap_score')) if boundary_available else None,
        score_interpolation_available=interpolation_available,
        score_boundary_available=boundary_available,
        subscores=Subscores(**sub), cv_test=cv_test,
        warnings=Warnings(_plain(warnings_dict.get(f'severe_warnings_{suffix}', [])),
                          _plain(warnings_dict.get(f'moderate_warnings_{suffix}', []))),
        pdf=pdf, robert_version=robert_version,
        raw={k[:-len(suffix) - 1]: _plain(v) for k, v in data_score.items()
             if k.endswith(f'_{suffix}')})


def write(results: dict, folder: str | Path = '.') -> Path:
    """{'No PFI': CheckMLResults, 'PFI': ...} as CHECKML/checkml_results.json."""
    path = Path(folder) / RESULTS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'schema_version': SCHEMA_VERSION,
                                **{k: v.to_dict() for k, v in results.items()}}, indent=2),
                    encoding='utf-8')
    return path
