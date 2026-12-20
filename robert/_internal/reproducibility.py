"""Scoped numerical controls and runtime records for scientific workflows."""

from functools import wraps
import hashlib
import importlib.metadata
import json
from numbers import Integral, Real
import os
from pathlib import Path
import platform
from threading import RLock


# Native thread limits and matplotlib configuration are process-wide resources.
# Nested module calls are allowed; concurrent workflows in one process serialize.
_WORKFLOW_LOCK = RLock()


def _json_scalar(value):
    """Handle numerical scalar options supplied by NumPy-based notebooks."""
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f'Cannot serialize runtime value of type {type(value).__name__}')


def validate_openblas_kernel(pools):
    """Check an explicitly requested reference kernel instead of silently falling back."""
    requested = os.environ.get('ROBERT_OPENBLAS_CORETYPE', '').strip()
    if not requested:
        return
    libraries = [p for p in pools if p.get('internal_api') == 'openblas']
    mismatches = [p.get('architecture') for p in libraries
                  if str(p.get('architecture', '')).casefold() != requested.casefold()]
    if not libraries or mismatches:
        actual = [p.get('architecture') for p in libraries]
        raise RuntimeError(
            f'Requested ROBERT_OPENBLAS_CORETYPE={requested}, but loaded OpenBLAS '
            f'kernels are {actual}. Start a fresh Python process, import robert '
            'before NumPy/SciPy, and choose a CPU target supported by your '
            'OpenBLAS build and hardware. Restart the Jupyter kernel if needed. '
            'This setting requires OpenBLAS; it does not configure MKL or Accelerate.'
        )


def reproducible(function):
    """Limit loaded BLAS/OpenMP pools and isolate plot styles for each workflow."""
    @wraps(function)
    def run(*args, **kwargs):
        import matplotlib as mpl
        from threadpoolctl import threadpool_info, threadpool_limits
        from robert._internal._parallel import execution_scope
        from robert._internal._evaluation import evaluation_scope

        with _WORKFLOW_LOCK, execution_scope(), evaluation_scope():
            with threadpool_limits(limits=1):
                validate_openblas_kernel(threadpool_info())
                # Preserve the caller's backend and interactive mode while making
                # figures independent of notebook styles and earlier ROBERT calls.
                defaults = {k: v for k, v in mpl.rcParamsDefault.items()
                            if k not in ('backend', 'interactive')}
                with mpl.rc_context(rc=defaults):
                    return function(*args, **kwargs)
    return run


def write_runtime_manifest(args, module):
    """Record the runtime inside the numerical context, before its limits restore."""
    from threadpoolctl import threadpool_info

    packages = {}
    for name in ('robert', 'numpy', 'scipy', 'scikit-learn', 'pandas', 'shap',
                 'joblib', 'threadpoolctl', 'bayesian-optimization', 'matplotlib'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    from robert._version import ROBERT_VERSION

    source = Path(__file__).resolve().parents[1]
    source_files = sorted([*source.glob('*.py'), *(source / '_internal').glob('*.py')])
    csv_path = Path(args.csv_name) if args.csv_name else None
    record = {
        'module': module.upper(), 'robert_source_version': ROBERT_VERSION,
        'python': platform.python_version(), 'platform': platform.platform(),
        'machine': platform.machine(), 'processor': platform.processor(),
        'packages': packages, 'threadpools': threadpool_info(),
        'requested_openblas_coretype': os.environ.get('ROBERT_OPENBLAS_CORETYPE'),
        'seed': args.seed, 'kfold': args.kfold, 'repeat_kfolds': args.repeat_kfolds,
        'ml_workers': getattr(args, 'ml_workers', 1),
        'ml_workers_requested': getattr(args, 'ml_workers_requested', getattr(args, 'ml_workers', 1)),
        'ml_workers_limit': os.environ.get('ROBERT_MAX_ML_WORKERS'),
        'input_sha256': hashlib.sha256(csv_path.read_bytes()).hexdigest()
                        if csv_path is not None and csv_path.is_file() else None,
        'source_sha256': {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_files},
    }
    path = Path(args.destination) / 'reproducibility.json'
    path.write_text(json.dumps(record, indent=2, default=_json_scalar), encoding='utf-8')
