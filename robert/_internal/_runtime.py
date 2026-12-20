"""Numerical environment bootstrap; keep this module free of scientific imports."""

import os


def configure_environment():
    """Set startup defaults before NumPy/SciPy initialize their native libraries."""
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ.setdefault(name, '1')
    os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
    requested = os.environ.get('ROBERT_OPENBLAS_CORETYPE', '').strip()
    if requested:
        # This is opt-in. Validate the actual loaded kernels when a workflow runs;
        # changing an environment variable cannot reconfigure an initialized BLAS.
        os.environ['OPENBLAS_CORETYPE'] = requested
