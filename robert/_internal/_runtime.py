"""Numerical environment bootstrap; keep this module free of scientific imports."""

import os
import sys


_qt_icu_libraries = []


def configure_windows_qt():
    """Keep conda's versioned ICU exports from shadowing Qt's Windows ICU API."""
    if sys.platform != 'win32' or _qt_icu_libraries:
        return
    import ctypes
    from pathlib import Path

    # Qt uses the unversioned Windows ICU API. Conda's ICU DLLs have the same
    # filenames but versioned exports; loading those first breaks QtCore imports.
    # Load the OS libraries by absolute path before Qt resolves its dependencies.
    system = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32'
    for name in ('icuuc.dll', 'icuin.dll'):
        library = system / name
        if library.is_file():
            try:
                _qt_icu_libraries.append(ctypes.WinDLL(str(library)))
            except OSError:
                # Leave normal Qt loading in place on older Windows versions.
                pass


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
