"""Exercise the native and scientific interfaces used by the supported stack."""

import importlib.metadata
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


def test_numba_compiles_against_the_installed_numpy():
    from numba import njit

    @njit
    def squared_norm(values):
        return np.sum(values * values)

    values = np.arange(12, dtype=np.float64)
    assert squared_norm(values) == np.dot(values, values)


def test_pdf_renderer_and_reader_preserve_text_and_links():
    from io import BytesIO
    from reportlab.pdfgen.canvas import Canvas
    from checkml._frontpage_primitives import BODY, init_fonts
    import pymupdf

    init_fonts()
    stream = BytesIO()
    page = Canvas(stream)
    page.setFont(BODY, 12)
    page.drawString(40, 800, 'Model = RF')
    page.linkURL('https://www.checkml.org', (40, 790, 140, 815))
    page.save()
    with pymupdf.open(stream=stream.getvalue(), filetype='pdf') as document:
        assert document.page_count == 1
        assert 'RF' in document[0].get_text()
        assert any(link.get('uri') == 'https://www.checkml.org' for link in document[0].get_links())


def test_desktop_starts_with_the_installed_qt():
    script = '''
import robert.gui_easyrob
from PySide6.QtWidgets import QApplication, QLabel
app = QApplication([])
label = QLabel('ROBERT')
label.resize(160, 50)
assert not label.grab().isNull()
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True,
                            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'), timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_aqme_210_real_descriptor_handoff(tmp_path):
    try:
        version = importlib.metadata.version('aqme')
    except importlib.metadata.PackageNotFoundError:
        pytest.skip('AQME 2.1.0 is optional and requires Python 3.14.')
    if version != '2.1.0':
        pytest.skip('This integration check targets AQME 2.1.0.')
    source = pd.DataFrame({'code_name': ['ethanol', 'propane', 'ether'],
                           'SMILES': ['CCO', 'CCC', 'COC'], 'target': [1., 2., 3.]})
    source.to_csv(tmp_path / 'molecules.csv', index=False)
    script = '''
from robert.aqme import aqme
aqme(csv_name='molecules.csv', y='target', names='code_name', nprocs=1,
     qdescp_keywords='--sample 2')
'''
    result = subprocess.run([sys.executable, '-u', '-c', script], cwd=tmp_path,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    descriptors = pd.read_csv(tmp_path / 'AQME-ROBERT_interpret_molecules.csv')
    pd.testing.assert_frame_equal(descriptors[source.columns], source)
    assert descriptors.shape[1] > 20
    assert descriptors.select_dtypes(include='number').notna().all().all()
    assert (tmp_path / 'AQME' / 'CMIN').is_dir()
    assert 'xTB version used: 6.8.0' in result.stdout
    assert 'TBLITE optimisation' in result.stdout
