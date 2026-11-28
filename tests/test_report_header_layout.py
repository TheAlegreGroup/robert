"""Branding must not change the vertical space available on report page one."""

from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pymupdf
import pytest
from weasyprint import CSS, HTML

from robert.report import report
from robert.report_utils import css_content


@pytest.mark.parametrize('checkml,filename', [(False, 'Robert_logo.jpg'), (True, 'CheckML_logo.jpg')])
def test_logo_changes_preserve_each_brands_header_footprint(checkml, filename):
    icons = Path(__file__).resolve().parents[1] / 'robert' / 'report'
    renderer = report.__new__(report)
    renderer.args = SimpleNamespace(path_icons=icons)
    renderer.eval_only = checkml
    citation = '<p style="margin-top:-9px;"><br>HEADER CITATION</p>'
    markup = renderer.print_header(citation)
    baseline_style = ('width: auto; height: 70px; max-width: 50%; object-fit: contain; margin-top: -12px;'
                      if checkml else 'width: 50%; margin-top: -12px;')
    baseline = f'''<h1 style="text-align: center; margin-bottom: 0.5em;">
        <img src="{(icons / filename).as_uri()}" alt="" style="display: block;
        margin-left: auto; margin-right: auto; {baseline_style}"/>
        <span style="font-weight:bold;"></span></h1>{citation}'''
    positions = []
    for html in [baseline, markup]:
        pdf = HTML(string=html).write_pdf(stylesheets=[CSS(string=css_content('input.csv', 'test', checkml))])
        with pymupdf.open(stream=pdf, filetype='pdf') as document:
            image = document[0].get_images()[0]
            bounds = document[0].get_image_rects(image[0])[0]
            with Image.open(icons / filename) as source:
                assert bounds.width / bounds.height == pytest.approx(source.width / source.height, rel=1e-5)
            positions.append((bounds.height, document[0].search_for('HEADER CITATION')[0].y0))
    scale = 1.05 ** 2 if checkml else 1.0
    assert positions[1][0] == pytest.approx(positions[0][0] * scale, abs=0.01)
    assert positions[0][1] == pytest.approx(positions[1][1], abs=0.01)
