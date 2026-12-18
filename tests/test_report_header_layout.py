"""Branding and model labels must preserve the first-page report layout."""

import re
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pymupdf
import pytest
from weasyprint import CSS, HTML

from robert.report import report
from robert.report_utils import combine_cols, css_content, get_col_score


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


def _summary_metadata(model, suffix):
    values = {'ML_model': model, 'proportion_ratio_print': 'CV:test 80:20',
              f'interp_score_{suffix}': 6.3, f'total_points_{suffix}': 166,
              f'cv_points_{suffix}': 133, f'test_points_{suffix}': 33,
              f'points_descp_ratio_{suffix}': '166:8'}
    return get_col_score('', values, suffix, 'interpolation', '')


def _render_metadata(markup):
    return HTML(string=combine_cols([markup, '<p>BOUNDARY REFERENCE</p>'], right_offset=25)).write_pdf(
        stylesheets=[CSS(string=css_content('test_checkml.csv', 'test', True))])


@pytest.mark.parametrize('suffix', ['No PFI', 'PFI'])
@pytest.mark.parametrize('model', [
    'RF', 'MVL', 'RandomForestRegressor', 'HistGradientBoostingRegressor',
    'HistGradientBoostingClassifier', 'GaussianProcessClassifier',
])
def test_model_summary_fits_one_line_without_changing_other_rows(model, suffix):
    # Independently render the requested wording at the normal size. Whether
    # it needs shrinking depends on the installed fonts, not the platform name.
    normal = (f'<p style="font-size:12px;">Model = {model}'
              '&nbsp;&nbsp;&middot;&nbsp;&nbsp;CV:test = 80:20</p>')
    with pymupdf.open(stream=_render_metadata(normal), filetype='pdf') as reference:
        normal_fits = any('Model' in line and '80:20' in line
                         for line in reference[0].get_text().splitlines())
    with pymupdf.open(stream=_render_metadata(_summary_metadata(model, suffix)), filetype='pdf') as document:
        assert len(document) == 1
        page = document[0]
        lines = [line for block in page.get_text('dict')['blocks'] if 'lines' in block
                 for line in block['lines']]
        model_lines = [line for line in lines
                       if any('Model' in span['text'] for span in line['spans'])]
        assert len(model_lines) == 1
        model_line = model_lines[0]
        text = re.sub(r'\s+', ' ', ''.join(span['text'] for span in model_line['spans']))
        assert text == f'Model = {model} \u00b7 CV:test = 80:20'
        sizes = [span['size'] for span in model_line['spans']]
        if normal_fits:
            assert sizes == pytest.approx([9.] * len(sizes), abs=.01)
        else:
            assert max(sizes) < 9.
        column_right = page.search_for('BOUNDARY REFERENCE')[0].x0 - 25*.75
        assert model_line['bbox'][2] <= column_right + .1
        points = page.search_for('Points = 166')[0]
        points_spans = [span for line in lines for span in line['spans'] if 'Points =' in span['text']]
        assert points_spans[0]['size'] == pytest.approx(9.)
        with pymupdf.open(stream=_render_metadata(_summary_metadata('RF', suffix)), filetype='pdf') as control:
            assert points.y0 == pytest.approx(control[0].search_for('Points = 166')[0].y0, abs=.05)


@pytest.mark.parametrize('model_name', ['RandomForestRegressor', 'HistGradientBoostingRegressor'])
def test_checkml_long_model_names_keep_section_a_on_first_page(tmp_path, monkeypatch, model_name):
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from robert.checkml import checkml

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(42)
    features = rng.normal(size=(166, 8))
    frame = pd.DataFrame(features, columns=[f'x{i}' for i in range(8)])
    frame['Name'] = [f'mol-{i:03}' for i in range(166)]
    frame['target'] = 3*features[:, 0] - features[:, 1] + rng.normal(0, .1, 166)
    frame.to_csv('input.csv', index=False)
    estimator = (RandomForestRegressor(n_estimators=8, max_depth=3, random_state=0)
                 if model_name == 'RandomForestRegressor'
                 else HistGradientBoostingRegressor(max_iter=8, max_depth=3, random_state=0))
    checkml(csv_name='input.csv', y='target', names='Name', model_obj=estimator,
            debug_report=True, ml_workers=1)
    with pymupdf.open('ROBERT_report_No_PFI.pdf') as document:
        first_page = document[0].get_text()
        assert any(model_name in line and 'CV:test = 80:20' in line
                   for line in first_page.splitlines())
        for text in ('Model metrics', '10x 5-fold CV', 'Test :',
                     'CV-Test Split Diagnostic', 'Considerations when using CheckML'):
            assert text in first_page
        assert first_page.count('Score breakdown') == 2
        assert 'Results summary' in document[1].get_text()
