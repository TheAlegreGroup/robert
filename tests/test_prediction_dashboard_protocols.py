"""Read native PDF summaries and display real prediction data in Qt panels."""

import pandas as pd
import pymupdf as fitz
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from gui_easyrob.utils import predictions_utils as predictions


@pytest.mark.parametrize('score,state', [(0, 'FAILED'), (3, 'FAILED'), (5, 'WEAK'), (7, 'DECENT'), (9, 'STRONG')])
def test_native_pdf_summary_to_prediction_dashboard(tmp_path, qtbot, score, state):
    pdf = tmp_path / 'CheckML_report_No_PFI.pdf'
    with fitz.open() as document:
        page = document.new_page(width=600, height=800)
        page.insert_text((25, 50), f'Interpolation . Score {score}', fontsize=12)
        page.insert_text((25, 80), 'Model = RF; CV = 5-fold', fontsize=10)
        page.insert_text((25, 110), 'Points = 40; Descriptors = 3', fontsize=10)
        page.insert_text((325, 50), f'Boundary robustness . Score {score}', fontsize=10)
        page.insert_text((325, 80), 'Scaled RMSE (Low): 15%', fontsize=10)
        page.insert_text((325, 110), 'Scaled RMSE (High): 20%', fontsize=10)
        document.save(pdf)
    frame = pd.DataFrame({'Name': ['a', 'b', 'c'], 'target_pred': [1.2, 2.4, 3.6]})
    assessment = predictions.evaluate_predictions_for_model(tmp_path/'input.csv', frame, 'No_PFI')
    assert assessment['score'] == score
    assert assessment['scenario']['state'] == state
    assert assessment['prediction_info']['predictions_identical'] is False
    assert predictions.extract_scores_from_robert_report(pdf) == {
        'title': 'Interpolation', 'score': score, 'model_line': 'Model = RF; CV = 5-fold',
        'points_line': 'Points = 40; Descriptors = 3'}
    assert predictions.extract_boundary_scores(pdf) == score
    headline = predictions.extract_robert_fragment_image(pdf)
    boundary = predictions.extract_boundary_fragment(pdf)
    assert headline is not None and not headline.isNull()
    assert boundary is not None and not boundary.isNull()
    assert headline.width() > headline.height() > 0
    panel = predictions.PredictionDashboardPanel(assessment['scenario'],
        pdf_image=headline, boundary_score=score, boundary_image=boundary, external_plot=headline)
    qtbot.addWidget(panel)
    labels = [label.text() for label in panel.findChildren(QLabel)]
    assert 'Model Performance Overview' in labels
    assert 'Boundary Robustness' in labels
    assert 'External Test Set Validation' in labels
    assert any('boundary robustness' in label for label in labels)
    initial = panel._expanded
    panel.toggle_btn.click()
    assert panel._expanded is not initial
    panel.toggle_btn.click()
    assert panel._expanded is initial
    identical = frame.assign(target_pred=1.2)
    assert predictions.evaluate_predictions_for_model(tmp_path/'input.csv', identical, 'No_PFI')['scenario']['state'] == 'FAILED'


def test_missing_corrupt_and_classification_pdf_summaries(tmp_path, qapp):
    missing = tmp_path/'missing.pdf'
    corrupt = tmp_path/'corrupt.pdf'
    corrupt.write_bytes(b'Not a PDF')
    for path in (missing, corrupt):
        assert predictions.extract_scores_from_robert_report(path) is None
        assert predictions.extract_boundary_scores(path) is None
        assert predictions.extract_boundary_fragment(path) is None
        assert predictions.extract_robert_fragment_image(path) is None
    classification = tmp_path/'clas.pdf'
    with fitz.open() as document:
        page = document.new_page(width=600, height=800)
        page.insert_text((25, 50), 'Interpolation . Score 7.4')
        page.insert_text((325, 50), 'Disabled in classification problems', fontsize=10)
        document.save(classification)
    assert predictions.extract_scores_from_robert_report(classification)['score'] == 7
    assert predictions.extract_boundary_scores(classification) is None
    assert predictions.extract_boundary_fragment(classification) is None


def test_prediction_csv_loader_and_statistics_use_real_rows(tmp_path, qapp, qtbot, capsys):
    frame = pd.DataFrame({'Name': ['c', 'a', 'b'], 'value_pred': [3., 1., 2.],
                          'value_pred_sd': [.3, .1, .2]})
    path = tmp_path/'predictions.csv'
    frame.to_csv(path, index=False)
    task = predictions.LoadCsvTask('No_PFI', path)
    results = []
    task.signals.done.connect(lambda key, data: results.append((key, data)))
    task.run()
    assert len(results) == 1 and results[0][0] == 'No_PFI'
    pd.testing.assert_frame_equal(results[0][1], frame)
    stats = predictions.ColumnStatsWidget(frame)
    qtbot.addWidget(stats)
    labels = [label.text() for label in stats.findChildren(QLabel)]
    assert any('value_pred</b>' in label and 'min: 1' in label and 'mean: 2' in label and 'max: 3' in label for label in labels)
    empty_stats = predictions.ColumnStatsWidget(frame[['Name']])
    qtbot.addWidget(empty_stats)
    assert any(label.text() == 'No numeric columns' for label in empty_stats.findChildren(QLabel))
    model = predictions.PandasTableModel(frame)
    proxy = predictions.NumericSortProxy()
    proxy.setSourceModel(model)
    proxy.sort(1, Qt.SortOrder.AscendingOrder)
    assert [proxy.index(i, 0).data() for i in range(3)] == ['a', 'b', 'c']
    bad = predictions.LoadCsvTask('bad', tmp_path/'absent.csv')
    bad_results = []
    bad.signals.done.connect(lambda *args: bad_results.append(args))
    bad.run()
    assert not bad_results and 'Failed to load CSV' in capsys.readouterr().out
