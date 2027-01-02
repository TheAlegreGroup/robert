"""Boundary parity plots must use interpolation's SD values and artist styling."""

from types import SimpleNamespace

import matplotlib.colors as colors
from matplotlib.container import ErrorbarContainer
import numpy as np

from robert import utils


def test_boundary_error_bars_match_interpolation_values_and_style(monkeypatch, tmp_path):
    runner = SimpleNamespace(args=SimpleNamespace(
        type='reg', output_mode='full', log=SimpleNamespace(write=lambda message: None)))
    data = dict(
        y_train=np.array([0., 1., 2., 3.]), y_pred_train=np.array([.1, .9, 2.2, 2.8]),
        y_test=np.array([.5, 2.5]), y_pred_test=np.array([.6, 2.3]),
        y_pred_train_sd=np.array([.05, .1, .2, .15]), y_pred_test_sd=np.array([.12, .25]),
    )
    snapshots = []

    def capture(*args, **kwargs):
        axis = utils.plt.gca()
        bars = [container for container in axis.containers if isinstance(container, ErrorbarContainer)]
        snapshots.append((bars, [text.get_text() for text in axis.get_legend().get_texts()]))

    monkeypatch.setattr(utils, 'save_plot', capture)
    path = str(tmp_path / 'model_No_PFI')
    utils.graph_reg(runner, data, {'y': 'selectivity'}, ['10x 5-fold CV', 'test'], path,
                    utils.get_graph_style(), print_fun=False)
    for prefix in ('high_', 'low_', 'ad_'):
        utils._boundary_scatter(
            runner, {'y': 'selectivity'}, path, prefix,
            data['y_train'], data['y_pred_train'], data['y_test'], data['y_pred_test'],
            'CV pool', 'Held-out boundary', print_fun=False,
            rest_sd=data['y_pred_train_sd'], extreme_sd=data['y_pred_test_sd'])

    assert len(snapshots) == 4
    assert snapshots[0][1] == ['10x 5-fold CV', 'test']
    for bars, legend in snapshots[1:]:
        assert legend == ['CV pool', 'Held-out boundary']
    for bars, _ in snapshots:
        assert len(bars) == 2
        for bar, split in zip(bars, ('train', 'test')):
            line, caps, collections = bar.lines
            assert line is None
            assert len(caps) == 2 and len(collections) == 1
            assert all(cap.get_markersize() == 4 for cap in caps)  # capsize=2 pt
            assert all(cap.get_alpha() == .7 for cap in caps)
            collection = collections[0]
            np.testing.assert_allclose(collection.get_linewidths(), [.8])
            np.testing.assert_allclose(collection.get_colors(), [colors.to_rgba('#a0a0a0', .7)])
            assert collection.get_zorder() == 1
            expected = [[[x, pred - sd], [x, pred + sd]] for x, pred, sd in
                        zip(data[f'y_{split}'], data[f'y_pred_{split}'], data[f'y_pred_{split}_sd'])]
            np.testing.assert_allclose(collection.get_segments(), expected)


def test_boundary_scatter_keeps_optional_sd_for_existing_callers(monkeypatch, tmp_path):
    runner = SimpleNamespace(args=SimpleNamespace(output_mode='full', log=SimpleNamespace(write=lambda message: None)))
    captures = []
    monkeypatch.setattr(utils, 'save_plot', lambda *args, **kwargs: captures.append(
        [bar for bar in utils.plt.gca().containers if isinstance(bar, ErrorbarContainer)]))
    utils._boundary_scatter(runner, {'y': 'selectivity'}, str(tmp_path / 'model'), 'high_',
                            np.array([0., 1.]), np.array([.1, .9]), np.array([2.]), np.array([1.8]),
                            'CV pool', 'Held-out boundary', print_fun=False)
    assert captures == [[]]
