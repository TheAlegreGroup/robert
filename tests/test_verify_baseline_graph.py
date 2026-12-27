"""Baseline bars remain on the unscored side and N/A tests have no measured height."""
import importlib
from pathlib import Path

import numpy as np
import pytest

from robert.verify import verify
from robert import utils


@pytest.mark.parametrize('problem,cv', [('reg', 1.), ('clas', .7), ('clas', 0.)])
def test_actual_plot_groups_two_unscored_baselines_and_keeps_thresholds_on_the_left(tmp_path, monkeypatch, problem, cv):
    runner = object.__new__(verify)
    values = dict(error_type='rmse' if problem == 'reg' else 'mcc', CV_score=cv,
                  y_mean=2. if problem == 'reg' else 0.,
                  y_shuffle=2. if problem == 'reg' else -.1,
                  onehot=1.1 if problem == 'reg' else .6,
                  cluster=1.8 if problem == 'reg' else cv, cluster_skipped=problem == 'clas',
                  mvl=1.2 if problem == 'reg' else .65,
                  mvl_name='MVL' if problem == 'reg' else 'Logistic', mvl_status='similar')
    logs, values, metrics = runner.analyze_tests(values)
    assert metrics['test_names'] == ['Model', 'y_shuffle', 'onehot', 'cluster']
    assert len(metrics['baselines']) == 2
    assert 'not scored' in logs[0] and 'scoring penalty' not in logs[0]
    saved = {}

    def inspect_plot(path, **kwargs):
        ax = utils.plt.gca()
        names = [label.get_text() for label in ax.get_xticklabels()]
        assert names[:4] == metrics['test_names']
        assert names[4] == ('y-mean' if problem == 'reg' else 'majority')
        assert names[5] == ('MVL' if problem == 'reg' else 'Logistic')
        assert any(np.array_equal(line.get_xdata(), [3.5, 3.5]) for line in ax.lines)
        assert len(ax.patches) == 6
        if problem == 'clas':
            assert ax.patches[3].get_height() == 0
        assert all(np.isfinite(ax.get_ylim())) and ax.get_ylim()[0] < ax.get_ylim()[1]
        assert 'Baselines (not scored)' in [text.get_text() for text in ax.texts]
        saved['path'] = Path(path)

    monkeypatch.setattr(utils, 'save_plot', inspect_plot)
    utils.plot_metrics(dict(model='RF'), 'No_PFI', metrics, values, show_title=False, destination=tmp_path)
    assert saved['path'].name == 'VERIFY_tests_RF_No_PFI.png'
