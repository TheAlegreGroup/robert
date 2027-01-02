"""Rank saturation and numerical-zero errors must not produce misleading diagnostics."""

from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from robert._internal._boundary import leverage_reference_status
from robert._internal._metrics import train_validation_gap
from robert.predict_utils import print_predict
from robert.utils import applicability_domain_plot


@pytest.mark.parametrize('scale', [1e-12, 1., 1e12])
def test_training_gap_uses_target_scale_and_distinguishes_two_negligible_errors(scale):
    ratio, severe = train_validation_gap(2.1e-14 * scale, 1.3 * scale, 10 * scale)
    assert ratio > 1e12 and severe
    assert train_validation_gap(1e-14 * scale, 2e-14 * scale, 10 * scale) == (0., False)
    ratio, severe = train_validation_gap(.001 * scale, .0013 * scale, 100 * scale)
    assert ratio == pytest.approx(1.3)
    assert not severe


@pytest.mark.parametrize('train,cv', [(None, 1.), (1., None), (float('nan'), 1.),
                                    (1., float('inf')), (-1., 1.)])
def test_invalid_errors_are_unavailable_rather_than_severe_gaps(train, cv):
    ratio, severe = train_validation_gap(train, cv, 10.)
    assert np.isnan(ratio)
    assert not severe


def test_numpy_errors_record_a_json_serializable_diagnostic():
    ratio, severe = train_validation_gap(np.float64(2.1e-14), np.float64(1.3), np.float64(10.))
    assert type(ratio) is float
    assert type(severe) is bool
    assert json.dumps({'near_zero_training_gap': severe}) == '{"near_zero_training_gap": true}'


def test_affine_saturation_includes_intercept_but_allows_redundant_columns():
    rng = np.random.default_rng(42)
    wide = rng.normal(size=(24, 200))
    assert leverage_reference_status(wide)['status'] == 'unavailable'
    centered = rng.normal(size=(24, 23))
    centered -= centered.mean(axis=0)
    assert np.linalg.matrix_rank(centered) == 23
    assert leverage_reference_status(centered)['rank'] == 24
    redundant = rng.normal(size=(24, 3)) @ rng.normal(size=(3, 200))
    assert leverage_reference_status(redundant)['status'] == 'available'


@pytest.mark.parametrize('descriptors', [24, 200])
def test_saturated_reference_skips_cv_and_plots_and_records_reason(monkeypatch, descriptors):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(30, descriptors)))
    y = pd.Series(rng.normal(size=30))
    data = dict(X_train=x.iloc[:24], X_test=x.iloc[24:], y_train=y.iloc[:24], y_test=y.iloc[24:])
    messages = []
    owner = SimpleNamespace(args=SimpleNamespace(log=SimpleNamespace(write=messages.append)),
                            _diagnostics_current={})
    for name in ('_cv_within_partition', '_boundary_scatter', '_williams_plot'):
        monkeypatch.setattr('robert.utils.' + name, lambda *a, **k: pytest.fail('Unavailable leverage reached fitting/plotting'))
    applicability_domain_plot(owner, {'type': 'reg'}, data, 'unused')
    assert messages == ['      -  Applicability domain (leverage) : N/A (rank-saturated reference design)']
    status = data['leverage_assessment']
    assert status['status'] == 'unavailable'
    assert status['rank'] == status['reference_rows']
    assert owner._diagnostics_current['leverage_assessment'] == status


@pytest.mark.parametrize('tiny_cv', [False, True])
def test_predict_dat_adds_only_the_requested_two_line_gap_warning(tiny_cv):
    messages = []
    owner = SimpleNamespace(args=SimpleNamespace(log=SimpleNamespace(write=messages.append)),
                            _diagnostics_current={})
    data = dict(X_train=pd.DataFrame(np.zeros((24, 200))), y_train=pd.Series(range(24)),
                y_test=pd.Series(range(6)), r2_train=.1, mae_train=1., rmse_train=2e-14 if tiny_cv else 1.3,
                r2_test=.1, mae_test=1., rmse_test=1.4, y_pred_test_sd=np.zeros(6),
                pred_min=0., pred_max=10., pred_range=10., y_pred_train_sd=np.zeros(24),
                r2_train_infold=1., mae_train_infold=0., rmse_train_infold=1e-14)
    print_predict(owner, data, dict(model='MVL', type='reg', repeat_kfolds=10, kfold=5), 'No_PFI')
    warning = ('   x WARNING! Large training-to-validation gap.\n'
               '      Training error is approximately zero while CV RMSE remains substantial.')
    assert (warning in messages[0]) == (not tiny_cv)
    assert messages[0].count('WARNING!') == int(not tiny_cv)
    assert owner._diagnostics_current['near_zero_training_gap'] == (not tiny_cv)
