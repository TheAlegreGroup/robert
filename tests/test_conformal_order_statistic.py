"""Finite-sample ranks, small calibration pools, and empirical marginal coverage."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from robert import RobertModel
from robert.utils import _apply_full_refit_split_conformal, _conformal_abs_residual_quantile


@pytest.mark.parametrize('n,coverage,expected', [(20, .9, 19), (9, .9, 9), (24, .8, 20), (99, .95, 95)])
def test_selects_exact_one_based_rank(n, coverage, expected):
    residuals = np.arange(1., n+1)[::-1]
    original = residuals.copy()
    assert _conformal_abs_residual_quantile(residuals, coverage) == expected
    np.testing.assert_array_equal(residuals, original)


@pytest.mark.parametrize('n,coverage', [(8, .9), (18, .95), (3, .8)])
def test_insufficient_calibration_is_unbounded_instead_of_clipped(n, coverage):
    assert np.isinf(_conformal_abs_residual_quantile(np.arange(1., n+1), coverage))


@pytest.mark.parametrize('residuals,coverage', [([], .9), ([1., np.nan], .9),
    ([1., np.inf], .9), ([-1., 1.], .8), ([1.], 0), ([1.], 1), ([1.], np.nan)])
def test_invalid_residuals_or_coverage_cannot_make_a_finite_interval(residuals, coverage):
    assert np.isnan(_conformal_abs_residual_quantile(residuals, coverage))


@pytest.mark.parametrize('n,coverage', [(9, .9), (20, .9), (40, .8)])
def test_empirical_coverage_matches_exchangeable_rank_probability(n, coverage):
    # Fixed zero predictor, independent continuous noise; each trial supplies a
    # fresh calibration pool and one new target. Refitting is deliberately absent
    # so this tests the rank rule's guarantee, not ROBERT's approximate refit path.
    rng = np.random.default_rng(814)
    errors = np.abs(rng.normal(size=(12000, n+1)))
    widths = [_conformal_abs_residual_quantile(row[:-1], coverage) for row in errors]
    observed = np.mean(errors[:, -1] <= widths)
    expected = np.ceil((n+1)*coverage)/(n+1)
    assert observed == pytest.approx(expected, abs=.012)


def test_small_split_uses_explicit_oof_fallback_without_changing_predictions():
    X = pd.DataFrame({'x': np.arange(12.)})
    y = pd.Series(2*X.x+1)
    data = {'X_train_scaled': X, 'y_train': y, 'y_pred_train': [100.]*len(y)}
    owner = SimpleNamespace(args=SimpleNamespace(seed=42, conformal_enable=True,
                            conformal_coverage=.9, conformal_calib_frac=.15))
    result = _apply_full_refit_split_conformal(owner, {'type': 'reg'}, data, LinearRegression(),
                                               y_cv_mean_train=y+1)
    assert result['full_refit_conformal_method'] == 'oof_mean'
    assert result['full_refit_conformal_half_width'] == pytest.approx(1.)
    assert result['y_pred_train'] == [100.]*len(y)


def test_api_small_pool_reports_actionable_unavailable_interval():
    model = RobertModel(problem_type='reg')
    model.problem_type_ = 'reg'
    model.model_data_ = dict(type='reg', seed=0, kfold=2, repeat_kfolds=1)
    model._training_X_ = np.arange(4.).reshape(-1, 1)
    model._training_y_ = np.arange(4.)
    model.estimator_ = LinearRegression()
    model._cv_models_ = None
    model._conformal_half_width_ = None
    with pytest.raises(RuntimeError, match='Increase conformal_calib_frac'):
        model._conformal_width()
    assert model.conformal_calibration_method_ == 'unavailable'
