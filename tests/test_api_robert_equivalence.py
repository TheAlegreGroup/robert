"""Compare real CLI and API runs module by module, including native PDF reports."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from robert import RobertModel
from robert.api import _chdir
from robert.predict import predict
from checkml.report import report as checkml_stage


ROOT = Path(__file__).resolve().parents[1]
CASES = ['numeric_pfi', 'array_pfi', 'screened_models', 'onehot_missing', 'ordinal', 'binary', 'multiclass']


def _dataset(case):
    rng = np.random.default_rng(815)
    n = 48
    count = 12 if case in ('numeric_pfi', 'array_pfi') else 3
    X = pd.DataFrame(rng.normal(size=(n, count)), columns=[f'x{i}' for i in range(count)])
    X.insert(0, 'Name', [f'mol-{i:03}' for i in range(n)])
    y = pd.Series(2*X.x0 + X.x1**2 + rng.normal(0, .1, n), name='response')
    opts = dict(model=['MVL'], kfold=3, repeat_kfolds=2, seed=17, pfi_epochs=2,
                init_points=1, n_iter=0, all_models=False, auto_type=False, ml_workers=1)
    if case in ('numeric_pfi', 'array_pfi'):
        y = pd.Series(5*X.x10 + 2*X.x2 + rng.normal(0, .1, n), name='response')
        opts.update(corr_filter_x=False, rfecv_filter=False, pfi_max=2)
        if case == 'numeric_pfi':
            # At least one discovery comparison must issue real scores; custom
            # CV protocols deliberately return unavailable totals in CheckML.
            opts.update(kfold=5, repeat_kfolds=10)
    elif case == 'screened_models':
        opts.update(model=['RF', 'GB', 'NN', 'MVL'], all_models=True)
    elif case in ('onehot_missing', 'ordinal'):
        X['solvent'] = ['a', 'b', 'c']*(n//3)
        X['catalyst'] = ['a', 'b']*(n//2)
        y += X.solvent.map({'a': 3., 'b': -2., 'c': 1.})
        if case == 'onehot_missing':
            X.loc[[2, 10, 23], 'x0'] = np.nan
            X['sparse'] = np.arange(n, dtype=float)
            X.loc[:15, 'sparse'] = np.nan
            X.loc[8, ['x0', 'x1', 'x2']] = np.nan
            X.loc[8, 'solvent'] = 'only-in-removed-row'
        else:
            opts['categorical'] = 'numbers'
    elif case in ('binary', 'multiclass'):
        classes = 2 if case == 'binary' else 3
        labels = np.tile(np.arange(classes), n//classes)
        X['x0'] += 2*labels
        y = pd.Series(np.asarray(['low', 'middle', 'high'])[:classes][labels], name='response')
        opts.update(type='clas', model=['LOGISTIC'])
    external = X.iloc[[11, 3, 21, 7]].copy().reset_index(drop=True)
    external['Name'] = [f'external-{i}' for i in range(len(external))]
    # External values are independent rows and can include missing numeric predictors.
    external['x1'] += .37
    if case == 'onehot_missing':
        external.loc[0, 'x0'] = np.nan
    if case == 'ordinal':
        external['solvent'] = 'b'  # A batch containing only one training category.
    return X, y, external, opts


def _assert_frame(left, right):
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=False,
                                  rtol=1e-10, atol=1e-10)


def _summary(log):
    lines = log.read_text(encoding='utf-8').splitlines()
    # Numerical results, diagnostics, baseline statuses and every model/variant block.
    return [line.strip() for line in lines if any(token in line for token in (
        '------- Starting model', 'Original ', 'y_mean:', 'y_shuffle:', 'onehot:', 'cluster:',
        'Sorted ', 'baseline (not scored)', 'Summary of results', 'Points CV', 'Proportion ',
        'Number of descriptors', '-fold CV :', 'Test :', 'Average SD', 'y range of dataset',
        'Train fit (in-fold)', 'Ratio 50%', '50% highest', '50% lowest', 'coefficient of variation',
        'Real range extension', 'Degradation baseline', 'y SD at', 'y range at', 'Spearman rank',
        'Applicability domain (leverage)', 'Average agreement', 'Uncertainty coverage',
        'Uncertainty RMSE ratio',
    ))]


def _result_dict(results):
    def numerical(item):
        value = item.to_dict()
        value.pop('pdf')
        value['raw'].pop('explanations_assessed', None)
        return value
    return {model: {variant: numerical(item) for variant, item in variants.items()}
            for model, variants in results.items()}


@pytest.mark.parametrize('case', CASES)
def test_api_matches_cli_in_every_module(tmp_path, monkeypatch, case):
    if sys.platform == 'win32':
        monkeypatch.setenv('WEASYPRINT_DLL_DIRECTORIES', str(Path(sys.prefix) / 'Library/bin'))
    try:
        import weasyprint  # Native rendering is real, not mocked.
    except (ImportError, OSError) as error:
        pytest.skip(f'Native PDF dependencies are unavailable: {error}')
    X, y, external, options = _dataset(case)
    names = 'Name'
    if case == 'array_pfi':
        names = '__robert_name__'
        X = X.rename(columns={'Name': names})
        X[names] = [f'row-{i:08}' for i in range(len(X))]
        external = external.rename(columns={'Name': names})
    api_dir, cli_dir = tmp_path / 'api', tmp_path / 'cli'
    api_dir.mkdir()
    cli_dir.mkdir()
    X.assign(response=y).to_csv(cli_dir / 'train.csv', index=False)
    common = dict(options, debug_report=True)
    command = [sys.executable, '-m', 'robert', '--csv_name', 'train.csv', '--names', names, '--y', 'response']
    for key, value in common.items():
        command.extend([f'--{key}', json.dumps(value) if isinstance(value, list) else str(value)])
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(ROOT) + os.pathsep + environment.get('PYTHONPATH', '')
    process = subprocess.run(command, cwd=cli_dir, env=environment, capture_output=True,
                             text=True, encoding='utf-8', timeout=600)
    assert process.returncode == 0, process.stdout[-6000:] + process.stderr[-2000:]
    assert list(cli_dir.rglob('CheckML_report*.pdf')), process.stdout[-6000:]
    api_options = copy.deepcopy(common)
    task = api_options.pop('type', 'reg')
    api_X = X.drop(columns=names).to_numpy() if case == 'array_pfi' else X
    model = RobertModel(workdir=api_dir, names=None if case == 'array_pfi' else names,
                        checkml=True, problem_type=task, **api_options).fit(api_X, y)

    # CURATE: general/model-specific descriptor matrices and retained rows.
    for api_path in sorted((api_dir / 'CURATE').glob('*_CURATE*.csv')):
        cli_path = cli_dir / 'CURATE' / api_path.name.replace('_robert_train', 'train')
        _assert_frame(pd.read_csv(api_path), pd.read_csv(cli_path))
    api_curate = pd.read_csv(api_dir / 'CURATE/CURATE_options.csv').drop(columns='csv_name')
    cli_curate = pd.read_csv(cli_dir / 'CURATE/CURATE_options.csv').drop(columns='csv_name')
    _assert_frame(api_curate, cli_curate)

    # GENERATE: every screened model, hyperparameter result, descriptor selection and split.
    api_csvs = sorted(path.relative_to(api_dir) for path in (api_dir / 'GENERATE').rglob('*.csv'))
    cli_csvs = sorted(path.relative_to(cli_dir) for path in (cli_dir / 'GENERATE').rglob('*.csv'))
    assert api_csvs == cli_csvs
    for path in api_csvs:
        _assert_frame(pd.read_csv(api_dir / path), pd.read_csv(cli_dir / path))

    # VERIFY and PREDICT: actual diagnostics and internal OOF/test predictions.
    for module in ('VERIFY', 'PREDICT'):
        for path in (api_dir / module).glob('*_data.dat'):
            assert _summary(path) == _summary(cli_dir / module / path.name)
    for path in (api_dir / 'PREDICT').glob('*.csv'):
        _assert_frame(pd.read_csv(path), pd.read_csv(cli_dir / 'PREDICT' / path.name))

    # CheckML: both native reports were already rendered above. Reconstruct the
    # Python result objects from the CLI diagnostics without rendering every PDF
    # a third time. All scores, warnings and raw numerical fields still agree.
    cli_json = json.loads((cli_dir / 'PREDICT/evaluation_results.json').read_text(encoding='utf-8'))
    with _chdir(cli_dir):
        cli_checkml = checkml_stage(**dict(copy.deepcopy(common), output_mode='scores'))
    assert _result_dict(model.checkml_results_) == _result_dict(cli_checkml.results)
    # Also compare the public JSON artifacts: serialization must preserve all
    # scores, subscores, CV/Test diagnostics, warnings and unrounded metrics.
    api_json = json.loads((api_dir / 'PREDICT/evaluation_results.json').read_text(encoding='utf-8'))
    assert api_json == cli_json
    assert api_json['models'] == {
        model_name or 'best': {variant: result.to_dict() for variant, result in variants.items()}
        for model_name, variants in model.checkml_results_.items()}
    if case == 'numeric_pfi':
        for result in api_json['models']['best'].values():
            assert result['score_available'] is True
            assert result['score_interpolation'] is not None
            assert result['score_boundary'] is not None
    import fitz
    for folder in (api_dir, cli_dir):
        for path in folder.rglob('CheckML_report*.pdf'):
            with fitz.open(path) as document:
                assert len(document) > 0 and 'Interpolation' in document[0].get_text()

    # Public API prediction must match ROBERT's external CV-ensemble output,
    # including ordinal-category subsets and training-fitted missing-value handling.
    external.to_csv(cli_dir / 'external.csv', index=False)
    with _chdir(cli_dir):
        predict(csv_test='external.csv', **dict(copy.deepcopy(common), output_mode='scores'))
    variant = 'PFI'
    prediction_path = cli_dir / 'PREDICT/csv_test' / f'external_{model.model_data_["model"]}_{variant}.csv'
    expected = pd.read_csv(prediction_path).set_index(names).reindex(external[names])
    api_external = external.drop(columns=names).to_numpy() if case == 'array_pfi' else external
    actual, sd = model.predict(api_external, return_std=True)
    if task == 'reg':
        np.testing.assert_allclose(actual, expected.response_pred, rtol=1e-10, atol=1e-10)
    else:
        np.testing.assert_array_equal(actual, expected.response_pred)
    np.testing.assert_allclose(sd, expected.response_pred_sd, rtol=1e-10, atol=1e-10)
    full_refit = model.predict(api_external, prediction_mode='full_refit')
    direct = model.estimator_.predict(model.preprocessor_.transform(external))
    if task == 'clas' and model._class_mapping_:
        direct = np.asarray([model._class_mapping_[int(code)] for code in direct])
    np.testing.assert_array_equal(full_refit, direct)
