"""Scores mode retains validation while avoiding figures and native PDF imports."""
import builtins
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from checkml import checkml
from robert import RobertModel


def comparable(result):
    result = result.to_dict()
    result.pop('pdf')
    result['raw'].pop('explanations_assessed', None)
    result['raw'].pop('diagnostics_unavailable', None)
    return result


@pytest.mark.parametrize('classes', [None, 2, 3])
def test_scores_and_full_evaluations_match(tmp_path, monkeypatch, classes):
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(45, 3)), columns=list('abc'))
    y = X.a + X.b**2
    if classes:
        y = pd.qcut(y, classes, labels=False)
    source = tmp_path / 'input.csv'
    X.assign(target=y, Name=[f'row-{i:03}' for i in range(len(X))]).to_csv(source, index=False)
    estimator = (LogisticRegression(random_state=17, max_iter=1000) if classes else
                 RandomForestRegressor(n_estimators=20, random_state=17, n_jobs=1))
    options = dict(csv_name=str(source), y='target', names='Name', type='clas' if classes else 'reg',
                   model_obj=estimator, auto_type=False, kfold=3, repeat_kfolds=2, seed=17)
    full_dir = tmp_path / 'full'
    full_dir.mkdir()
    monkeypatch.chdir(full_dir)
    full = checkml(**options)
    assert list(full_dir.glob('CheckML_report*.pdf'))
    expected = {p.name: p.read_bytes() for p in (full_dir / 'PREDICT').glob('*.csv')}
    scores_dir = tmp_path / 'scores'
    scores_dir.mkdir()
    monkeypatch.chdir(scores_dir)
    original_import = builtins.__import__
    def no_pdf(name, *args, **kwargs):
        if name.startswith('weasyprint'):
            pytest.fail('Scores mode must not import native PDF dependencies')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_pdf)
    from matplotlib.figure import Figure
    def no_render(*args, **kwargs):
        pytest.fail('Scores mode must not render figures')
    monkeypatch.setattr(Figure, 'savefig', no_render)
    scores = checkml(**options, output_mode='scores')
    assert comparable(scores.results['No PFI']) == comparable(full.results['No PFI'])
    assert {p.name: p.read_bytes() for p in (scores_dir / 'PREDICT').glob('*.csv')} == expected
    assert not list(scores_dir.rglob('*.png'))
    assert not list(scores_dir.glob('CheckML_report*.pdf'))
    structured = json.loads((scores_dir / 'PREDICT/evaluation_results.json').read_text())
    assert structured['models']['best']['No PFI']['pdf'] is None
    assert scores.results['No PFI'].raw['explanations_assessed'] is True


def test_api_scores_mode_and_explicit_explanation_skip(tmp_path):
    X = pd.DataFrame({'a': np.arange(30.), 'b': np.sin(np.arange(30.))})
    y = 2*X.a + X.b
    model = RobertModel(checkml=False, workdir=tmp_path, model=['MVL'], output_mode='scores', explanations=False,
                        filter_mode='no_pfi', pfi_filter=False, kfold=3, repeat_kfolds=2,
                        ml_workers=2, seed=17).fit(X, y)
    results = next(iter(model.evaluation_results_.values()))['No PFI']
    assert results.pdf is None
    assert results.raw['explanations_assessed'] is False
    assert results.raw['diagnostics_unavailable'] == ['SHAP/PFI feature relevance']
    np.testing.assert_allclose(model.predict(X), y, atol=1e-10)
    assert not list(tmp_path.rglob('*.png'))
    assert (tmp_path / 'PREDICT/evaluation_results.json').is_file()


@pytest.mark.parametrize('classes', [None, 3])
def test_complete_model_screen_matches_serial_and_repeated_parallel(tmp_path, classes):
    rng = np.random.default_rng(815)
    X = pd.DataFrame(rng.normal(size=(45, 4)), columns=list('abcd'))
    y = X.a + X.b**2
    if classes:
        y = pd.qcut(y, classes, labels=False)
    snapshots = []
    scores = []
    for index, workers in enumerate((1, 2, 2)):
        directory = tmp_path / str(index)
        model = RobertModel(checkml=False, problem_type='clas' if classes else 'reg', workdir=directory,
                            model=['RF', 'LOGISTIC' if classes else 'MVL'], all_models=True,
                            output_mode='scores', explanations=False, ml_workers=workers,
                            init_points=1, n_iter=0, kfold=3, repeat_kfolds=2,
                            pfi_epochs=2, seed=17).fit(X, y)
        snapshots.append({str(path.relative_to(directory)): path.read_bytes()
                          for folder in ('GENERATE', 'PREDICT')
                          for path in (directory / folder).rglob('*.csv')})
        scores.append({key: {variant: comparable(result) for variant, result in variants.items()}
                       for key, variants in model.evaluation_results_.items()})
    assert snapshots[0] == snapshots[1] == snapshots[2]
    assert scores[0] == scores[1] == scores[2]


@pytest.mark.parametrize('options', [dict(output_mode='fast'), dict(explanations='False'),
                                    dict(explanations=False), dict(output_mode='scores', checkml=True)])
def test_invalid_mode_options_fail_before_fitting(options):
    with pytest.raises((TypeError, ValueError)):
        RobertModel(**options)
