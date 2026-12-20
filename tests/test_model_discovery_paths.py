"""Parameter/database discovery depends on the filename suffix, never parents."""

from types import SimpleNamespace

import pandas as pd
import pytest

from robert import generate_utils


@pytest.mark.parametrize('variant', ['No_PFI', 'PFI'])
@pytest.mark.parametrize('parent', ['study_db', 'study'])
def test_best_staging_and_heatmap_under_db_parent(tmp_path, monkeypatch, variant, parent):
    root = tmp_path / parent / 'GENERATE'
    folder = root / 'Raw_data' / variant
    best = root / 'Best_model' / variant
    folder.mkdir(parents=True)
    best.mkdir(parents=True)
    suffix = '_PFI' if variant == 'PFI' else ''
    for model, error in [('RF', 2.), ('MVL', 1.)]:
        pd.DataFrame([{'model': model, 'error_type': 'rmse', 'combined_rmse': error}]).to_csv(
            folder / f'{model}{suffix}.csv', index=False)
        pd.DataFrame({'x': [1, 2], 'y': [3, 4]}).to_csv(
            folder / f'{model}{suffix}_db.csv', index=False)
    generate_utils.detect_best(folder)
    assert sorted(p.name for p in best.glob('*.csv')) == [f'MVL{suffix}.csv', f'MVL{suffix}_db.csv']
    generate_utils.stage_all_models(folder)
    for model in ['RF', 'MVL']:
        dest = root / 'All_models' / variant / model
        assert sorted(p.name for p in dest.glob('*.csv')) == [f'{model}{suffix}.csv', f'{model}{suffix}_db.csv']
    plotted = []
    monkeypatch.setattr(generate_utils, 'create_heatmap', lambda owner, df, *args: plotted.append(df))
    owner = SimpleNamespace(args=SimpleNamespace(destination=root, model=['RF', 'MVL'], error_type='rmse'))
    generate_utils.heatmap_workflow(owner, variant)
    assert plotted[0].to_dict('records') == [{'RF': 2., 'MVL': 1.}]
