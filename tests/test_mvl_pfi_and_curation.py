"""MVL-only options preserve holdouts and other model families' feature pools."""

import ast
import json

import numpy as np
import pandas as pd
import pytest

from robert.curate import curate
from robert.generate import generate


def test_light_curation_preserves_mvl_pool_without_changing_rf(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(16)
    X = pd.DataFrame(rng.normal(size=(45, 15)), columns=[f'x{i:02}' for i in range(15)])
    X.assign(target=3*X.x00 - X.x01 + rng.normal(0, .1, 45),
             Name=[f'p{i:03}' for i in range(45)]).to_csv('input.csv', index=False)
    frames = {}
    for mode in ('standard', 'light'):
        destination = tmp_path / mode
        curate(csv_name='input.csv', y='target', names='Name', model=['MVL', 'RF'],
               corr_filter_x=False, mvl_curation=mode, kfold=3, repeat_kfolds=1,
               output_mode='scores', ml_workers=1, destination=destination)
        frames[mode] = {model: pd.read_csv(destination / f'input_CURATE_{model}.csv')
                        for model in ('MVL', 'RF')}
    pd.testing.assert_frame_equal(frames['standard']['RF'], frames['light']['RF'])
    assert len(frames['light']['MVL'].columns) - 3 == 15
    assert len(frames['standard']['MVL'].columns) - 3 <= 12
    pd.testing.assert_series_equal(frames['standard']['MVL'].set_index('Name').Set.sort_index(),
                                   frames['light']['MVL'].set_index('Name').Set.sort_index())


@pytest.mark.parametrize('mode,cap,count', [('validate', 0, 3), ('legacy', 0, 2), ('validate', 1, 1)])
def test_pfi_uses_validation_unless_a_cap_is_requested(tmp_path, monkeypatch, mode, cap, count):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(52)
    X = pd.DataFrame(rng.normal(size=(90, 3)), columns=list('abc'))
    frame = X.assign(target=3*X.a - 2*X.b + X.c + rng.normal(0, .01, 90),
        Name=[f'p{i:03}' for i in range(90)],
        Set=['Training']*72 + ['Test']*18)
    frame.to_csv('input.csv', index=False)
    generate(csv_name='input.csv', y='target', names='Name', model=['MVL'],
             mvl_search=False, mvl_pfi_mode=mode, pfi_max=cap, pfi_epochs=2,
             kfold=3, repeat_kfolds=1, output_mode='scores', ml_workers=1)
    selected = ast.literal_eval(pd.read_csv('GENERATE/Raw_data/PFI/MVL_PFI.csv').iloc[0].X_descriptors)
    assert len(selected) == count
    audit = json.loads((tmp_path / 'GENERATE/Raw_data/PFI/MVL_pfi_selection.json').read_text())
    assert audit['base_loss'] < audit['proposed_loss']
    assert set(audit['selected_columns']) == set(selected)
    db = pd.read_csv('GENERATE/Raw_data/PFI/MVL_PFI_db.csv')
    assert db.Set.value_counts().to_dict() == {'Training': 72, 'Test': 18}
    frame.loc[frame.Set.eq('Test'), ['a', 'b', 'c', 'target']] *= -10000
    frame.to_csv('input.csv', index=False)
    generate(csv_name='input.csv', y='target', names='Name', model=['MVL'],
             mvl_search=False, mvl_pfi_mode=mode, pfi_max=cap, pfi_epochs=2,
             kfold=3, repeat_kfolds=1, output_mode='scores', ml_workers=1)
    assert json.loads((tmp_path / 'GENERATE/Raw_data/PFI/MVL_pfi_selection.json').read_text()) == audit
