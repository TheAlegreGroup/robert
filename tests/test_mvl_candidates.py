"""Keep internal screening alternatives; cap only the published PDFs."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from robert._internal.argument_parser import set_options
from robert.curate import curate
from robert.generate import generate
from robert.predict import predict
from checkml.report import report
from robert.verify import verify
from robert import _screen_controls as controls
from robert import _mvl_candidates as candidates
from robert.utils import prepare_sets
from robert._internal._errors import RobertError


def input_frame():
    rng = np.random.default_rng(61)
    frame = pd.DataFrame(rng.normal(size=(60, 4)), columns=['zeta', 'alpha', 'beta', 'gamma'])
    return frame.assign(target=3*frame.zeta + rng.normal(0, .1, len(frame)),
                        Name=[f'p{i:03}' for i in range(len(frame))],
                        Set=['Training']*48 + ['Test']*12)


def options(**kwargs):
    return dict(csv_name='input.csv', y='target', names='Name', model=['MVL'],
                auto_type=False, kfold=5, repeat_kfolds=10, seed=17, pfi_epochs=2,
                output_mode='scores', explanations=False, ml_workers=1, **kwargs)


def owner(tmp_path, **kwargs):
    settings=dict(csv_name=str(tmp_path/'input_CURATE_MVL.csv'), y='target', names='Name',
                  ignore=['Name','Set'], destination=tmp_path, type='reg', split='even', ml_workers=1)
    settings.update(kwargs)
    obj=SimpleNamespace(args=set_options(settings))
    obj.args.log=SimpleNamespace(write=lambda text:None)
    for variant in ('No_PFI','PFI'):
        (tmp_path/f'Raw_data/{variant}').mkdir(parents=True,exist_ok=True)
    return obj


def test_real_workflow_retains_mvl_alternatives_without_holdout_selection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame=input_frame()
    frame.to_csv('input.csv',index=False)
    curate(**options())
    assert Path('CURATE/screening_pool.csv').is_file()
    settings=options()
    settings['csv_name']='CURATE/input_CURATE.csv'
    generate(**settings)
    before={path.relative_to('GENERATE').as_posix():path.read_bytes()
            for path in Path('GENERATE/Raw_data').rglob('*.json')}
    verify(output_mode='scores',explanations=False)
    predict(output_mode='scores',explanations=False)
    assessed=report(output_mode='scores',explanations=False)
    assert 'MVL' in assessed.results
    assert set(assessed.results['MVL'])=={'No PFI','PFI'}
    manifest=json.loads(Path('GENERATE/Raw_data/No_PFI/MVL_candidates.json').read_text())
    assert {row['role'] for row in manifest['candidates']}=={'cv_best','full','simple','pfi'}
    assert all(result.pdf is None for variants in assessed.results.values() for result in variants.values())
    native={str(path):path.read_bytes() for variant in ('No_PFI','PFI')
            for path in Path('GENERATE/Raw_data',variant).glob('*.csv')}
    # Disabling extra controls must not change native CV recommendations.
    generate(**dict(settings, screening_controls=False, mvl_candidates=False))
    assert all(Path(path).read_bytes()==content for path,content in native.items())
    for variant in ('No_PFI','PFI'):
        params=[p for p in Path(f'GENERATE/Raw_data/{variant}').glob('*.csv') if not p.stem.endswith('_db')]
        assert len(params)==1
        db=pd.read_csv(params[0].with_name(params[0].stem+'_db.csv'))
        assert db.set_index('Name').Set.to_dict()==frame.set_index('Name').Set.to_dict()
    poisoned=frame.copy()
    poisoned.loc[poisoned.Set.eq('Test'),['zeta','alpha','beta','gamma','target']]*=-10000
    poisoned.to_csv('input.csv',index=False)
    curate(**options())
    generate(**settings)
    after={path.relative_to('GENERATE').as_posix():path.read_bytes()
           for path in Path('GENERATE/Raw_data').rglob('*.json')}
    assert before==after


def test_full_reports_publish_two_variants_with_matching_predictions(tmp_path,monkeypatch):
    import pymupdf
    monkeypatch.chdir(tmp_path)
    input_frame().to_csv('input.csv',index=False)
    generate(**options())
    verify(output_mode='full')
    predict(output_mode='full')
    # A previous extra PDF must be replaced or removed by a fresh collection.
    Path('CheckML_report_MVL-full_No_PFI.pdf').write_bytes(b'old extra report')
    result=report()
    assert 'MVL' in result.results
    archived=list(Path('REPORT_models').glob('*.pdf'))
    assert len(archived)==2
    assert len(list(Path('.').glob('CheckML_report_*.pdf')))==1
    assert sorted('No_PFI' if path.stem.endswith('_No_PFI') else 'PFI' for path in archived)==['No_PFI','PFI']
    for path in archived:
        with pymupdf.open(path) as pdf:
            assert 'Interpolation' in pdf[0].get_text()
        prediction=path.stem.removeprefix('CheckML_report_')+'.csv'
        assert (Path('PREDICT')/prediction).is_file()
    published={path.name for path in archived}
    assert sum(result.pdf is not None for variants in result.results.values() for result in variants.values())==2
    assert all(result.pdf is None or Path(result.pdf).name in published
               for variants in result.results.values() for result in variants.values())
    assert all(result.pdf is None or Path(result.pdf).is_file()
               for variants in result.results.values() for result in variants.values())
    assert Path('PREDICT/MVL_No_PFI.csv').is_file()
    assert Path('PREDICT/MVL_PFI.csv').is_file()


@pytest.mark.parametrize('bad', ['labels','membership','descriptors'])
def test_pool_alignment_rejects_stale_development_data(tmp_path,bad):
    frame=input_frame()
    obj=owner(tmp_path,csv_name='input.csv')
    controls.save_pool(obj,frame)
    obj.args.csv_name=str(tmp_path/'input_CURATE_MVL.csv')
    X=frame.drop(columns=['target','Name','Set'])
    data=prepare_sets(obj,frame,X,frame.target,None,'Name',None,None,None,BO_opt=True)
    other=frame.copy()
    if bad=='labels':other.loc[0,'target']+=10
    elif bad=='membership':other.loc[0,'Set']='Test'
    else:other.loc[0,'alpha']+=10
    other.to_csv(tmp_path/controls.POOL,index=False)
    with pytest.raises(RobertError):
        controls.pool(obj,frame,data)


def test_pool_scaling_uses_only_training_rows_and_aligns_identifiers(tmp_path):
    frame=input_frame()
    obj=owner(tmp_path,csv_name='input.csv')
    controls.save_pool(obj,frame)
    obj.args.csv_name=str(tmp_path/'input_CURATE_MVL.csv')
    native=frame.sort_values('target').reset_index(drop=True)
    X=native[['zeta']]
    data=prepare_sets(obj,native,X,native.target,None,'Name',None,None,None,BO_opt=True)
    _,expanded=controls.pool(obj,native,data)
    np.testing.assert_allclose(expanded['X_train_scaled'].mean(),0,atol=1e-12)
    pd.testing.assert_series_equal(expanded['y_train'],data['y_train'])
    assert expanded['test_points']==data['test_points']
    poisoned=frame.copy()
    poisoned.loc[poisoned.Set.eq('Test'),['target','alpha','beta','gamma','zeta']]*=100000
    poisoned.to_csv(tmp_path/controls.POOL,index=False)
    _,updated=controls.pool(obj,native,data)
    pd.testing.assert_frame_equal(expanded['X_train_scaled'],updated['X_train_scaled'])


def test_simple_nn_retained_without_replacing_native_cv_winner(tmp_path,monkeypatch):
    obj=owner(tmp_path)
    base=dict(model='NN',type='reg',error_type='rmse',X_descriptors=[f'a{i}' for i in range(11)],
              params=dict(hidden_layer_1=9,hidden_layer_2=10),combined_rmse=1.977)
    original=copy.deepcopy(base)
    retained=[]
    monkeypatch.setattr(controls,'evaluate',lambda obj,model,data:dict(model,combined_rmse=2.1))
    monkeypatch.setattr(candidates,'retain',lambda *args:retained.append(args))
    data={}
    selected,frame,selected_data=controls.pfi(obj,base,None,data)
    assert selected is base and selected_data is data and frame is None
    assert base==original
    assert len(retained)==1
    proposal=retained[0][1]
    assert proposal['params']['hidden_layer_1']==10
    assert proposal['params']['hidden_layer_2']==0
    assert proposal['combined_rmse']==2.1
    assert retained[0][-2:]==('PFI','simple-nn')


def test_pdf_limit_groups_internal_candidates_by_algorithm_and_variant():
    obj=report.__new__(report)
    obj.all_models_clas=False
    obj.model_scores={
        'No PFI':{'MVL':(7.,4.,.2,.3),'MVL-full':(8.,5.,.2,.3),
                  'MVL-cv-best':(9.,1.,.1,.2),'RF':(6.,4.,.2,.3)},
        'PFI':{'MVL':(7.,4.,.2,.3),'MVL-pfi':(8.5,5.,.2,.3),
               'NN':(7.,4.,.2,.3),'NN-simple-nn':(8.,5.,.2,.3)},
    }
    entries=[dict(name=name,family=family) for name,family in
             [('MVL-full','MVL'),('MVL-cv-best','MVL'),('MVL-pfi','MVL'),('NN-simple-nn','NN')]]
    choices=candidates.pdf_choices(obj,entries)
    assert choices=={('MVL','No PFI'):'MVL-full',('RF','No PFI'):'RF',
                     ('MVL','PFI'):'MVL-pfi',('NN','PFI'):'NN-simple-nn'}
    assert len(obj.model_scores['No PFI'])==4  # Internal candidates were preserved.


@pytest.mark.parametrize('columns', [['a', 'b'], ['c'], []])
def test_assessment_rejects_controls_without_strict_native_reduction(tmp_path, monkeypatch, columns):
    monkeypatch.chdir(tmp_path)
    root = Path('GENERATE')
    model = dict(model='RF', type='reg', error_type='rmse', params={},
                 X_descriptors=['a', 'b'], combined_rmse=1.)
    for variant, support in [('No_PFI', ['a', 'b']), ('PFI', ['a'])]:
        folder = root / 'All_models' / variant / 'RF'
        folder.mkdir(parents=True)
        pd.DataFrame([dict(model, X_descriptors=json.dumps(support), params='{}')]).to_csv(
            folder / 'RF.csv', index=False)
    path = root / candidates.CONTROLS
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(protocol='model_controls_v1', candidates=[dict(
        name='RF-compact-rf', role='compact-rf', variant='PFI',
        model=dict(model, X_descriptors=columns), database='unused.csv')])))
    settings = set_options(dict(all_models=True, params_dir='GENERATE/Best_model'))
    obj = SimpleNamespace(args=settings)
    monkeypatch.setattr(candidates, '_run', lambda *args: pytest.fail('Invalid PFI control assessed'))
    assert candidates.assess(obj) == []


def test_control_evaluation_never_copies_or_predicts_held_out_values(tmp_path,monkeypatch):
    from robert import utils
    class HeldOut:
        def __deepcopy__(self,memo):raise AssertionError('Held-out values copied')
    frame=pd.DataFrame({'a':[1.,2.,3.]})
    data=dict(X_train=frame,X_train_scaled=frame,y_train=pd.Series([1.,2.,3.]),
              X_test=HeldOut(),X_test_scaled=HeldOut(),y_test=HeldOut(),y_external=HeldOut())
    def evaluate(obj,model,training):
        assert training['X_test_scaled'].empty and training['y_test'].empty
        assert not any('external' in key for key in training)
        return model
    monkeypatch.setattr(utils,'BO_metrics',evaluate)
    assert controls.evaluate(owner(tmp_path),{'model':'NN'},data)=={'model':'NN'}


@pytest.mark.parametrize('disabled', ['screening_controls','nn_control'])
def test_disabled_nn_controls_add_no_fits(tmp_path,monkeypatch,disabled):
    obj=owner(tmp_path,**{disabled:False})
    monkeypatch.setattr(controls,'evaluate',lambda *a:pytest.fail('Disabled control evaluated'))
    model=dict(model='NN',type='reg',error_type='rmse',X_descriptors=['a'],params={})
    assert controls.pfi(obj,model,None,{})==(model,None,{})


def test_pool_export_has_a_width_budget(tmp_path):
    obj=owner(tmp_path,csv_name='input.csv')
    frame=pd.DataFrame(np.ones((10,controls.MAX_POOL+1)),columns=[f'x{i}' for i in range(controls.MAX_POOL+1)])
    frame=frame.assign(target=np.arange(10),Name=[str(i) for i in range(10)],Set='Training')
    controls.save_pool(obj,frame)
    assert not (tmp_path/controls.POOL).exists()
