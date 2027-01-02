"""NN's production objective must reproduce the measured W090 experiment."""
import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import matthews_corrcoef, mean_squared_error


@pytest.mark.parametrize('kind,classes', [('reg',0),('clas',2),('clas',3)])
def test_nn_default_matches_reference_without_extra_fits_or_test_predictions(monkeypatch,kind,classes):
    import robert.utils as u
    from robert._internal.argument_parser import set_options
    from robert._internal._nn_objective import NN_WEIGHTS
    rng=np.random.default_rng(16)
    X=pd.DataFrame(rng.normal(size=(30,3)),columns=['a','b','c'])
    y=pd.Series(X.a*3-X.b+rng.normal(size=30)*.3)
    if classes:y=pd.Series(pd.qcut(y,classes,labels=False))
    owner=SimpleNamespace(args=set_options(dict(type=kind,seed=0,ml_workers=1)))
    params=u.model_adjust_params(owner,'NN',dict(hidden_layer_1=3,hidden_layer_2=0,max_iter=200,alpha=.01))
    model=dict(type=kind,model='NN',seed=0,kfold=5,repeat_kfolds=2,
               error_type='rmse' if kind=='reg' else 'mcc',params=params)
    data=dict(X_train_scaled=X,X_train=X,y_train=y,X_test_scaled=X.iloc[:3]+100,
              y_test=y.iloc[:3],X_descriptors=list(X),names_train=[str(i) for i in range(len(X))])
    cls=type(u.load_model(owner,'NN',**params));fit,predict=cls.fit,cls.predict
    counts=dict(fits=0,test_predictions=0)
    def fitted(self,X,y,**kwargs):
        counts['fits']+=1
        return fit(self,X,y,**kwargs)
    def predicted(self,X):
        if len(X) and np.asarray(X).max()>90:counts['test_predictions']+=1
        return predict(self,X)
    monkeypatch.setattr(cls,'fit',fitted);monkeypatch.setattr(cls,'predict',predicted)
    production=copy.deepcopy(data)
    actual=u.load_n_predict(owner,model,production,BO_opt=True)
    oof=np.asarray(production['y_pred_train_all'])
    assert oof.shape==(len(y),2)
    if kind=='reg':
        repeats=np.array([np.sqrt(mean_squared_error(y,column)) for column in oof.T])
        relative_sd=np.std(repeats,ddof=1)/np.mean(repeats)
        spread=4*np.mean(np.std(oof,axis=1))/np.ptp(y)
        consistency=(np.exp(-relative_sd/.25)+np.exp(-spread/.5))/2
        cv=np.sqrt(mean_squared_error(np.repeat(y,oof.shape[1]),oof.ravel()))
        expected=-.6*cv-.2*production['rmse_up_bottom']-.04*np.ptp(y)*(1-consistency)
    else:
        repeats=np.array([matthews_corrcoef(y,column) for column in oof.T])
        labels=np.unique(oof)
        votes=np.array([labels[np.argmax([(row==label).sum() for label in labels])] for row in oof])
        disagreement=np.mean(oof!=votes[:,None],axis=1)
        macro=np.mean([disagreement[np.asarray(y)==label].mean() for label in np.unique(y)])
        consistency=(np.exp(-np.std(repeats)/.15)+np.exp(-macro/.25))/2
        cv=matthews_corrcoef(np.repeat(y,oof.shape[1]),oof.ravel())
        expected=.6*cv+.2*production['mcc_leverage']+.2*(2*consistency-1)
    assert NN_WEIGHTS==(.6,.2,0.,.2)
    assert actual==pytest.approx(expected,rel=1e-12,abs=1e-12)
    assert counts['fits']==(15 if kind=='reg' else 11)
    assert counts['test_predictions']==0
    perturbed=copy.deepcopy(data);perturbed['X_test_scaled']+=1000;perturbed['y_test']+=1000
    assert u.load_n_predict(owner,model,perturbed,BO_opt=True)==actual
    assert counts['fits']==2*(15 if kind=='reg' else 11)
    assert counts['test_predictions']==0


def test_nn_objective_scope_and_unavailable_leverage():
    from robert._internal._nn_objective import enabled,target,legacy_objective
    assert enabled(dict(model='NN',type='reg',error_type='rmse'))
    assert not enabled(dict(model='RF',type='reg',error_type='rmse'))
    assert not enabled(dict(model='NN',type='reg',error_type='mae'))
    with legacy_objective():assert not enabled(dict(model='NN',type='clas',error_type='mcc'))
    assert enabled(dict(model='NN',type='clas',error_type='mcc'))
    assert target(dict(type='clas'),dict(y_train=[0,1],y_pred_train_all=[[0,0],[1,1]],
        classification_validation=dict(status='unavailable'))) is None


@pytest.mark.parametrize('trial_score,selected',[(-1.9,True),(-2.2,False),(-2.,False)])
def test_single_layer_control_uses_only_training_data_and_cannot_worsen_objective(
        monkeypatch,tmp_path,trial_score,selected):
    import robert.utils as u
    from robert._internal._nn_objective import single_layer_control
    class HeldOut:
        def __deepcopy__(self,memo):raise AssertionError('Held-out values reached selection')
    owner=SimpleNamespace(args=SimpleNamespace(nn_control=True,seed=0,type='reg',
        destination=tmp_path,log=SimpleNamespace(write=lambda text:None)))
    frame=pd.DataFrame(dict(x=[1.,2.,3.]))
    data=dict(X_train_scaled=frame,y_train=pd.Series([1.,2.,3.]),
              X_test_scaled=HeldOut(),y_test=HeldOut(),X_external=HeldOut(),y_external=HeldOut())
    params=dict(hidden_layer_1=1,hidden_layer_2=3,max_iter=325,alpha=.1)
    calls=[]
    def evaluate(owner,model,training,BO_opt=False):
        assert BO_opt and len(training['X_test_scaled'])==len(training['y_test'])==0
        assert not any('external' in key for key in training)
        calls.append(model['params'])
        return trial_score
    monkeypatch.setattr(u,'load_n_predict',evaluate)
    model=dict(model='NN',type='reg',error_type='rmse',generation=dict(schema_version=1))
    chosen,target=single_layer_control(owner,model,data,params,-2.)
    assert len(calls)==1 and calls[0]['hidden_layer_2']==0
    assert target==max(-2.,trial_score)
    assert (chosen!=params)==selected
    import json
    record=json.loads((tmp_path/'Raw_data/No_PFI/NN_control.json').read_text())
    assert record['selected']==selected
    assert model['generation']['additional_control']['params']==record['candidate']
    assert model['generation']['additional_control']['selected']==selected


def test_single_layer_control_can_be_disabled_and_skips_an_identical_winner(monkeypatch,tmp_path):
    import robert.utils as u
    from robert._internal._nn_objective import single_layer_control
    owner=SimpleNamespace(args=SimpleNamespace(nn_control=False,seed=0,type='reg',destination=tmp_path))
    model=dict(model='NN',type='reg',error_type='rmse')
    params=dict(hidden_layer_1=5,hidden_layer_2=0,max_iter=350,alpha=.1)
    monkeypatch.setattr(u,'load_n_predict',lambda *a,**kw:pytest.fail('Unnecessary candidate fit'))
    assert single_layer_control(owner,model,{},params,-2.)==(params,-2.)
    owner.args.nn_control=True
    assert single_layer_control(owner,model,{},params,-2.)==(params,-2.)
