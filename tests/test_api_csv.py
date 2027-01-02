"""CSV entry points preserve roles and expose the existing CheckML evaluation."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from robert.api import RobertModel, RobertRun, _csv_table, robert
from robert._internal.checkml_results import CheckMLResults


@pytest.fixture
def csv_run(tmp_path, monkeypatch):
    api = importlib.import_module('robert.api')
    training = pd.DataFrame({'Label': ['001', 'NA', '003'], 'x': [1., 2., 3.], 'target': [2., 4., 6.]})
    source = tmp_path / 'training.csv'
    training.to_csv(source, index=False)
    requests = []
    no_pfi = CheckMLResults(model='MVL', score_interpolation=7.)
    pfi = CheckMLResults(model='MVL', score_interpolation=8.)
    results = {'MVL': {'No PFI': no_pfi, 'PFI': pfi}}

    def discover(**request):
        requests.append(request)
        return dict(encoder=SimpleNamespace(feature_names_in_=['x']),
                    checkml_results=results, retained_models={})

    def retain(self, workdir, encoder, retained):
        self.filter_mode_ = self.filter_mode
        self.problem_type_ = 'reg'
        self.model_data_ = {'model': 'MVL'}
        self.y_col_ = 'target'
        self.preprocessor_ = SimpleNamespace(transform=lambda frame: frame[['x']].to_numpy())
        self.estimator_ = LinearRegression().fit(training[['x']].to_numpy(), training.target)
        self._cv_models_ = [self.estimator_]

    monkeypatch.setattr(api, '_run_discovery', discover)
    monkeypatch.setattr(RobertModel, '_retain_fitted_model', retain)
    monkeypatch.setattr(RobertModel, '_fit_cv_models', lambda self: None)
    return SimpleNamespace(source=source, requests=requests, results=results, root=tmp_path)


def test_one_csv_call_routes_options_and_builds_the_checkml_object(csv_run):
    from checkml import checkml
    original = csv_run.source.read_bytes()
    run = robert(csv_name=csv_run.source, names='Label', y='target', model='MVL',
                 workdir=csv_run.root/'run', seed=17)
    assert isinstance(run, RobertRun)
    assert isinstance(run.checkml_, checkml)
    assert run.checkml_.model_results is run.checkml_results_ is csv_run.results
    assert run.checkml_.score_interpolation == 8.
    assert run.checkml_.variant == 'PFI'
    assert run.n_features_in_ == 1
    assert run.feature_names_in_.tolist() == ['x']
    request = csv_run.requests[0]
    assert request['options']['model'] == ['MVL']
    assert request['options']['seed'] == 17
    assert request['target'] == 'target' and request['names'] == 'Label'
    assert request['train_path'] == csv_run.source
    assert request['checkml'] is True
    assert csv_run.source.read_bytes() == original


def test_csv_test_predictions_keep_file_order_without_retraining(csv_run):
    run = robert(csv_name=csv_run.source, names='Label', y='target', workdir=csv_run.root/'run')
    new = csv_run.root/'new.csv'
    new.write_text('NewID,x\n001,8\nNA,2\n001,8\n', encoding='utf-8')
    original = new.read_bytes()
    assert run.predict(csv_test=new, names='NewID').tolist() == pytest.approx([16., 4., 16.])
    assert len(csv_run.requests) == 1
    assert new.read_bytes() == original
    with pytest.raises(TypeError):
        run.predict(csv_name=new)
    with pytest.raises(TypeError, match='CSV filesystem path'):
        run.predict(csv_test=np.ones((3, 1)))


def test_initial_csv_test_is_forwarded_to_predict_without_overwriting_input(csv_run):
    new = csv_run.root/'new.csv'
    new.write_text('Label,x\n001,8\nNA,2\n', encoding='utf-8')
    original = new.read_bytes()
    run = robert(csv_name=csv_run.source, csv_test=new, names='Label', y='target', workdir=csv_run.root/'run')
    request = csv_run.requests[0]
    copied = Path(request['options']['csv_test'])
    assert copied.is_file() and copied == new
    assert _csv_table(copied, names='Label')[1].Label.tolist() == ['001', 'NA']
    assert new.read_bytes() == original
    assert run.csv_test_ == new.resolve()


@pytest.mark.parametrize('content,options,match', [
    ('Label,x,target\ns,1,2\n', {'names': 'Missing', 'y': 'target'}, 'names column'),
    ('Label,x,target\ns,1,2\n', {'names': 'Label', 'y': 'Missing'}, 'y column'),
    ('Label,x,target\ns,1,2\n', {'names': 'Label', 'y': 'Label'}, 'cannot also'),
    ('Label,x,X,target\ns,1,2,3\n', {'names': 'Label', 'y': 'target'}, 'unique'),
])
def test_invalid_csv_roles_fail_before_discovery(csv_run, content, options, match):
    csv_run.source.write_text(content, encoding='utf-8')
    with pytest.raises(ValueError, match=match):
        robert(csv_name=csv_run.source, workdir=csv_run.root/'invalid', **options)
    assert csv_run.requests == []
    assert not (csv_run.root/'invalid').exists()


def test_cli_import_does_not_replace_the_callable_python_entry_point(csv_run):
    importlib.import_module('robert.robert')
    from robert import robert as entry_point
    assert callable(entry_point)
    run = entry_point(csv_name=csv_run.source, names='Label', y='target', workdir=csv_run.root/'run')
    assert run.is_fitted_


def test_csv_call_accepts_the_cli_task_option(csv_run):
    robert(csv_name=csv_run.source, names='Label', y='target', type='clas', workdir=csv_run.root/'run')
    assert csv_run.requests[0]['options']['type'] == 'clas'


def test_csv_without_identifier_uses_a_private_copy(csv_run):
    csv_run.source.write_text('x,target\n1,2\n2,4\n3,6\n', encoding='utf-8')
    original = csv_run.source.read_bytes()
    robert(csv_name=csv_run.source, y='target', workdir=csv_run.root/'run')
    request = csv_run.requests[0]
    assert request['train_path'] != csv_run.source
    copied = pd.read_csv(request['train_path'])
    assert request['names'] in copied
    assert len(copied) == 3
    assert csv_run.source.read_bytes() == original


def test_checkml_from_results_selects_matching_model_and_filter_without_writing(tmp_path, monkeypatch):
    from checkml import checkml
    monkeypatch.chdir(tmp_path)
    values = {'RF': {'No PFI': CheckMLResults(model='RF', score_interpolation=3.)},
              'MVL': {'No PFI': CheckMLResults(model='MVL', score_interpolation=6.),
                      'PFI': CheckMLResults(model='MVL', score_interpolation=7.)}}
    instance = checkml.from_results(values, model_name='MVL', variant='PFI', workdir=tmp_path)
    assert isinstance(instance, checkml)
    assert instance.score_interpolation == 7.
    assert instance.results is values['MVL']
    assert instance.model_results is values
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match='No CheckML results match'):
        checkml.from_results(values, model_name='Missing')


def test_semicolon_csv_uses_the_cli_reader_and_preserves_identifiers(tmp_path):
    path = tmp_path/'spreadsheet.csv'
    path.write_text('Label;x;target\n001;1,5;3,0\nNA;2,5;5,0\n', encoding='utf-8')
    _, frame = _csv_table(path, names='Label', target='target')
    assert frame.Label.tolist() == ['001', 'NA']
    assert frame.x.tolist() == [1.5, 2.5]
    assert frame.target.tolist() == [3., 5.]
