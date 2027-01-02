"""Failed commands preserve completed results; only successful runs replace them."""

import importlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from robert._internal._output import _publish, preserve_outputs, staged_output
from robert.curate import curate
from robert.generate import generate
from robert.predict import predict
from robert.verify import verify

ROOT = Path(__file__).resolve().parents[1]


def test_workflow_never_moves_or_deletes_python_package_source(tmp_path, monkeypatch):
    package = tmp_path / 'CHECKML'
    package.mkdir()
    marker = package / '__init__.py'
    marker.write_text('source must survive', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match='separate working directory'):
        with preserve_outputs():
            pytest.fail('A source package was accepted as an output directory')
    assert marker.read_text(encoding='utf-8') == 'source must survive'


def _training(root):
    rng = np.random.default_rng(16)
    frame = pd.DataFrame(rng.normal(size=(30, 2)), columns=['x', 'z'])
    frame['Name'] = [f'r{i:02}' for i in range(len(frame))]
    frame['target'] = 2*frame.x + frame.z
    path = root / 'train.csv'
    frame.to_csv(path, index=False)
    return path


@pytest.mark.parametrize('arguments', [
    ['--generate', '--csv_name', 'missing.csv', '--y', 'target', '--names', 'Name'],
    ['--curate', '--csv_name', 'train.csv', '--y', 'absent', '--names', 'Name'],
    ['--curate', '--csv_name', 'train.csv', '--y', 'target', '--categorical', 'invalid'],
    ['--predict', '--params_dir', 'absent'],
    ['--verify', '--params_dir', 'absent'],
    ['--predict', '--params_dir', 'GENERATE'],  # Existing folder without a model.
    ['--generate', '--csv_name', 'missing.csv', '--y', 'target', '--destination', 'custom'],
    ['--csv_name', 'missing.csv', '--y', 'target', '--names', 'Name'],
])
def test_actual_invalid_cli_keeps_previous_results(tmp_path, arguments):
    _training(tmp_path)
    previous = {}
    for folder in ('CURATE', 'GENERATE', 'VERIFY', 'PREDICT', 'CHECKML', 'custom'):
        path = tmp_path / folder / 'prior_results.txt'
        path.parent.mkdir()
        path.write_bytes(b'valuable prior results\x00\xff')
        previous[path] = path.read_bytes()
    pdf = tmp_path / 'CheckML_report_No_PFI.pdf'
    pdf.write_bytes(b'previous report')
    previous[pdf] = pdf.read_bytes()
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    result = subprocess.run([sys.executable, '-m', 'robert', *arguments], cwd=tmp_path,
                            capture_output=True, text=True, encoding='utf-8', env=env, timeout=60)
    assert result.returncode != 0, result.stdout + result.stderr
    assert 'AttributeError' not in result.stderr
    for path, content in previous.items():
        assert path.read_bytes() == content
    assert not list(tmp_path.glob('.ROBERT-*'))
    for module in ('CURATE', 'GENERATE', 'VERIFY', 'PREDICT'):
        assert not list(tmp_path.glob(f'.{module}-*'))


def test_successful_custom_destinations_publish_usable_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _training(tmp_path)
    options = dict(names='Name', y='target', auto_type=False, corr_filter_x=False,
                   rfecv_filter=False, model=['MVL'], kfold=3, repeat_kfolds=1,
                   pfi_filter=False, all_models=False)
    custom = tmp_path / 'curated data'
    custom.mkdir()
    (custom / 'old.txt').write_text('old')
    curate(csv_name=str(source), destination=custom, **options)
    assert not (custom / 'old.txt').exists()
    curated_path = Path(pd.read_csv(custom / 'CURATE_options.csv').csv_name.iloc[0])
    assert curated_path.is_file()
    assert '.CURATE-' not in str(curated_path)
    generate(csv_name=str(curated_path), destination='models', **options)
    assert (tmp_path / 'models/Best_model/No_PFI/MVL.csv').is_file()
    assert (tmp_path / 'models/input_encoder.joblib').is_file()
    assert not (tmp_path / 'GENERATE').exists()
    verify(params_dir='models/Best_model', destination='verification', **options)
    predict(params_dir='models/Best_model', destination='predictions', **options)
    assert (tmp_path / 'verification/VERIFY_tests_MVL_No_PFI.png').is_file()
    assert (tmp_path / 'predictions/MVL_No_PFI.csv').is_file()
    assert not (tmp_path / 'VERIFY').exists()
    assert not (tmp_path / 'PREDICT').exists()


def test_late_module_failure_preserves_previous_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _training(tmp_path)
    output = tmp_path / 'CURATE'
    output.mkdir()
    (output / 'prior.txt').write_bytes(b'old')
    module = importlib.import_module('robert.curate')
    def fail_after_outputs(*args):
        raise RuntimeError('plot failed after saving CSVs')
    monkeypatch.setattr(module, 'pearson_map', fail_after_outputs)
    with pytest.raises(RuntimeError, match='plot failed'):
        curate(csv_name=str(source), y='target', names='Name', corr_filter_x=False,
               rfecv_filter=False, auto_type=False)
    assert sorted(path.name for path in output.iterdir()) == ['prior.txt']
    assert (output / 'prior.txt').read_bytes() == b'old'
    assert not list(tmp_path.glob('.CURATE-*'))


def test_whole_workflow_rolls_back_downstream_failure(tmp_path):
    for name in ('GENERATE', 'CHECKML', 'PREDICT'):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'old.txt').write_bytes(name.encode())
    report = tmp_path / 'CheckML_report_No_PFI.pdf'
    report.write_bytes(b'old PDF')
    with pytest.raises(RuntimeError):
        with preserve_outputs(tmp_path):
            (tmp_path / 'GENERATE/old.txt').write_bytes(b'new')
            report.write_bytes(b'new PDF')
            (tmp_path / 'VERIFY').mkdir()
            raise RuntimeError('report rendering failed')
    assert report.read_bytes() == b'old PDF'
    assert (tmp_path / 'GENERATE/old.txt').read_bytes() == b'GENERATE'
    assert not (tmp_path / 'VERIFY').exists()


def test_failed_final_rename_restores_old_directory(tmp_path, monkeypatch):
    target, stage = tmp_path / 'GENERATE', tmp_path / '.GENERATE-new'
    target.mkdir()
    stage.mkdir()
    (target / 'old.txt').write_text('old')
    original = Path.rename
    def fail_new(source, destination):
        if source == stage:
            raise OSError('simulated publish failure')
        return original(source, destination)
    monkeypatch.setattr(Path, 'rename', fail_new)
    with pytest.raises(OSError, match='publish failure'):
        _publish(stage, target)
    assert (target / 'old.txt').read_text() == 'old'


@pytest.mark.parametrize('destination', ['.', '..'])
def test_destination_cannot_replace_working_directory(tmp_path, monkeypatch, destination):
    monkeypatch.chdir(tmp_path)
    source = _training(tmp_path)
    with pytest.raises(ValueError, match='dedicated output directory'):
        curate(csv_name=str(source), y='target', names='Name', destination=destination)
    assert source.is_file()


def test_cli_help_still_succeeds(tmp_path):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    result = subprocess.run([sys.executable, '-m', 'robert', '--help'], cwd=tmp_path,
                            capture_output=True, env=env, timeout=60)
    assert result.returncode == 0


def test_report_render_failure_leaves_previous_pdf_intact(tmp_path, monkeypatch):
    from checkml import report_utils
    monkeypatch.chdir(tmp_path)
    previous = tmp_path / 'CheckML_report.pdf'
    previous.write_bytes(b'old PDF')
    def fail(*args):
        assert previous.read_bytes() == b'old PDF'
        raise RuntimeError('native renderer failed')
    monkeypatch.setattr(report_utils, 'make_pdf', fail)
    with pytest.raises(RuntimeError, match='renderer failed'):
        report_utils.make_report('html', None)
    assert previous.read_bytes() == b'old PDF'


def test_report_publication_replaces_pdf_only_after_rendering(tmp_path, monkeypatch):
    from checkml import report_utils
    monkeypatch.chdir(tmp_path)
    previous = tmp_path / 'CheckML_report.pdf'
    previous.write_bytes(b'old PDF')
    def render(*args):
        assert previous.read_bytes() == b'old PDF'
        return b'completed new PDF'
    monkeypatch.setattr(report_utils, 'make_pdf', render)
    report_utils.make_report('html', None)
    assert previous.read_bytes() == b'completed new PDF'
    assert not list(tmp_path.glob('.ROBERT-report-*'))


def test_zero_exit_inside_module_is_a_failure_and_preserves_old_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / 'GENERATE'
    output.mkdir()
    (output / 'old.txt').write_text('old')
    class AbortedModule:
        @staged_output('generate')
        def __init__(self):
            raise SystemExit(0)
    with pytest.raises(RuntimeError, match='exited before completing'):
        AbortedModule()
    assert (output / 'old.txt').read_text() == 'old'


def test_destination_cannot_replace_its_input_model_directory(tmp_path):
    output = tmp_path / 'models'
    output.mkdir()
    (output / 'old.txt').write_text('old')
    with pytest.raises(ValueError, match='params_dir must be outside'):
        predict(params_dir=str(output / 'Best_model'), destination=output)
    assert (output / 'old.txt').read_text() == 'old'
