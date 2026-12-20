"""Comparison orchestration and extraction, without running ML searches."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace

import pandas as pd
import pymupdf
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'compare_robert_versions.py'
spec = importlib.util.spec_from_file_location('compare_robert_versions', SCRIPT)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def make_run(folder):
    """Minimal readable reports and logs exercise the real file extractor."""
    reports = folder / 'REPORT_models'
    reports.mkdir(parents=True)
    models = ('RF', 'GB', 'NN', 'MVL')
    for model in models:
        params = folder / 'GENERATE/Raw_data/No_PFI' / f'{model}.csv'
        params.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([dict(model=model, type='reg')]).to_csv(params, index=False)
        for variant in ('No_PFI', 'PFI'):
            path = reports / f'CheckML_report_{model}_{variant}.pdf'
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((30, 30), 'Interpolation - Score 7.8\nBoundary robustness - Score 5.0')
                for _ in range(4): pdf.new_page()
                pdf.save(path)
    extra = reports / 'CheckML_report_MVL-pfi_PFI.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((30, 30), 'Interpolation - Score 10.0\nBoundary robustness - Score 9.3')
        for _ in range(4): pdf.new_page()
        pdf.save(extra)
    shutil.copyfile(extra, folder / extra.name)
    for module, seconds in [('CURATE', 1), ('GENERATE', 2)]:
        path = folder / module / f'{module}_data.dat'
        path.parent.mkdir(exist_ok=True)
        path.write_text(f'Time {module}: {seconds} seconds\n')
    for module, seconds in [('VERIFY', 3), ('PREDICT', 4)]:
        for model in models:
            path = folder / module / f'{module}_{model}_data.dat'
            path.parent.mkdir(exist_ok=True)
            path.write_text(f'Time {module}: {seconds} seconds\n')
        (folder / module / f'{module}_data.dat').write_text(f'Time {module}: 999 seconds\n')
    # Exported candidate logs and nested assessments must not inflate stages.
    (folder / 'PREDICT/PREDICT_MVL-pfi_data.dat').write_text('Time PREDICT: 100 seconds\n')
    nested = folder / 'PREDICT/MVL_candidates/pfi/PREDICT'
    nested.mkdir(parents=True)
    (nested / 'PREDICT_data.dat').write_text('Time PREDICT: 100 seconds\n')
    official = {'MVL-pfi': {'PFI': dict(score_interpolation=10., score_boundary=9.3)},
                'MVL-full': {'No PFI': dict(score_interpolation=8.9, score_boundary=4.)}}
    comparison.write_json(folder / 'PREDICT/evaluation_results.json', dict(models=official))
    return folder


def test_command_has_only_requested_scientific_options():
    item = dict(y='target with spaces', names='Name', force_classification=False)
    assert comparison.command(Path('python.exe'), item) == [
        'python.exe', '-m', 'robert', '--csv_name', 'input.csv', '--y', 'target with spaces', '--names', 'Name']
    item['force_classification'] = True
    assert comparison.command(Path('python.exe'), item)[-2:] == ['--type', 'clas']


def test_extracts_candidate_winner_and_counts_only_native_stage_times(tmp_path):
    result = comparison.inspect_run(make_run(tmp_path))
    selected = next(row for row in result['scores'] if row['selected'])
    assert (selected['model'], selected['interpolation']) == ('MVL-pfi', 10.)
    assert len(result['scores']) == 10  # eight native PDFs, an extra PDF, a JSON-only assessment
    assert len(result['timing_sources']) == 10
    assert result['timing'] == dict(curate_seconds=1., generate_seconds=2., verify_seconds=12.,
                                    predict_seconds=16., stage_seconds=31.)


def test_disagreement_between_actual_pdf_and_json_is_an_error(tmp_path):
    make_run(tmp_path)
    path = tmp_path / 'PREDICT/evaluation_results.json'
    payload = json.loads(path.read_text())
    payload['models']['MVL-pfi']['PFI']['score_interpolation'] = 1.
    comparison.write_json(path, payload)
    with pytest.raises(ValueError, match='PDF/JSON scores disagree'):
        comparison.inspect_run(tmp_path)


def test_final_candidate_pdf_covers_algorithm_without_native_pdf(tmp_path):
    make_run(tmp_path)
    (tmp_path/'REPORT_models/CheckML_report_MVL_PFI.pdf').unlink()
    path=tmp_path/'PREDICT/evaluation_results.json'
    payload=comparison.read_json(path)
    payload['models']['MVL']={'PFI':dict(score_interpolation=7.8,score_boundary=5.)}
    comparison.write_json(path,payload)
    result=comparison.inspect_run(tmp_path)
    native=next(row for row in result['scores'] if row['model']=='MVL' and row['variant']=='PFI')
    assert native['pdf'] is None and native['source']=='assessment JSON'
    winner=next(row for row in result['scores'] if row['selected'])
    assert winner['model']=='MVL-pfi' and winner['json_verified']
    assert len(list((tmp_path/'REPORT_models').glob('*.pdf')))==8


def test_missing_entire_algorithm_variant_is_still_an_error(tmp_path):
    make_run(tmp_path)
    (tmp_path/'REPORT_models/CheckML_report_RF_PFI.pdf').unlink()
    with pytest.raises(ValueError,match='algorithm/PFI reports are missing'):
        comparison.inspect_run(tmp_path)


def test_summary_exports_mixed_pdf_and_json_metadata(tmp_path):
    runs = []
    for version in comparison.VERSIONS:
        folder = make_run(tmp_path / version / 'example')
        runs.append(dict(version=version, dataset='example', status='completed',
                         inspection=comparison.inspect_run(folder), wall_seconds=40.))
    rows = comparison.summaries(tmp_path, dict(datasets=[dict(name='example')]), runs)
    exported = pd.read_csv(tmp_path/'comparison_all_scores.csv')
    assert len(exported) == 20
    assert 'json_verified' in exported.columns
    assert rows[0]['delta_interpolation'] == 0.


def test_comparison_pdf_records_report_only_refresh_without_changing_times(tmp_path):
    runs = [dict(version=version, dataset='example', status='completed',
                 inspection=comparison.inspect_run(make_run(tmp_path/version/'example')), wall_seconds=40.)
            for version in comparison.VERSIONS]
    revision = dict(version='update', dataset='example', time='2026-12-19T12:00:00+00:00',
                    reason='CheckML logo and independent score availability.', wall_seconds=12.34,
                    source_snapshot='.comparison/report_refreshes/example/renderer')
    protocol = dict(datasets=[dict(name='example')], options='Standard ROBERT defaults.',
                    versions={'update': {'source_version': '2.3.0'}}, git={'commit': 'original'},
                    python=sys.executable, jobs=4, report_refreshes=[revision])
    rows = comparison.summaries(tmp_path, protocol, runs)
    comparison.report_summary(tmp_path, protocol, rows)
    with pymupdf.open(tmp_path/'comparison_report.pdf') as pdf:
        text = ' '.join(' '.join(page.get_text().split()) for page in pdf)
    text = re.sub(r'-\s+', '-', text)  # PDF line wrapping can split compound words after a hyphen.
    assert 'Report-only refresh update/example' in text
    assert '12.34 s' in text
    assert 'original four-stage and full-workflow times are retained' in text
    times = pd.read_csv(tmp_path/'comparison_execution_times.csv')
    assert list(times['stage_seconds']) == [31., 31.]
    assert list(times['wall_seconds']) == [40., 40.]


def test_resuming_complete_runs_launches_no_workflows(tmp_path, monkeypatch):
    item = dict(name='example')
    for version in comparison.VERSIONS:
        folder = make_run(tmp_path / version / item['name'])
        comparison.write_json(folder / 'run.json', dict(version=version, dataset=item['name'],
            status='completed', inspection=comparison.inspect_run(folder), wall_seconds=40.))
    def forbidden(*args, **kwargs):
        raise AssertionError('Completed workflows must not launch again')
    monkeypatch.setattr(comparison.subprocess, 'Popen', forbidden)
    records = comparison.run_all(SimpleNamespace(output=tmp_path), dict(datasets=[item]))
    assert len(records) == 2
    assert all(record['status']=='completed' for record in records)


def test_dry_run_reads_first_columns_and_writes_no_outputs(tmp_path, capsys):
    pd.DataFrame({'Name': ['a','b'], 'class target': [0,1], 'x': [1,2]}).to_csv(tmp_path/'Example data.csv', index=False)
    assert comparison.main([str(tmp_path), '--classify', 'Example data', '--dry-run']) == 0
    text = capsys.readouterr().out
    assert '--type clas' in text and '--csv_name input.csv' in text
    assert not (tmp_path/'v223').exists() and not (tmp_path/'.comparison').exists()


def test_retry_preserves_previous_attempt_instead_of_overwriting(tmp_path):
    folder = tmp_path/'v223/example'
    folder.mkdir(parents=True)
    (folder/'input.csv').write_text('Name,target,x\na,1,2\n')
    (folder/'run.log').write_text('actual failure diagnostics')
    original = (folder/'input.csv').read_bytes()
    comparison.archive_attempt(tmp_path, folder, 'v223', dict(name='example'))
    saved = list((tmp_path/'.comparison/attempts/v223/example').glob('*/run.log'))
    assert len(saved) == 1 and saved[0].read_text() == 'actual failure diagnostics'
    assert (folder/'input.csv').read_bytes() == original
    assert not (folder/'run.log').exists()


def small_batch(root):
    items = []
    for name in ('M', 'Pd', 'K', 'Clas_2'):
        path = root / f'{name}.csv'
        pd.DataFrame({'Name': ['a','b'], 'old_target': [1,2], 'x': [3,4]}).to_csv(path, index=False)
        item = comparison.describe_dataset(path, name == 'Pd')
        items.append(item)
        for version in comparison.VERSIONS:
            folder = root / version / name
            folder.mkdir(parents=True)
            shutil.copyfile(path, folder/'input.csv')
            comparison.write_json(folder/'run.json', dict(status='completed' if name=='K' else 'failed',
                command=comparison.command(Path('python.exe'), item)))
            (folder/'run.log').write_text('previous execution')
    return dict(datasets=items)


def corrected_inputs(root):
    pd.DataFrame({'id': ['a','b'], 'target_barrier': [1.,2.], 'x': [3,4]}).to_csv(root/'M.csv', index=False)
    pd.DataFrame({'code_name': ['a','b'], 'QY': [.1,.2], 'x': [3,4]}).to_csv(root/'Pd.csv', index=False)


def test_refresh_reloads_headers_for_both_versions_and_keeps_other_results(tmp_path):
    protocol = small_batch(tmp_path)
    corrected_inputs(tmp_path)
    args = SimpleNamespace(datasets=tmp_path, output=tmp_path, refresh=['M','Pd.csv'])
    keep = {p:p.read_bytes() for version in comparison.VERSIONS for p in (tmp_path/version/'K').iterdir()}
    comparison.refresh_inputs(args, protocol, comparison.refresh_plan(args, protocol))
    selected = {item['name']:item for item in protocol['datasets']}
    assert (selected['M']['names'], selected['M']['y']) == ('id','target_barrier')
    assert (selected['Pd']['names'], selected['Pd']['y']) == ('code_name','QY')
    assert selected['Pd']['force_classification'] is True
    assert len(protocol['dataset_refreshes']) == 2
    for name in ('M','Pd'):
        for version in comparison.VERSIONS:
            folder=tmp_path/version/name
            assert (folder/'input.csv').read_bytes() == (tmp_path/f'{name}.csv').read_bytes()
            assert not (folder/'run.json').exists()
            archived = list((tmp_path/'.comparison/attempts'/version/name).glob('*/run.log'))
            assert len(archived)==1 and archived[0].read_text()=='previous execution'
    assert all(path.read_bytes()==original for path,original in keep.items())


def test_completed_hash_repair_requires_recorded_actual_inputs_and_same_target(tmp_path):
    protocol = small_batch(tmp_path)
    item = next(row for row in protocol['datasets'] if row['name']=='K')
    old = item['sha256']
    pd.DataFrame({'Name':['a','b'],'old_target':[1,2],'x':[30,40]}).to_csv(tmp_path/'K.csv',index=False)
    for version in comparison.VERSIONS:
        folder=tmp_path/version/'K'
        shutil.copyfile(tmp_path/'K.csv',folder/'input.csv')
        (folder/'CURATE').mkdir()
        comparison.write_json(folder/'CURATE/reproducibility.json',dict(input_sha256=comparison.sha(folder/'input.csv')))
    comparison.refresh_inputs(SimpleNamespace(output=tmp_path),protocol,{})
    fixed = next(row for row in protocol['datasets'] if row['name']=='K')
    assert fixed['sha256']==comparison.sha(tmp_path/'K.csv')!=old
    assert protocol['input_hash_reconciliations'][0]['old_sha256']==old
    assert not (tmp_path/'.comparison/attempts').exists()


def test_unverified_changed_inputs_cannot_be_silently_accepted(tmp_path):
    protocol = small_batch(tmp_path)
    for version in comparison.VERSIONS:
        (tmp_path/version/'K/input.csv').write_text('Name,old_target,x\na,1,300\nb,2,400\n')
    before=json.dumps(protocol)
    with pytest.raises(ValueError,match='--refresh'):
        comparison.refresh_inputs(SimpleNamespace(output=tmp_path),protocol,{})
    assert json.dumps(protocol)==before
    assert not (tmp_path/'.comparison/attempts').exists()


def test_matching_runtime_hashes_do_not_validate_a_run_using_the_wrong_target(tmp_path):
    protocol = small_batch(tmp_path)
    item = next(row for row in protocol['datasets'] if row['name'] == 'K')
    # Both jobs consumed the edited CSV, but their saved commands still used
    # the previous target. These results cannot be retained under the new label.
    for version in comparison.VERSIONS:
        folder = tmp_path / version / 'K'
        (folder / 'input.csv').write_text('Name,new_target,old_target,x\na,5,1,3\nb,6,2,4\n')
        (folder / 'CURATE').mkdir()
        comparison.write_json(folder / 'CURATE/reproducibility.json',
                              dict(input_sha256=comparison.sha(folder / 'input.csv')))
    item['y'] = 'new_target'
    before = json.dumps(protocol)
    with pytest.raises(ValueError, match='--refresh "K"'):
        comparison.refresh_inputs(SimpleNamespace(output=tmp_path), protocol, {})
    assert json.dumps(protocol) == before
    assert not (tmp_path / '.comparison/attempts').exists()


def test_refresh_refuses_an_active_benchmark_before_archiving(tmp_path):
    import psutil
    protocol = small_batch(tmp_path)
    path=tmp_path/'v223/M/run.json'
    comparison.write_json(path,dict(status='running',pid=os.getpid(),process_created=psutil.Process().create_time()))
    with pytest.raises(ValueError,match='still running'):
        comparison.ensure_idle(tmp_path,protocol)
    assert not (tmp_path/'.comparison/attempts').exists()


def test_exclusion_archives_outputs_and_is_repeatable(tmp_path):
    protocol=small_batch(tmp_path)
    removed=[item for item in protocol['datasets'] if item['name']=='Clas_2']
    protocol['datasets']=[item for item in protocol['datasets'] if item['name']!='Clas_2']
    comparison.exclude_results(tmp_path,protocol,removed)
    assert all(not (tmp_path/version/'Clas_2').exists() for version in comparison.VERSIONS)
    assert (tmp_path/'Clas_2.csv').is_file()
    assert comparison.exclusion_names(SimpleNamespace(exclude=['Clas_2']),protocol)=={'Clas_2'}
    for version in comparison.VERSIONS:
        assert len(list((tmp_path/'.comparison/attempts'/version/'Clas_2').glob('*/run.log')))==1


def test_resume_preview_uses_new_targets_and_omits_excluded_or_completed_runs(tmp_path,capsys):
    protocol=small_batch(tmp_path)
    corrected_inputs(tmp_path)
    comparison.write_json(tmp_path/comparison.PROTOCOL,protocol)
    before=(tmp_path/comparison.PROTOCOL).read_bytes()
    assert comparison.main([str(tmp_path),'--resume','--refresh','M','Pd','--exclude','Clas_2','--dry-run'])==0
    text=capsys.readouterr().out
    assert len(text.splitlines())==4 and 'Clas_2' not in text
    assert '--y target_barrier' in text and '--y QY' in text
    assert (tmp_path/comparison.PROTOCOL).read_bytes()==before
