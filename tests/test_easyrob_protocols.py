"""Real widget, CLI-parser and filesystem contracts for alternate GUI workflows."""

import shlex
import sys
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6.QtWidgets import QMessageBox
from PySide6.QtCore import QSettings

from test_easyrob import easyrob_window, install_message_box_stubs
from robert.utils import command_line_args
from rdkit import Chem
from test_easyrob import window_module


@pytest.fixture(autouse=True)
def isolated_preferences(monkeypatch, tmp_path):
    """Use actual settings files without reading or changing desktop preferences."""
    monkeypatch.setattr(window_module, 'QSettings',
        lambda *args, **kwargs: QSettings(str(tmp_path/'preferences.ini'), QSettings.IniFormat))


def _training_csv(window, tmp_path, monkeypatch):
    calls = install_message_box_stubs(monkeypatch)
    frame = pd.DataFrame({'Name': [f'mol-{i:02}' for i in range(24)],
                          'x': np.arange(24, dtype=float),
                          'target': np.arange(24)*.7, 'notes': ['sample']*24})
    path = tmp_path / 'training.csv'
    frame.to_csv(path, index=False)
    window.set_file_path(str(path))
    window.names_dropdown.setCurrentText('Name')
    window.y_dropdown.setCurrentText('target')
    window.ignore_list.clear()
    window.ignore_list.addItem('notes')
    return path, calls


@pytest.mark.parametrize('kind', ['Regression', 'Classification'])
def test_gui_commands_round_trip_through_real_cli_parser(easyrob_window, tmp_path, monkeypatch, kind):
    window = easyrob_window
    source, _ = _training_csv(window, tmp_path, monkeypatch)
    window.type_dropdown.setCurrentText(kind)
    options = window.options_tab
    for name, value in {'seed': '17', 'kfold': '3', 'repeat_kfolds': '2',
                        'init_points': '0', 'n_iter': '3', 'pfi_epochs': '2',
                        'pfi_threshold': '.3', 'pfi_max': '2', 'test_set': '0',
                        'thres_xfloat': '.85', 'thres_yfloat': '.01',
                        't_value': '4', 'shap_show': '3', 'pfi_show': '2'}.items():
        getattr(options, name).setText(value)
    options.auto_type.setChecked(False)
    options.auto_test.setChecked(False)
    options.corr_filter_xbool.setChecked(False)
    options.corr_filter_ybool.setChecked(True)
    options.rfecv_filterbool.setChecked(False)
    options.pfi_filter.setChecked(False)
    for name, checkbox in options.modellist.items():
        checkbox.setChecked(name in {'RF', 'GP'})
    options.error_type.setCurrentText('mae' if kind == 'Regression' else 'acc')
    window._collect_robert_gui_values()

    external = tmp_path / 'external.csv'
    pd.DataFrame({'Name': ['new-1'], 'x': [2.]}).to_csv(external, index=False)
    window.csv_test_path = str(external)
    for workflow in ('Full Workflow', 'CURATE', 'GENERATE', 'VERIFY', 'PREDICT', 'REPORT'):
        window.workflow_selector.setCurrentText(workflow)
        for all_models in (False, True):
            window.all_models_toggle.setChecked(all_models)
            tokens = shlex.split(window.build_robert_command(str(source)))
            assert tokens[1:4] == ['-u', '-m', 'robert']
            monkeypatch.setattr('sys.argv', ['robert', *tokens[4:]])
            args = command_line_args('command', None)
            assert args.all_models is all_models
            flags = [args.curate, args.generate, args.verify, args.predict, args.checkml]
            assert sum(flags) == (workflow != 'Full Workflow')
            if workflow == 'REPORT':
                assert args.checkml and not args.report and not args.csv_name and not args.csv_test
            elif workflow == 'PREDICT':
                assert args.predict and args.csv_name == source.name
                assert args.csv_test == str(external)
                assert args.model == ['RF', 'GB', 'NN', 'MVL']
            else:
                assert args.csv_name == source.name and args.csv_test == str(external)
                assert args.y == 'target' and args.names == 'Name'
                assert args.ignore == ['notes']
                assert args.type == ('reg' if kind == 'Regression' else 'clas')
                assert args.model == ['GP', 'RF']
                assert (args.seed, args.kfold, args.repeat_kfolds) == (17, 3, 2)
                assert (args.init_points, args.n_iter, args.pfi_epochs, args.pfi_max) == (0, 3, 2, 2)
                assert args.test_set == 0 and not args.auto_test
                assert not args.auto_type and not args.pfi_filter
                assert not args.corr_filter_x and args.corr_filter_y and not args.rfecv_filter
                assert args.error_type == ('mae' if kind == 'Regression' else 'acc')
                assert (args.t_value, args.shap_show, args.pfi_show) == (4, 3, 2)


def test_advanced_validation_rejects_bad_values_and_recovers(easyrob_window, tmp_path, monkeypatch):
    window = easyrob_window
    _, calls = _training_csv(window, tmp_path, monkeypatch)
    window._collect_robert_gui_values()
    assert window.check_variables_robert()
    invalid = [('seed', '-1', 'Seed'), ('kfold', 'one', 'kfold'), ('kfold', '1', 'at least 2'),
               ('repeat_kfolds', 'two', 'repeat_kfolds'), ('thres_xfloat', 'bad', 'thres_x'),
               ('thres_yfloat', 'bad', 'thres_y'), ('init_points', '1.5', 'init_points'),
               ('n_iter', '-1', 'n_iter'), ('expect_improv', 'bad', 'expect_improv'),
               ('pfi_epochs', 'bad', 'pfi_epochs'), ('pfi_threshold', 'bad', 'pfi_threshold'),
               ('pfi_max', '-1', 'pfi_max'), ('test_set', '2', 'between 0 and 1'),
               ('test_set', 'bad', 'number between 0 and 1'), ('t_value', 'bad', 't_value'),
               ('shap_show', '-1', 'shap_show'), ('pfi_show', 'bad', 'pfi_show')]
    for field, value, message in invalid:
        control = getattr(window.options_tab, field)
        previous = control.text()
        control.setText(value)
        window._collect_robert_gui_values()
        assert not window.check_variables_robert(), field
        assert message in calls['info'][-1][1]
        control.setText(previous)
        window._collect_robert_gui_values()
        assert window.check_variables_robert(), field


def test_prediction_mismatch_requires_confirmation_and_saved_model_folder(
        easyrob_window, tmp_path, monkeypatch):
    window = easyrob_window
    calls = install_message_box_stubs(monkeypatch, lambda *args: QMessageBox.No)
    external = tmp_path / 'external.csv'
    pd.DataFrame({'Name': ['one'], 'x': [1.]}).to_csv(external, index=False)
    window.csv_test_path, window.file_path = str(external), ''
    window.workflow_selector.setCurrentText('Full Workflow')
    assert not window._validate_robert_workflow()
    assert calls['question'] and window.workflow_selector.currentText() == 'Full Workflow'
    calls = install_message_box_stubs(monkeypatch, lambda *args: QMessageBox.Yes)
    assert not window._validate_robert_workflow()
    assert window.workflow_selector.currentText() == 'PREDICT'
    assert 'No trained model was found' in calls['info'][-1][1]
    (tmp_path / 'GENERATE').mkdir()
    assert window._validate_robert_workflow()
    window.csv_test_path = ''
    assert not window._validate_robert_workflow()
    window.workflow_selector.setCurrentText('REPORT')
    assert not window._validate_robert_workflow()
    window.file_path = str(external)
    assert window._validate_robert_workflow()


def test_external_names_fallback_preserves_rows_and_other_columns(easyrob_window, tmp_path, monkeypatch):
    window = easyrob_window
    _, calls = _training_csv(window, tmp_path, monkeypatch)
    external = tmp_path / 'external.csv'
    original = pd.DataFrame({'code_name': ['same', 'same', 'last'], 'x': [1., 2., 3.]})
    original.to_csv(external, index=False)
    window.csv_test_path = str(external)
    assert window._ensure_test_name_column()
    pd.testing.assert_frame_equal(pd.read_csv(external), original.rename(columns={'code_name': 'Name'}))
    before = external.read_bytes()
    assert window._ensure_test_name_column()
    assert external.read_bytes() == before
    pd.DataFrame({'x': [1.]}).to_csv(external, index=False)
    assert not window._ensure_test_name_column()
    assert 'Incompatible test dataset' == calls['info'][-1][0]
    external.unlink()
    assert not window._ensure_test_name_column()
    assert calls['info'][-1][0] == 'Test dataset error'


@pytest.mark.parametrize('smarts', ['[#6]-[#8]', 'CO'])
def test_atom_mapping_contract_round_trip(easyrob_window, tmp_path, smarts):
    window = easyrob_window
    window._write_atom_mapping_dat(smarts, [1, 0], str(tmp_path))
    path = Path(window._get_atom_mapping_dir(str(tmp_path))) / 'AtomMapping_data.dat'
    assert window._read_atom_mapping_dat(str(path)) == {
        'smarts': smarts, 'pattern_atoms': 2,
        'mapping': [{'pattern_idx': 1, 'map_num': 1, 'element': 'O'},
                    {'pattern_idx': 0, 'map_num': 2, 'element': 'C'}]}
    previous = path.read_bytes()
    window._write_atom_mapping_dat('invalid[[', [0], str(tmp_path))
    assert path.read_bytes() == previous
    assert 'Invalid SMARTS pattern' in window.console_output.toPlainText()
    path.write_text('SMARTS pattern\nCO\nPattern atoms: 2\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid atom_mapping'):
        window._read_atom_mapping_dat(str(path))
    with pytest.raises(FileNotFoundError):
        window._read_atom_mapping_dat(str(path.with_name('absent.dat')))


def test_aqme_command_reuse_and_output_discovery(easyrob_window, tmp_path):
    window = easyrob_window
    window.csv_test_path = str(tmp_path / 'external.csv')
    command = window._build_test_aqme_command(qdescp_keywords='--qdescp_solvent water')
    tokens = shlex.split(command)
    assert tokens[tokens.index('--input')+1] == 'external.csv'
    assert tokens[tokens.index('--csv_name')+1] == 'external.csv'
    assert '--robert' in tokens and tokens[-2:] == ['--qdescp_solvent', 'water']
    reused = window._build_test_aqme_command(
        '"old/python" -m aqme --qdescp --input "train.csv" --csv_name "train.csv" --program xtb --charge 1')
    assert 'train.csv' not in reused
    assert shlex.split(reused)[-2:] == ['--charge', '1']
    with pytest.raises(RuntimeError, match="Could not locate"):
        window._build_test_aqme_command('python unrelated.py')
    log = tmp_path / 'AQME.dat'
    log.write_text('header\nCommand line: python -m aqme --qdescp\n', encoding='utf-8')
    assert window._read_command_from_dat(str(log), 'Command line:') == 'python -m aqme --qdescp'
    with pytest.raises(RuntimeError, match='Expected command line'):
        window._read_command_from_dat(str(log), 'Absent:')
    assert window._detect_aqme_output_csv() is None
    output = tmp_path / 'AQME-ROBERT_full_external.csv'
    output.write_text('Name,x\nnew,1\n', encoding='utf-8')
    assert window._detect_aqme_output_csv() == str(output)


def test_mapping_contract_application_preserves_metadata_and_rejects_ambiguity(easyrob_window, tmp_path):
    window = easyrob_window
    path = tmp_path / 'input.csv'
    frame = pd.DataFrame({'SMILES': ['CO', 'CCO'], 'Name': ['a', 'b'], 'target': [1.2, 2.4]})
    frame.to_csv(path, index=False)
    original = path.read_bytes()
    contract = {'smarts': '[#6]-[#8]', 'pattern_atoms': 2,
                'mapping': [{'pattern_idx': 1, 'map_num': 1}, {'pattern_idx': 0, 'map_num': 2}]}
    mapped_path = window._apply_mapping_smarts(str(path), contract)
    result = pd.read_csv(mapped_path)
    pd.testing.assert_frame_equal(result[['Name', 'target']], frame[['Name', 'target']])
    for smiles in result.SMILES:
        molecule = Chem.MolFromSmiles(smiles)
        assert {a.GetAtomMapNum(): a.GetSymbol() for a in molecule.GetAtoms() if a.GetAtomMapNum()} == {1: 'O', 2: 'C'}
    assert window._apply_mapping_smarts(mapped_path, contract) == mapped_path
    assert path.read_bytes() == original
    for changed, message in [(dict(contract, smarts='invalid[['), 'Invalid SMARTS'),
                              (dict(contract, pattern_atoms=3), 'atom count mismatch'),
                              (dict(contract, smarts='[#6]'), 'atom count mismatch'),
                              (dict(contract, smarts='[#6]-[#6]'), 'unique match')]:
        with pytest.raises(ValueError, match=message):
            window._apply_mapping_smarts(str(path), changed)
        assert path.read_bytes() == original
    frame.drop(columns='SMILES').to_csv(tmp_path/'no_smiles.csv', index=False)
    with pytest.raises(ValueError, match='no SMILES'):
        window._apply_mapping_smarts(str(tmp_path/'no_smiles.csv'), contract)


@pytest.mark.parametrize('case', ['success', 'invalid_download', 'missing_descriptor'])
def test_molssi_download_conversion_and_external_csv_loading(easyrob_window, tmp_path, monkeypatch, qtbot, case):
    window = easyrob_window
    _, calls = _training_csv(window, tmp_path, monkeypatch)
    dialogs = []
    monkeypatch.setattr(window, '_exec_tracked_message_box',
        lambda box, **details: dialogs.append(details) or QMessageBox.Ok)
    frame = pd.DataFrame({'SMILES': ['CCO', 'CCN'], 'ID': ['A', 'B'], 'x': [1.25, 2.5]})
    if case == 'missing_descriptor':
        frame = frame.drop(columns='x')
    workbook = BytesIO()
    with pd.ExcelWriter(workbook, engine='openpyxl') as writer:
        frame.to_excel(writer, sheet_name='DFT', index=False)
    body = b'<html>Unavailable</html>' if case == 'invalid_download' else workbook.getvalue()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
    thread.start()
    monkeypatch.setattr(window_module.molssi_utils, '_molssi_workbook_url',
        lambda library: f'http://127.0.0.1:{server.server_port}/{library}.xlsx')
    previous_test = window.csv_test_path
    try:
        window.start_molssi_test_download('primary-amines', ['x'])
        qtbot.waitUntil(lambda: bool(dialogs or calls['info']), timeout=15000)
        assert requests == ['/primary-amines.xlsx']
        output = tmp_path/'primary-amines_library.csv'
        if case == 'success':
            assert window.csv_test_path == str(output)
            result = pd.read_csv(output)
            assert result.to_dict('list') == {'SMILES': ['CCO', 'CCN'], 'code_name': ['A', 'B'], 'x': [1.25, 2.5]}
            assert dialogs[-1]['title'] == 'MolSSI test dataset loaded'
            assert not (tmp_path/'primary-amines_library.xlsx').exists()
        elif case == 'missing_descriptor':
            assert window.csv_test_path == previous_test
            assert dialogs[-1]['title'] == 'Conversion failed'
            assert 'missing 1 required columns: x' in dialogs[-1]['text']
        else:
            assert window.csv_test_path == previous_test
            assert any(title == 'MolSSI download failed' for title, _ in calls['info'])
            assert not output.exists()
        assert not list(tmp_path.glob('.molssi-*'))
    finally:
        window._molssi_download_worker.wait(5000)
        if window.molssi_tab._excel_worker is not None:
            window.molssi_tab._excel_worker.wait(5000)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.mark.parametrize('workflow', ['CURATE', 'GENERATE', 'VERIFY', 'PREDICT'])
@pytest.mark.parametrize('outcome', ['success', 'failure', 'missing_completion_marker'])
def test_step_completion_from_real_child_process(easyrob_window, tmp_path, monkeypatch, qtbot, workflow, outcome):
    """The lifecycle test controls child status/output; scientific fits are separate."""
    window = easyrob_window
    _, calls = _training_csv(window, tmp_path, monkeypatch)
    window.workflow_selector.setCurrentText(workflow)
    window.current_process = 'ROBERT'
    window.run_button.setEnabled(False)
    window.stop_button.setEnabled(True)
    marker = f'Time {workflow}: 0.01 seconds' if outcome == 'success' else 'Backend diagnostic'
    code = 2 if outcome == 'failure' else 0
    script = f'print({marker!r}, flush=True); raise SystemExit({code})'
    command = f'"{sys.executable}" -u -c "{script}"'
    worker = window_module.RobertWorker(command, str(tmp_path))
    window.worker = worker
    completed = []
    worker.output_received.connect(window._on_robert_output)
    worker.error_received.connect(window.console_output.append)
    worker.process_finished.connect(window.on_process_finished)
    worker.process_finished.connect(completed.append)
    try:
        worker.start()
        qtbot.waitUntil(lambda: bool(completed), timeout=15000)
        assert completed == [code]
        assert marker in window.console_output.toPlainText()
        assert window.worker is None
        assert window.run_button.isEnabled() and not window.stop_button.isEnabled()
        if outcome == 'success':
            assert any(f'completed the {workflow} step' in text for _, text in calls['info'])
        else:
            assert 'encountered an issue' in window.bot_popup_context.get('text', '')
    finally:
        if worker.isRunning():
            worker.stop()
        assert worker.wait(5000)


def test_cloud_preferences_save_reload_switch_provider_and_delete(easyrob_window, monkeypatch, tmp_path):
    window = easyrob_window
    calls = install_message_box_stubs(monkeypatch)
    secret = 'local-test-key-1234567890'
    window.bot_panel.provider_combo.setCurrentText('OpenAI')
    window.bot_panel.api_key_edit.setText(secret)
    window.bot_panel.web_search_checkbox.setChecked(False)
    window.save_bot_api_preferences()
    assert any(title == 'API saved' for title, _ in calls['info'])
    assert window._bot_saved_provider == 'OpenAI' and window._bot_saved_api_key == secret
    assert window.bot_settings.value(window.BOT_PROVIDER_SETTING) == 'OpenAI'
    assert secret not in (tmp_path/'preferences.ini').read_text(encoding='utf-8')
    window.bot_panel.provider_combo.setCurrentText('Groq')
    assert window.bot_panel.api_key_edit.text() == ''
    window.bot_panel.provider_combo.setCurrentText('OpenAI')
    assert window.bot_panel.api_key_edit.text() == secret
    window.bot_panel.api_key_edit.clear()
    window._load_bot_preferences()
    assert window.bot_panel.api_key_edit.text() == secret
    assert not window.bot_panel.web_search_checkbox.isChecked()
    window.delete_bot_api_preferences()
    assert window.bot_panel.api_key_edit.text() == ''
    assert window._bot_saved_provider == window._bot_saved_api_key == ''
    assert window.bot_panel.provider_combo.currentText() == 'Groq'
    assert window.bot_panel.web_search_checkbox.isChecked()
    assert not window.bot_settings.contains(window.BOT_PROVIDER_SETTING)
    assert any(title == 'API deleted' for title, _ in calls['info'])


@pytest.mark.parametrize('secret', ['', 'key with spaces'])
def test_invalid_cloud_key_is_rejected_without_persisting(easyrob_window, monkeypatch, secret):
    window = easyrob_window
    calls = install_message_box_stubs(monkeypatch)
    window.bot_panel.api_key_edit.setText(secret)
    window.save_bot_api_preferences()
    assert any(title == 'Save API' for title, _ in calls['info'])
    assert not window.bot_settings.contains(window.BOT_PROVIDER_SETTING)
    assert window._bot_saved_api_key == ''


def test_secure_storage_failure_keeps_key_temporary(easyrob_window, monkeypatch):
    window = easyrob_window
    calls = install_message_box_stubs(monkeypatch)
    def failed_load(store):
        raise window_module.CredentialStoreError('Storage unavailable', temporary_secret='temporary-key')
    monkeypatch.setattr(window_module.CredentialStore, 'load', failed_load)
    window._load_bot_preferences()
    assert window.bot_panel.api_key_edit.text() == 'temporary-key'
    assert window._bot_saved_api_key == ''
    assert any(title == 'API key storage' for title, _ in calls['info'])


@pytest.mark.parametrize('platform,binary', [('win32', 'python.exe'), ('darwin', 'bin/python3'), ('linux', 'bin/python')])
def test_packaged_interpreter_paths_follow_the_launcher_layout(easyrob_window, tmp_path, monkeypatch, platform, binary):
    monkeypatch.chdir(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(window_module, 'sys', SimpleNamespace(
            executable=str(tmp_path/'launcher.exe'), platform=platform, frozen=True))
        assert easyrob_window._resolve_python_executable() == str(tmp_path/'_internal/robert_env'/binary)


@pytest.mark.parametrize('executable,console_exists', [('pythonw.exe', True), ('pythonw.exe', False), ('', False)])
def test_console_interpreter_resolution_uses_real_file_presence(easyrob_window, tmp_path, monkeypatch, executable, console_exists):
    if console_exists:
        (tmp_path/'python.exe').write_bytes(b'')
    pointer = str(tmp_path/executable) if executable else ''
    with monkeypatch.context() as patch:
        patch.setattr(window_module, 'sys', SimpleNamespace(executable=pointer, platform='win32', frozen=False))
        expected = str(tmp_path/'python.exe') if console_exists else 'python'
        assert easyrob_window._resolve_python_executable() == expected


def test_mapping_contract_prefers_dedicated_folder_and_supports_legacy_location(easyrob_window, tmp_path):
    window = easyrob_window
    assert window._resolve_atom_mapping_dat_path(str(tmp_path)) is None
    legacy = tmp_path/'AtomMapping_data.dat'
    legacy.write_text('legacy contract', encoding='utf-8')
    assert window._resolve_atom_mapping_dat_path(str(tmp_path)) == str(legacy)
    dedicated = tmp_path/'AtomMapping/AtomMapping_data.dat'
    dedicated.parent.mkdir()
    dedicated.write_text('current contract', encoding='utf-8')
    assert window._resolve_atom_mapping_dat_path(str(tmp_path)) == str(dedicated)
    assert legacy.read_text() == 'legacy contract'
    assert dedicated.read_text() == 'current contract'
