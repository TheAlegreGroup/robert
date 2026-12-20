"""Download a real workbook through Chromium and its native Qt download signals."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import os
from threading import Thread

import pandas as pd
import pytest
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QVBoxLayout, QWidget

from gui_easyrob.tabs import molssi


pytestmark = pytest.mark.skipif(
    os.environ.get('QT_QPA_PLATFORM') == 'offscreen'
    and os.environ.get('EASYROB_WEBENGINE_TEST') != '1',
    reason='Run browser downloads in the isolated WebEngine phase.',
)


@pytest.mark.parametrize('decision', ['convert', 'keep_excel', 'cancel'])
def test_native_browser_download_and_optional_conversion(tmp_path, qtbot, monkeypatch, decision):
    workbook = BytesIO()
    frame = pd.DataFrame({'SMILES': ['CCO', 'CCN'], 'ID': ['A', 'B'], 'energy': [1.25, 2.5]})
    with pd.ExcelWriter(workbook, engine='openpyxl') as writer:
        frame.to_excel(writer, sheet_name='DFT', index=False)
    body = workbook.getvalue()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Type', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
    thread.start()
    target = tmp_path/'library.xlsx'
    choices, dialogs = [], []
    def choose_path(*args):
        choices.append(True)
        return ('' if decision == 'cancel' else str(target), '')
    monkeypatch.setattr(molssi.QFileDialog, 'getSaveFileName', choose_path)
    def reply(box):
        dialogs.append(box.windowTitle())
        return molssi.QMessageBox.Yes if decision == 'convert' else molssi.QMessageBox.No
    monkeypatch.setattr(molssi.QMessageBox, 'exec', reply)
    original_set_url = molssi.QWebEngineView.setUrl
    def local_only(view, url):
        if url.host() == 'descriptor-libraries.molssi.org':
            url = QUrl('about:blank')
        return original_set_url(view, url)
    monkeypatch.setattr(molssi.QWebEngineView, 'setUrl', local_only)
    host = QWidget()
    qtbot.addWidget(host)
    layout = QVBoxLayout(host)
    tab = molssi.MolSSIDatabasesTab(host)
    layout.addWidget(tab)
    try:
        tab.web_view.page().download(QUrl(f'http://127.0.0.1:{server.server_port}/library.xlsx'))
        qtbot.waitUntil(lambda: bool(choices), timeout=20000)
        if decision == 'cancel':
            assert not target.exists() and not target.with_suffix('.csv').exists()
            assert tab._pending_path is None and tab._pending_popup is None
        else:
            qtbot.waitUntil(lambda: 'Convert Excel to CSV' in dialogs, timeout=20000)
            assert target.read_bytes() == body
            assert tab._pending_path is None and tab._pending_popup is None
            if decision == 'convert':
                qtbot.waitUntil(lambda: 'Conversion completed' in dialogs, timeout=20000)
                result = pd.read_csv(target.with_suffix('.csv'))
                assert result.to_dict('list') == {'SMILES': ['CCO', 'CCN'], 'code_name': ['A', 'B'], 'energy': [1.25, 2.5]}
            else:
                assert not target.with_suffix('.csv').exists()
        assert choices == [True]
        assert not list(tmp_path.glob('.molssi-*'))
    finally:
        if tab._excel_worker is not None:
            assert tab._excel_worker.wait(5000)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()
