"""Start each desktop entry point in a real, isolated Qt application process."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get('QT_QPA_PLATFORM') == 'offscreen'
    and os.environ.get('EASYROB_WEBENGINE_TEST') != '1',
    reason='Run desktop browser checks in the isolated WebEngine phase.',
)


@pytest.mark.parametrize('mode', ['easyrob', 'checkml'])
def test_real_desktop_bootstrap_modes(tmp_path, mode):
    script = tmp_path/'launch.py'
    script.write_text('''
import importlib, json, sys, traceback
from pathlib import Path
import robert.gui_easyrob  # Apply the desktop DLL setup before importing Qt.
from PySide6.QtCore import QSettings, QTimer, QUrl
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineWidgets import QWebEngineView

mode = sys.argv[1]
if sys.platform != 'win32':
    import keyring
    keyring.get_password = lambda *args: None
    keyring.set_password = lambda *args: None
    keyring.delete_password = lambda *args: None
# Only local application pages are needed for bootstrap and bridge checks.
original_set_url = QWebEngineView.setUrl
def local_url(view, url):
    return original_set_url(view, QUrl('about:blank') if url.scheme() in ('http', 'https') else url)
QWebEngineView.setUrl = local_url
module = importlib.import_module('robert.gui_easyrob.main.window')
module.QSettings = lambda *args: QSettings(str(Path.cwd()/'preferences.ini'), QSettings.IniFormat)
launcher = importlib.import_module('robert.gui_easyrob.easyrob_launcher')

class InspectionApplication(QApplication):
    def __init__(self, argv):
        super().__init__(argv)
        QTimer.singleShot(0, self.inspect)

    def inspect(self):
        try:
            window = next(w for w in self.topLevelWidgets() if isinstance(w, module.EasyROB))
            assert window.app_mode == mode
            assert self.applicationName() == ('CheckML' if mode == 'checkml' else 'EasyRob')
            assert not self.windowIcon().isNull()
            assert window._web_shell.view.url().isLocalFile()
            assert window._ui_stack.currentWidget() is window._web_shell.view
            bridge = window._web_shell.bridge
            state = json.loads(bridge.getState())
            assert state['groups']
            bridge.performAction('activePage', 'checkml' if mode == 'checkml' else 'advanced')
            assert window.web_active_page == ('CheckML' if mode == 'checkml' else 'Advanced options')
            window._toggle_interface()
            assert window._ui_stack.currentWidget() is window._native_central
            window._toggle_interface()
            assert window._ui_stack.currentWidget() is window._web_shell.view
            if mode == 'easyrob':
                window.show_molssi_workspace()
                assert window._ui_stack.currentWidget() is window._molssi_host
                window.show_classic_panel('Advanced')
                assert window._ui_stack.currentWidget() is window._native_central
            else:
                bridge.performAction('botOpen', '')
                assert not window.bot_panel.isVisible()
                window.show_classic_panel('AQME')
                assert window.tab_widget.tabText(window.tab_widget.currentIndex()) == 'CheckML'
            window.results_tab.shared_pool.waitForDone()
            window.predictions_tab._thread_pool.waitForDone()
            self.removeEventFilter(window)
            window.hide()
            print('BOOTSTRAP_OK:' + mode, flush=True)
            self.exit(0)
        except Exception:
            traceback.print_exc()
            self.exit(1)

launcher.QApplication = InspectionApplication
launcher.main(mode=mode)
''', encoding='utf-8')
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ, PYTHONPATH=str(root), QT_QPA_PLATFORM='offscreen',
        QT_OPENGL='software', QT_RHI='software', QTWEBENGINE_DISABLE_SANDBOX='1',
        QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --disable-gpu', EASYROB_WEBENGINE_TEST='1')
    result = subprocess.run([sys.executable, '-B', str(script), mode], cwd=tmp_path,
        env=environment, capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-4000:]
    assert f'BOOTSTRAP_OK:{mode}' in result.stdout
