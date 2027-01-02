"""Column roles require explicit choices; SMILES stays optional."""

from PySide6.QtWidgets import QApplication
import pytest

from gui_easyrob.tabs.checkml import CheckMLTab


def test_smiles_is_ignored_when_it_is_the_first_csv_column(tmp_path):
    app = QApplication.instance() or QApplication([])
    csv_path = tmp_path / "molecules.csv"
    csv_path.write_text(
        "SMILES,code_name,target,MolWt\nCCO,compound_1,1.2,46.1\nCCC,compound_2,2.3,44.1\n",
        encoding="utf-8",
    )
    tab = CheckMLTab()
    try:
        tab.set_csv_path(str(csv_path))
        assert tab.y_dropdown.currentIndex() == -1
        assert tab.names_dropdown.currentIndex() == -1
        assert not tab.run_button.isEnabled()
        assert "SMILES" in tab.get_ignored_columns()
    finally:
        tab.close()


def test_smiles_is_ignored_even_when_csv_parses_it_as_numeric(tmp_path):
    app = QApplication.instance() or QApplication([])
    csv_path = tmp_path / "numeric_smiles.csv"
    csv_path.write_text(
        "smiles,code_name,activity\n123,compound_1,1.2\n456,compound_2,2.3\n",
        encoding="utf-8",
    )
    tab = CheckMLTab()
    try:
        tab.set_csv_path(str(csv_path))
        assert tab.y_dropdown.currentIndex() == -1
        assert tab.names_dropdown.currentIndex() == -1
        assert not tab.run_button.isEnabled()
        assert "smiles" in tab.get_ignored_columns()
    finally:
        tab.close()


def test_required_columns_gate_run_and_reset_on_replacement_without_smiles(tmp_path):
    app = QApplication.instance() or QApplication([])
    csv_path = tmp_path / "descriptors.csv"
    csv_path.write_text("code_name,target,x\na,1,2\nb,2,3\n", encoding="utf-8")
    tab = CheckMLTab()
    try:
        assert not tab.run_button.isEnabled()
        tab.set_csv_path(str(csv_path))
        tab.y_dropdown.setCurrentText("target")
        assert not tab.run_button.isEnabled()
        tab.names_dropdown.setCurrentText("code_name")
        assert tab.run_button.isEnabled()
        assert tab._validate()
        tab.names_dropdown.setCurrentText("target")
        assert not tab.run_button.isEnabled()
        tab.names_dropdown.setCurrentText("code_name")
        tab.stop_button.setEnabled(True)
        tab.y_dropdown.setCurrentText("x")
        assert not tab.run_button.isEnabled()
        tab._reset_ui_after_process()
        assert tab.run_button.isEnabled()
        tab.set_csv_path(str(csv_path))
        assert tab.y_dropdown.currentIndex() == -1
        assert tab.names_dropdown.currentIndex() == -1
        assert not tab.run_button.isEnabled()
        tab._reset_ui_after_process()
        assert not tab.run_button.isEnabled()
    finally:
        tab.close()


@pytest.mark.parametrize('invalid', ['duplicate_id', 'missing_id', 'missing_target', 'missing_descriptor'])
def test_invalid_values_warn_before_starting_a_worker(tmp_path, monkeypatch, invalid):
    import pandas as pd
    from gui_easyrob.tabs import checkml as tab_module

    app = QApplication.instance() or QApplication([])
    path = tmp_path / 'input.csv'
    data = pd.DataFrame({'Name': ['a', 'b', 'c'], 'target': [1., 2., 3.], 'x': [1., 2., 3.]})
    data.to_csv(path, index=False)
    tab = CheckMLTab()
    warnings = []
    monkeypatch.setattr(tab_module.QMessageBox, 'warning', lambda parent, title, text: warnings.append(text))
    monkeypatch.setattr(tab, '_build_command', lambda: pytest.fail('Invalid input started a run'))
    try:
        tab.set_csv_path(str(path))
        tab.y_dropdown.setCurrentText('target')
        tab.names_dropdown.setCurrentText('Name')
        if invalid == 'duplicate_id':
            data.loc[1, 'Name'] = 'a'
        else:
            column = {'missing_id': 'Name', 'missing_target': 'target', 'missing_descriptor': 'x'}[invalid]
            data[column] = data[column].astype(object)
            data.loc[1, column] = '   '
        # Validate the current file, even when it changes after loading the preview.
        data.to_csv(path, index=False)
        tab.run_checkml()
        assert len(warnings) == 1
        assert 'row(s)' in warnings[0]
    finally:
        tab.close()


def test_replicates_and_blank_partition_metadata_pass_desktop_validation(tmp_path):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / 'replicates.csv'
    path.write_text('Name,target,x,Set,SMILES_product\na,1,2,,\nb,3,2,  ,\nc,4,5,Test,CCO\n', encoding='utf-8')
    tab = CheckMLTab()
    try:
        tab.set_csv_path(str(path))
        tab.y_dropdown.setCurrentText('target')
        tab.names_dropdown.setCurrentText('Name')
        assert tab._validate()
    finally:
        tab.close()
