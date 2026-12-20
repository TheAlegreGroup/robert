"""Run actual RDKit chemistry, Qt signals and subprocess cleanup protocols."""

import multiprocessing

import pandas as pd
import pytest
from rdkit import Chem
from PySide6.QtGui import QImage

from gui_easyrob.tabs.aqme import AQMETab
from gui_easyrob.utils.aqme_utils import MCSProcessWorker


@pytest.mark.parametrize('smiles,status', [(['CCO', 'CCN'], 'success'), ([], 'error'), (['invalid[['], 'error')])
def test_real_mcs_process_reports_results_and_releases_resources(qtbot, smiles, status):
    worker = MCSProcessWorker(smiles, timeout_ms=30000)
    results, errors, timeouts = [], [], []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.timeout.connect(lambda: timeouts.append(True))
    try:
        worker.start()
        child_pid = worker.process.pid
        qtbot.waitUntil(lambda: bool(results or errors or timeouts), timeout=35000)
        assert timeouts == []
        if status == 'success':
            assert len(results) == 1 and errors == []
            pattern = Chem.MolFromSmarts(results[0])
            assert pattern is not None and pattern.GetNumAtoms() >= 2
            assert all(Chem.AddHs(Chem.MolFromSmiles(value)).HasSubstructMatch(pattern) for value in smiles)
        else:
            assert results == [] and len(errors) == 1
            assert ('No valid molecules' if not smiles else 'MCS failed') in errors[0]
        assert worker._finished and worker.queue is None and worker.process is None
        assert not worker.timer.isActive()
        assert child_pid not in {child.pid for child in multiprocessing.active_children()}
        # Already scheduled polls and repeated finalization must be harmless.
        worker.check_result()
        worker._finalize_process()
        assert len(results) + len(errors) == 1
    finally:
        worker._finalize_process()


def test_real_mcs_timeout_terminates_child_once(qtbot):
    worker = MCSProcessWorker(['CCO', 'CCN'], timeout_ms=1)
    timeouts, results, errors = [], [], []
    worker.timeout.connect(lambda: timeouts.append(True))
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    try:
        # Trigger timeout deterministically while a genuine spawned child exists.
        worker.start()
        child_pid = worker.process.pid
        worker._on_timeout()
        worker._on_timeout()
        worker.check_result()
        assert timeouts == [True] and results == errors == []
        assert worker.process is None and worker.queue is None and not worker.timer.isActive()
        assert child_pid not in {child.pid for child in multiprocessing.active_children()}
    finally:
        worker._finalize_process()


@pytest.fixture
def chemistry_tab(qtbot):
    tab = AQMETab()
    qtbot.addWidget(tab)
    tab.resize(1000, 800)
    return tab


def test_real_atom_selection_mapping_coordinates_and_rendering(chemistry_tab, tmp_path):
    tab = chemistry_tab
    path = tmp_path / 'molecules.csv'
    original = pd.DataFrame({'SMILES': ['CO', 'CCO'], 'Name': ['methanol', 'ethanol'], 'target': [1.2, 2.3]})
    original.to_csv(path, index=False)
    tab.file_path, tab.csv_df, tab.smiles_column = str(path), original.copy(), 'SMILES'
    tab.unified_smiles = tab.build_unified_smiles_context(str(path))
    tab.smarts_targets = ['[#6]-[#8]']
    tab.display_molecule()
    assert not tab.mol_viewer.pixmap().isNull()
    assert tab.multiple_matches_detected is False and tab.metal_found is False
    assert len(tab.atom_coords) == 2
    assert tab.get_atom_at_position(tab.atom_coords[0].x, tab.atom_coords[0].y) == 0
    assert tab.get_atom_at_position(-1000, -1000) is None
    tab.handle_atom_selection(1)
    tab.handle_atom_selection(0)
    assert tab.selected_atoms == [1, 0]
    pd.testing.assert_frame_equal(tab.df_mapped_smiles[['Name', 'target']], original[['Name', 'target']])
    for smiles in tab.df_mapped_smiles.SMILES:
        mapped = Chem.MolFromSmiles(smiles)
        assert {a.GetAtomMapNum(): a.GetSymbol() for a in mapped.GetAtoms() if a.GetAtomMapNum()} == {1: 'O', 2: 'C'}
    image = tmp_path / 'mapping.png'
    assert tab.save_atom_mapping_image(str(image)) == str(image)
    assert not QImage(str(image)).isNull()
    tab.handle_atom_selection(1)
    assert tab.selected_atoms == [0]
    assert tab.save_atom_mapping_image(str(tmp_path/'none.png'), selected_atoms=[]) is None
    assert pd.read_csv(path).to_dict('list') == original.to_dict('list')


@pytest.mark.parametrize('smarts,smiles,message', [
    ('[#6]', ['CCC'], 'Multiple matches detected'),
    ('invalid[[', ['CO'], 'Invalid SMARTS'),
])
def test_ambiguous_or_invalid_patterns_have_explicit_gui_feedback(chemistry_tab, smarts, smiles, message):
    tab = chemistry_tab
    tab.csv_df = pd.DataFrame({'SMILES': smiles})
    tab.unified_smiles = smiles
    tab.smiles_column = 'SMILES'
    tab.smarts_targets = [smarts]
    tab.display_molecule()
    assert message in tab.bot_context_message
    assert tab.selected_atoms == []


def test_automatic_pattern_checks_both_training_and_external_molecules(chemistry_tab, tmp_path, qtbot):
    tab = chemistry_tab
    train, external = tmp_path/'train.csv', tmp_path/'external.csv'
    pd.DataFrame({'SMILES': ['CC(=O)N', 'CC(=O)O'], 'Name': ['a', 'b']}).to_csv(train, index=False)
    pd.DataFrame({'smiles': ['CC(=O)Cl'], 'Name': ['c']}).to_csv(external, index=False)
    tab.csv_df = pd.read_csv(train)
    tab.smiles_column = 'SMILES'
    tab.unified_smiles = tab.build_unified_smiles_context(str(train), str(external))
    assert tab.unified_smiles == ['CC(=O)N', 'CC(=O)O', 'CC(=O)Cl']
    try:
        tab.auto_pattern()
        qtbot.waitUntil(lambda: tab.mcs_worker is None, timeout=35000)
        assert len(tab.smarts_targets) == 1
        pattern = Chem.MolFromSmarts(tab.smarts_targets[0])
        assert all(Chem.AddHs(Chem.MolFromSmiles(smiles)).HasSubstructMatch(pattern) for smiles in tab.unified_smiles)
        assert not tab.mol_viewer.pixmap().isNull(), tab.bot_context_tooltip
        assert 'SMARTS pattern loaded' in tab.bot_context_message
    finally:
        if tab.mcs_worker is not None:
            tab.mcs_worker._finalize_process()
    tab._on_mcs_timeout()
    assert 'Timeout' in tab.bot_context_message and tab.mcs_worker is None
    tab._on_mcs_error('Invalid chemical input')
    assert tab.bot_context_message == 'Invalid chemical input'


@pytest.mark.parametrize('extension', ['sdf', 'mol'])
def test_real_chemical_file_loading_reaches_the_molecule_handler(chemistry_tab, tmp_path, extension):
    path = tmp_path / f'molecules.{extension}'
    molecules = [Chem.MolFromSmiles('CCO'), Chem.MolFromSmiles('c1ccccc1')]
    if extension == 'sdf':
        with Chem.SDWriter(str(path)) as writer:
            for molecule in molecules:
                writer.write(molecule)
    else:
        Chem.MolToMolFile(molecules[0], str(path))
        molecules = molecules[:1]
    captured = []
    chemistry_tab.load_chemdraw_file(str(path), captured.extend)
    assert [Chem.MolToSmiles(mol) for mol in captured] == [Chem.MolToSmiles(mol) for mol in molecules]
