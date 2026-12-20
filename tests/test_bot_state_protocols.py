"""Deterministic support diagnoses must follow observed workflow state."""

from dataclasses import replace

import pytest

from gui_easyrob.bot.bot_context import GuiSnapshot
from gui_easyrob.bot.heuristics import diagnose_snapshot, format_heuristic_answer
from gui_easyrob.bot.bot_engine import BotEngine


def _snapshot(**changes):
    base = GuiSnapshot('ROBERT', 'Full Workflow', 'train.csv', '', 'yield', 'reg',
        False, True, False, '', [], enabled_tabs=['ROBERT'])
    return replace(base, **changes)


@pytest.mark.parametrize('changes,question,summary,next_step', [
    ({'main_csv_path': ''}, 'Why can I not run?', 'main CSV input is not set', 'Select the main CSV'),
    ({'workflow': 'PREDICT'}, 'Why can I not run?', 'test CSV input is not set', 'Select the test CSV'),
    ({'workflow': 'REPORT', 'main_csv_path': ''}, 'Why can I not run?', 'No CSV context', 'Load the training CSV'),
    ({'target_column': ''}, 'Why can I not run?', 'target column is not selected', 'Y dropdown'),
    ({'process_running': True}, 'Why can I not run?', 'already running', 'Wait'),
    ({'disabled_tabs': ['AQME']}, 'Why is the AQME tab disabled?', 'workflow path is not enabled', 'Enable AQME Workflow'),
    ({'disabled_tabs': ['AQME'], 'aqme_workflow_enabled': True, 'main_csv_path': ''}, 'Why is the AQME tab disabled?', 'without a main CSV', 'Load the main CSV'),
    ({'disabled_tabs': ['AQME'], 'aqme_workflow_enabled': True}, 'Why is the AQME tab disabled?', 'still unavailable', 'structure information'),
    ({'disabled_tabs': ['Results']}, 'Why is Results disabled?', 'no report, prediction, or image', 'refresh'),
    ({'disabled_tabs': ['Reports']}, 'Why is Reports disabled?', 'no report output', 'CheckML_report_'),
    ({'disabled_tabs': ['Images']}, 'Why is Images disabled?', 'no image outputs', 'figures'),
    ({'disabled_tabs': ['Predictions']}, 'Why is Predictions disabled?', 'no prediction outputs', 'test dataset'),
    ({'result_disabled_views': ('Report',)}, 'Why is the Report view disabled?', 'unavailable for the selected model', 'selected model'),
    ({'result_enabled_views': ('Report',), 'result_model': 'RF'}, 'Can I open the Report view?', 'available for RF', 'Open Results'),
])
def test_missing_inputs_busy_processes_and_result_gating(changes, question, summary, next_step):
    snapshot = _snapshot(**changes)
    diagnosis = diagnose_snapshot(snapshot, question)
    assert summary.casefold() in diagnosis.summary.casefold()
    assert next_step.casefold() in diagnosis.next_step.casefold()
    answer = format_heuristic_answer(question, snapshot, diagnosis, [])
    assert diagnosis.summary in answer and diagnosis.next_step in answer


@pytest.mark.parametrize('console,expected', [
    ('FileNotFoundError: CheckML_report_No_PFI.pdf not found', 'CheckML_report_No_PFI.pdf'),
    ('Column missing: yield', 'yield'),
    ('Target column must be numeric', 'numeric'),
    ('Target column is empty', 'empty'),
    ('No valid molecules', 'molecules'),
    ('Please select a CSV file', 'CSV'),
    ('AQME expected output CSV not found', 'AQME'),
    ('Could not delete folder', 'folder'),
])
def test_console_errors_produce_specific_actionable_diagnoses(console, expected):
    snapshot = _snapshot(recent_console=console)
    diagnosis = diagnose_snapshot(snapshot, 'What failed?')
    answer = format_heuristic_answer('What failed?', snapshot, diagnosis, [])
    assert expected.casefold() in answer.casefold()
    assert diagnosis.reason in answer and diagnosis.next_step in answer
    assert '0.95' not in answer and 'guaranteed' not in answer.casefold()


@pytest.mark.parametrize('states,expected', [
    ((('CURATE', 'done'), ('GENERATE', 'active')), 'active stage is **GENERATE**'),
    ((('CURATE', 'done'), ('GENERATE', 'failed')), '**GENERATE** has failed'),
    ((('CURATE', 'done'), ('GENERATE', 'done')), 'last completed stage is **GENERATE**'),
])
def test_stage_questions_follow_observed_status_without_inferring_success(states, expected):
    snapshot = _snapshot(workflow_stage_states=states)
    answer = format_heuristic_answer('What stage is active now?', snapshot,
        diagnose_snapshot(snapshot, ''), [])
    assert expected in answer


@pytest.mark.parametrize('changes,expected', [
    ({'aqme_message_text': 'Multiple matches detected', 'aqme_multiple_matches_detected': True}, 'ambiguous'),
    ({'aqme_message_text': 'Pattern ready', 'aqme_smarts_pattern': '[#6]-[#8]'}, '[#6]-[#8]'),
    ({'aqme_smarts_pattern': '[#6]-[#8]', 'aqme_selected_atoms': [1, 0], 'aqme_descriptor_level': 'interpret'}, '1, 0'),
])
def test_aqme_explanations_use_the_actual_pattern_and_selection(changes, expected):
    snapshot = _snapshot(active_tab='AQME', **changes)
    answer = format_heuristic_answer('Explain this SMARTS pattern.', snapshot,
        diagnose_snapshot(snapshot, ''), [])
    assert expected in answer
    assert '0.95' not in answer


@pytest.mark.parametrize('question', ['Why did my workflow fail?', 'How do I fix it?', 'How can I verify the fix worked?'])
def test_engine_uses_concrete_runtime_failure_without_results(question):
    snapshot = _snapshot(recent_console='ValueError: Target column must be numeric',
        failure_type='ValueError', failure_message='Target column must be numeric')
    engine = BotEngine()
    answer = engine.answer(question, snapshot, 'Heuristic', 'Groq', '')
    assert 'numeric' in answer.casefold() and 'target' in answer.casefold()
    assert 'reload' in answer.casefold() or 'save' in answer.casefold()
    general = engine.answer('What does RMSE mean?', snapshot, 'Heuristic', 'Groq', '')
    assert 'RMSE' in general and 'target column must be numeric' not in general.casefold()
