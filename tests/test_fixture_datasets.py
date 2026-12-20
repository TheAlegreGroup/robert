"""Keep the shared datasets and frozen scoring references intact."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/checkml_223'


def _reference_digest(payload):
    # Report paths are presentation metadata; all scores, diagnostics, warning
    # text and other fields remain anchored to the original published runs.
    assessment = {key: {field: value for field, value in result.items() if field != 'pdf'}
                  if isinstance(result, dict) else result for key, result in payload.items()}
    encoded = json.dumps(assessment, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def test_original_seven_reference_payloads_are_unchanged():
    anchors = json.loads((FIXTURES/'original_seven_assessment_sha256.json').read_text())
    original_anchors = json.loads((FIXTURES/'original_seven_sha256.json').read_text())
    reference = json.loads((FIXTURES/'expected.json').read_text())
    assert len(anchors) == 7
    assert anchors.keys() == original_anchors.keys()
    for name, expected in anchors.items():
        assert _reference_digest(reference[name]) == expected


def test_reference_digest_ignores_only_pdf_paths_and_detects_assessment_changes():
    original = json.loads((FIXTURES/'expected.json').read_text())['linear_mvl']
    digest = _reference_digest(original)
    renamed = json.loads(json.dumps(original))
    renamed['No PFI']['pdf'] = 'CheckML_another_location.pdf'
    assert _reference_digest(renamed) == digest
    for path in (('score_interpolation',), ('subscores', 'cv'), ('raw', 'rmse_cv')):
        altered = json.loads(json.dumps(original))
        target = altered['No PFI']
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] += 0.1
        assert _reference_digest(altered) != digest
    altered = json.loads(json.dumps(original))
    altered['No PFI']['warnings']['moderate'].append('Unexpected warning')
    assert _reference_digest(altered) != digest


def test_twenty_datasets_support_the_default_training_pool():
    from robert._internal._cv import validate_cv
    from robert._internal.argument_parser import set_options
    from robert.utils import test_select
    metadata = json.loads((FIXTURES/'cases.json').read_text())['cases']
    assert len(metadata) == 20
    assert sum(value['type']=='reg' for value in metadata) == 10
    for info in metadata:
        frame = pd.read_csv(FIXTURES/info['csv'])
        assert len(frame) >= 25
        assert len(frame.columns) >= 4
        assert frame.Name.is_unique
        assert np.isfinite(frame.drop(columns='Name')).all().all()
        owner = SimpleNamespace(args=set_options(dict(type=info['type'],seed=0,names='Name',y='target')))
        owner.args.log = SimpleNamespace(write=lambda message: None)
        test = test_select(owner,frame.drop(columns=['Name','target']),frame.target,frame)
        training = frame.drop(index=test)
        validate_cv(training.target,info['type'],5,10)
