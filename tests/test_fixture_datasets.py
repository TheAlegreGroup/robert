"""Keep the shared datasets and frozen scoring references intact."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/checkml_223'


def test_original_seven_reference_payloads_are_unchanged():
    anchors = json.loads((FIXTURES/'original_seven_sha256.json').read_text())
    reference = json.loads((FIXTURES/'expected.json').read_text())
    assert len(anchors) == 7
    for name, expected in anchors.items():
        encoded = json.dumps(reference[name],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        assert hashlib.sha256(encoded).hexdigest() == expected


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
