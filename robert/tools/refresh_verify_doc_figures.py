"""Regenerate the documentation's real regression/classification VERIFY comparisons.

Run from a source checkout with ``python -m robert.tools.refresh_verify_doc_figures``.
Only the documentation figures are replaced; scientific runs use a fresh temporary
directory. A sibling checkml-package checkout is updated when available.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

from robert.verify import verify


def refresh(checkml_docs=None):
    root = Path(__file__).resolve().parents[2]
    destinations = [root / 'docs/CheckML/images']
    sibling = root.parent / 'checkml-package/docs' if checkml_docs is None else Path(checkml_docs)
    if sibling.is_dir():
        destinations.append(sibling / 'CheckML/images')
    elif checkml_docs is not None:
        raise FileNotFoundError(sibling)
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='robert-verify-docs-') as scratch:
        try:
            for problem in ('reg', 'clas'):
                work = Path(scratch) / problem
                params = work / 'model'
                params.mkdir(parents=True)
                rng = np.random.default_rng(42)
                x = rng.normal(size=(60, 3))
                response = 2*np.sin(2*x[:, 0]) + .8*x[:, 1] + rng.normal(0, .2, len(x))
                y = response if problem == 'reg' else np.digitize(response, [-.8, .8])
                frame = pd.DataFrame(x, columns=['x1', 'x2', 'x3'])
                frame['target'] = y
                frame['Name'] = [f'example-{i:02}' for i in range(len(x))]
                frame['Set'] = ['Test' if i % 5 == 0 else 'Training' for i in range(len(x))]
                frame.to_csv(params / 'RF_db.csv', index=False)
                estimator = 'RandomForestRegressor' if problem == 'reg' else 'RandomForestClassifier'
                pd.DataFrame([dict(
                    model=estimator, params=json.dumps(dict(n_estimators=32, max_depth=4, random_state=0)),
                    type=problem, error_type='rmse' if problem == 'reg' else 'mcc', seed=0,
                    kfold=5, repeat_kfolds=2, names='Name', y='target',
                    X_descriptors=json.dumps(['x1', 'x2', 'x3']),
                )]).to_csv(params / 'RF.csv', index=False)
                os.chdir(work)
                verify(params_dir=str(params), type=problem, all_models=False, ml_workers=1)
                image = next((work / 'VERIFY').glob('VERIFY_tests_*.png'))
                with Image.open(image) as plot:
                    for destination in destinations:
                        destination.mkdir(parents=True, exist_ok=True)
                        plot.convert('RGB').save(destination / (problem + '_verify.jpg'),
                                                 'JPEG', quality=95, subsampling=0)
        finally:
            os.chdir(previous)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkml-docs', type=Path, help='Also update this CheckML documentation checkout')
    refresh(parser.parse_args().checkml_docs)
