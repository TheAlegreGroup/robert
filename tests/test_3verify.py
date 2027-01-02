#!/usr/bin/env python

######################################################.
# 	        Testing VERIFY with pytest 	             #
######################################################.

import os
import sys
import glob
import ast
import json
import re
import pytest
import shutil
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from robert.verify import verify
from robert._internal.reproducibility import reproducible

# saves the working directory
path_main = os.getcwd()
path_verify = os.path.join(path_main, "VERIFY")


@reproducible
def _independent_verification(folder):
    """Reproduce saved-model diagnostics with sklearn, without ROBERT evaluators."""
    path = next(p for p in folder.glob('*.csv') if not p.name.endswith('_db.csv'))
    saved = pd.read_csv(path).iloc[0]
    database = pd.read_csv(path.with_name(path.stem + '_db.csv'))
    columns = ast.literal_eval(saved.X_descriptors)
    pool = database.loc[database.Set.ne('Test')]
    raw = pool[columns]
    scaler = StandardScaler().fit(raw)
    X, y = scaler.transform(raw), pool[saved.y].to_numpy()
    params = ast.literal_eval(saved.params)
    classification = saved.type == 'clas'
    if saved.model == 'RF':
        estimator = (RandomForestClassifier if classification else RandomForestRegressor)(**params, n_jobs=1)
    elif saved.model == 'NN':
        params['hidden_layer_sizes'] = tuple(params.pop(f'hidden_layer_{i}') for i in (1, 2))
        params['hidden_layer_sizes'] = tuple(n for n in params['hidden_layer_sizes'] if n > 0) or (1,)
        estimator = MLPRegressor(**params)
    else:
        assert saved.model == 'MVL', 'Add an independent constructor if the selected model changes'
        estimator = LinearRegression(**params)
    metric = matthews_corrcoef if classification else root_mean_squared_error

    def repeated(matrix, labels, cluster=False):
        predictions = np.empty((len(labels), int(saved.repeat_kfolds)))
        for repeat in range(int(saved.repeat_kfolds)):
            splitter = (StratifiedKFold if classification else KFold)(
                n_splits=int(saved.kfold), shuffle=True, random_state=repeat)
            for fit, hold in splitter.split(matrix, labels):
                if cluster:
                    km = KMeans(n_clusters=2, random_state=int(saved.seed), n_init=10)
                    groups = km.fit_predict(matrix[fit])
                    means = np.array([labels[fit][groups == group].mean() for group in range(2)])
                    predictions[hold, repeat] = means[km.predict(matrix[hold])]
                else:
                    model = clone(estimator).fit(matrix[fit], labels[fit])
                    predictions[hold, repeat] = model.predict(matrix[hold])
        return metric(np.repeat(labels, int(saved.repeat_kfolds)), predictions.ravel())

    result = {'cv': repeated(X, y)}
    constant = pool[saved.y].mode().iloc[0] if classification else y.mean()
    result['y_mean'] = metric(y, np.full(len(y), constant))
    result['y_shuffle'] = np.mean([
        repeated(X, np.random.default_rng(seed).permutation(y)) for seed in range(5)
    ])
    binary = {column for column in columns if raw[column].nunique() == 2}
    result['binary'] = binary
    binarized = raw.ge(raw.median()).astype(int)
    binarized = binarized.loc[:, binarized.nunique().gt(1)]
    result['onehot'] = None if binary or binarized.empty else repeated(binarized.to_numpy(), y)
    result['cluster'] = None if classification else repeated(X, y, cluster=True)
    if classification:
        plan = json.loads(saved.classification_validation)
        fit, hold = plan['fit_positions'], plan['holdout_positions']
        predicted = clone(estimator).fit(X[fit], y[fit]).predict(X[hold])
        result['leverage'] = [accuracy_score(y[hold], predicted), f1_score(y[hold], predicted), matthews_corrcoef(y[hold], predicted)]
        result['holdout_count'] = len(hold)
        result['pool_size'] = len(y)
    else:
        # Reporting assesses boundary CV across all rows; optimization uses only CV rows.
        # Boundary geometry uses the full internal dataset, independently of
        # the primary holdout's membership, scaling and tie order.
        ordered = database.sort_values(
            [saved.names, saved.y, *columns], kind='stable',
            key=lambda values: values.astype(str) if values.name == saved.names else values)
        order = np.argsort(ordered[saved.y].to_numpy(), kind='stable')
        # Match the canonical row-major numerical layout before scaling; tiny
        # summation-order differences can change nonlinear optimizer stopping.
        full_matrix = np.ascontiguousarray(ordered[columns].to_numpy(dtype=float))
        all_X = StandardScaler().fit_transform(full_matrix)[order]
        all_y = ordered[saved.y].to_numpy()[order]
        values = []
        for fit, hold in KFold(n_splits=int(saved.kfold), shuffle=False).split(all_X):
            predicted = clone(estimator).fit(all_X[fit], all_y[fit]).predict(all_X[hold])
            values.append([r2_score(all_y[hold], predicted), mean_absolute_error(all_y[hold], predicted), root_mean_squared_error(all_y[hold], predicted)])
        result['sorted'] = np.array(values).T
    return result


def _assert_verification(lines, reference, classification):
    metric = 'MCC' if classification else 'RMSE'
    score = reference['cv']
    low, high = ((score-.15*abs(score), score-.30*abs(score)) if classification
                 else (score*1.15, score*1.30))
    assert f'Original {metric} (10x 5-fold CV) {score:.2}' in lines[0]
    assert f'threshold = {low:.2} & {high:.2}' in lines[0]
    for line, label in zip(lines[1:5], ('y_mean', 'y_shuffle', 'onehot', 'cluster')):
        value = reference[label]
        if value is None:
            assert f'{label}: N/A' in line
            if label == 'onehot':
                if reference['binary']:
                    reported = line.rsplit('(', 1)[1].rstrip(')\n').split(', ')
                    truncated = reported[-1] == '...'
                    displayed = set(reported[:-1] if truncated else reported)
                    assert displayed <= reference['binary']
                    assert len(displayed) == min(3, len(reference['binary']))
                    assert truncated == (len(reference['binary']) > 3)
                else:
                    assert 'all descriptors collapse to a constant' in line
            else:
                assert 'not defined for classification' in line
            continue
        status = ('FAILED' if value >= low else 'UNCLEAR' if value >= high else 'PASSED') if classification else (
            'FAILED' if value <= low else 'UNCLEAR' if value <= high else 'PASSED')
        assert f'{label}: {status}, {metric} = {value:.2},' in line, (label, value, status, line)
    if classification:
        acc, f1, mcc = reference['leverage']
        assert (f'Leverage validation : Accuracy = {acc:.4g}, F1 score = {f1:.4g}, MCC = {mcc:.4g}; '
                f"{reference['holdout_count']}/{reference['pool_size']} training-pool rows held out") in lines[5]
    else:
        assert 'Sorted 5-fold CV' in lines[5]
        values = re.findall(r'(?:R2|MAE|RMSE) = (\[[^\]]+\])', lines[5])
        assert len(values) == 3
        for actual, expected in zip(values, reference['sorted']):
            assert ast.literal_eval(actual) == [float(f'{value:.2f}') for value in expected]


# VERIFY tests
@pytest.mark.parametrize(
    "test_job",
    [
        ("clas"),  # test for clasification
        ("standard"),  # standard test
        ("standard_cmd"),  # standard test with command line
    ],
)
def test_VERIFY(test_job):
    # leave the folders as they were initially to run a different batch of tests
    if os.path.exists(path_verify):
        shutil.rmtree(path_verify)
        # remove DAT and CSV files generated by VERIFY
        dat_files = glob.glob("*.dat")
        for dat_file in dat_files:
            if "VERIFY" in dat_file:
                os.remove(dat_file)

    if test_job == "clas":  # rename folders to use in classification
        # rename the regression GENERATE folder
        filepath_reg = Path(path_main) / "GENERATE"
        filepath_reg.rename(Path(path_main) / "GENERATE_reg")
        # rename the classification GENERATE folder
        filepath = Path(path_main) / "GENERATE_clas"
        filepath.rename(Path(path_main) / "GENERATE")

    else:  # in case the clas test fails and the ending rename doesn't happen
        if os.path.exists(Path(path_main) / "GENERATE_reg"):
            # rename the classification GENERATE folder
            filepath = Path(path_main) / "GENERATE"
            filepath.rename(Path(path_main) / "GENERATE_clas")
            # rename the regression GENERATE folder
            filepath_reg = Path(path_main) / "GENERATE_reg"
            filepath_reg.rename(Path(path_main) / "GENERATE")

    # runs the program with the different tests
    if test_job == "standard_cmd":
        cmd_robert = [
            sys.executable,
            "-m",
            "robert",
            "--verify",
            # all_models defaults to True now (see the design discussion in generate.py) -
            # this test asserts against the single-best-model VERIFY_data.dat, not per-model
            # files, so it's pinned to the old behavior
            "--all_models",
            "False",
        ]

        subprocess.run(cmd_robert, check=True)

    else:
        verify_kwargs = {"all_models": False}

        verify(**verify_kwargs)

    # check that the DAT file is created
    assert not os.path.exists(os.path.join(path_main, "VERIFY_data.dat"))
    outfile = open(os.path.join(path_verify, "VERIFY_data.dat"), "r")
    outlines = outfile.readlines()
    outfile.close()
    assert "ROBERT v" in outlines[0]
    results_line, start_reading = False, False
    for i, line in enumerate(outlines):
        if (
            "------- Starting model with PFI filter " in line
        ):  # focus on the PFI since there is an unclear test
            start_reading = True
        if start_reading:
            if ("Results of flawed models, unscored baselines and sorted cross-validation:" in line
                    or (test_job == "clas" and "Results of flawed models, unscored baselines and leverage validation:" in line)):
                results_line = True
                reference = _independent_verification(Path(path_main) / 'GENERATE/Best_model/PFI')
                _assert_verification(outlines[i+1:i+7], reference, test_job == 'clas')
                break
    assert results_line

    # check that the verify plots and DAT file are created
    assert len(glob.glob(os.path.join(path_verify, "*.png"))) == 2
    assert len(glob.glob(os.path.join(path_verify, "*.dat"))) == 1

    if test_job == "clas":  # rename folders back to their original names
        # rename the classification GENERATE folder
        filepath = Path(path_main) / "GENERATE"
        filepath.rename(Path(path_main) / "GENERATE_clas")
        # rename the regression GENERATE folder
        filepath_reg = Path(path_main) / "GENERATE_reg"
        filepath_reg.rename(Path(path_main) / "GENERATE")
