#!/usr/bin/env python

######################################################.
# 	        Testing GENERATE with pytest 	         #
######################################################.

import os
import sys
import glob
import math
import ast
import json
import re
import pytest
import shutil
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from robert.generate import generate
from robert.curate import curate

# saves the working directory (os.path.join keeps paths valid on Windows and Linux)
path_main = os.getcwd()
path_generate = os.path.join(path_main, "GENERATE")


# Seed-0 regression references for CV-only CURATE, the adopted RF/NN objectives,
# and automatic model/task PFI policies. Rechecked by reloading the saved model
# parameters and databases, rather than deriving expectations during pytest.
# Pairs are No_PFI / PFI; retain the former 5% or 0.02 numerical tolerance.
EXPECTED_OBJECTIVES = {
    "reduced": {"RF": (0.570924, 0.570924)},
    "reduced_cmd": {"RF": (0.570924, 0.570924)},
    "reduced_noPFI": {"RF": (0.570924, None)},
    "reduced_PFImax": {"RF": (0.570924, 0.608823)},
    "reduced_kfold": {"RF": (0.505953, 0.505953)},
    "reduced_gp": {"GP": (1.015071, 0.741002)},
    "reduced_adab": {"ADAB": (0.566471, 0.460717)},
    "reduced_clas": {"RF": (0.372368, 0.480411)},
    "standard": {
        "RF": (0.388087, 0.370765),
        "GB": (0.508506, 0.484677),
        "NN": (0.318343, 0.285190),
        "MVL": (0.379831, 0.379831),
    },
}
EXPECTED_PFI_DESCRIPTORS = {
    "reduced": {"RF": ["x10", "x2", "x5", "x7", "x9"]},
    "reduced_cmd": {"RF": ["x10", "x2", "x5", "x7", "x9"]},
    "reduced_PFImax": {"RF": ["x10"]},
    "reduced_kfold": {"RF": ["x10", "x2", "x5", "x7", "x9"]},
    "reduced_gp": {"GP": ["Csub-Csub", "x10", "x11", "x5", "x7", "x9"]},
    "reduced_adab": {"ADAB": ["x7"]},
    "reduced_clas": {"RF": ["x1", "x10", "x5", "x6", "x8", "x9"]},
    "standard": {
        "RF": ["x10"], "GB": ["x10"],
        "NN": ["Csub-Csub", "x10", "x5", "x7", "x9", "ynoise"],
    },
}


def _read_best_model_pair(best_dir):
    """Load the params CSV and its *_db.csv pair; glob order is filesystem-dependent."""
    paths = glob.glob(os.path.join(best_dir, "*.csv"))
    assert len(paths) == 2
    db_paths = [p for p in paths if os.path.basename(p).endswith("_db.csv")]
    params_paths = [p for p in paths if p not in db_paths]
    assert len(db_paths) == 1 and len(params_paths) == 1
    return pd.read_csv(params_paths[0], encoding="utf-8"), pd.read_csv(
        db_paths[0], encoding="utf-8"
    )


def _saved_value(value):
    """Both JSON and Python literals occur in the historical CSV format."""
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def _assert_logged_metric(log, prefix, expected):
    matches = re.findall(re.escape(prefix) + r"\s*([-+\d.eE]+)", log)
    assert len(matches) == 1, prefix
    # BO uses two significant digits; PFI uses two decimal places.
    assert math.isclose(float(matches[0]), expected, rel_tol=0.05, abs_tol=0.02)


def _assert_mvl_candidates(database, candidates, tolerance, kfold, repeats):
    """Independently refit every finalist, then apply the documented size rule.

    BLAS/LAPACK differences can change the bounded search's proposal path for
    correlated descriptors. Require the exact winner of its verified candidates,
    rather than a descriptor list observed on only one operating system.
    """
    pool = database.loc[database.Set.ne('Test')]
    y = pool.Target_values.to_numpy()
    for candidate in candidates:
        X = StandardScaler().fit_transform(pool[candidate['columns']])
        predictions = np.empty((len(y), repeats))
        for repeat in range(repeats):
            for fit, hold in KFold(kfold, shuffle=True, random_state=repeat).split(X):
                predictions[hold, repeat] = LinearRegression().fit(X[fit], y[fit]).predict(X[hold])
        ordinary = root_mean_squared_error(np.repeat(y, repeats), predictions.ravel())
        order = np.argsort(y, kind='stable')
        folds = list(KFold(kfold, shuffle=False).split(X))
        boundary = []
        for fit, hold in (folds[0], folds[-1]):
            fit, hold = order[fit], order[hold]
            predicted = LinearRegression().fit(X[fit], y[fit]).predict(X[hold])
            boundary.append(root_mean_squared_error(y[hold], predicted))
        assert candidate['loss'] == pytest.approx((ordinary + max(boundary))/2, rel=1e-10, abs=1e-12)
    best_loss = min(candidate['loss'] for candidate in candidates)
    eligible = [row for row in candidates if row['loss'] <= best_loss * (1 + tolerance)]
    winner = sorted(eligible, key=lambda row: (len(row['columns']), row['loss'], row['columns']))[0]
    return winner['columns']


# GENERATE tests
@pytest.mark.parametrize(
    "test_job",
    [
        ("reduced"),  # test with less models and partition sizes
        ("reduced_cmd"),  # reduced test through cmd line
        ("reduced_noPFI"),  # test to disable the PFI analysis
        ("reduced_PFImax"),  # test to select the number of PFI features
        ("reduced_kfold"),  # test with different kfold and repetitions
        (
            "reduced_gp"
        ),  # test for other GP model (important since PFI filter gives different results compared to standard)
        (
            "reduced_adab"
        ),  # test for other GP model (important since PFI filter tries to discard all the descriptors)
        ("reduced_clas"),  # test for clasification models
        ("standard"),  # standard test
    ],
)
def test_GENERATE(test_job):
    # leave the folders as they were initially to run a different batch of tests
    if os.path.exists(path_generate):
        shutil.rmtree(path_generate)
        # remove DAT and CSV files generated by GENERATE
        dat_files = glob.glob("*.dat")
        for dat_file in dat_files:
            if "GENERATE" in dat_file:
                os.remove(dat_file)
    if test_job == "reduced_clas" and os.path.exists(
        os.path.join(path_main, "GENERATE_clas")
    ):
        shutil.rmtree(os.path.join(path_main, "GENERATE_clas"))

    # Make the GENERATE module tests usable on their own as well as after CURATE.
    if not Path(path_main, "CURATE/Robert_example_CURATE.csv").is_file():
        curate(csv_name=str(Path(path_main, "tests/Robert_example.csv")),
               y="Target_values", names="Name", discard=["xtest"])

    # runs the program with the different tests
    if test_job == "reduced_clas":
        csv_name = os.path.join("tests", "Robert_example_clas.csv")
    else:
        csv_name = os.path.join("CURATE", "Robert_example_CURATE.csv")

    if test_job == "reduced_cmd":
        cmd_robert = [
            sys.executable,
            "-m",
            "robert",
            "--generate",
            "--csv_name",
            csv_name,
            "--y",
            "Target_values",
            "--model",
            "[RF]",
            "--init_points",
            "1",
            "--n_iter",
            "1",
        ]
        subprocess.run(cmd_robert, check=True)
    else:
        generate_kwargs = {"generate": True, "csv_name": csv_name, "y": "Target_values"}
        if test_job != "standard":
            # add model
            if test_job not in ["reduced_gp", "reduced_adab"]:
                generate_kwargs["model"] = ["RF"]
            elif test_job == "reduced_gp":
                generate_kwargs["model"] = ["GP"]
            elif test_job == "reduced_adab":
                generate_kwargs["model"] = ["Adab"]

            # adjust cmd for tests
            if test_job == "reduced_noPFI":
                generate_kwargs["pfi_filter"] = False
            elif test_job == "reduced_PFImax":
                generate_kwargs["pfi_max"] = 1
            elif test_job == "reduced_kfold":
                generate_kwargs["kfold"] = 10
                generate_kwargs["repeat_kfolds"] = 5
            elif test_job in ["reduced_clas"]:
                generate_kwargs["type"] = "clas"

            generate_kwargs["init_points"] = 1
            generate_kwargs["n_iter"] = 1

        else:  # needed to define the variables, change if default options change
            generate_kwargs["model"] = ["RF", "GB", "NN", "MVL"]
            generate_kwargs["init_points"] = 2
            generate_kwargs["n_iter"] = 2

        generate(**generate_kwargs)

    output = Path(path_generate)
    log = (output / "GENERATE_data.dat").read_text(encoding="utf-8")
    assert log.startswith("ROBERT v")
    assert "Starting BO-based hyperoptimization" in log
    assert not Path(path_main, "GENERATE_data.dat").exists()
    source = pd.read_csv(Path(path_main) / csv_name)
    metadata = {"Name", "Target_values", "Set"}
    assert "- 37 datapoints" in log
    assert f"- {len(set(source) - metadata)} accepted descriptors" in log
    assert f"- {1 + ('Set' in source)} ignored descriptors" in log
    assert "- 0 discarded descriptors" in log
    if "Set" in source:
        assert "Reusing the saved Set partition" in log
        expected_membership = source.set_index("Name").Set.sort_index()
    else:
        expected_membership = None
    kfold, repeats = (10, 5) if test_job == "reduced_kfold" else (5, 10)
    runtime = json.loads((output / "reproducibility.json").read_text())
    assert (runtime["seed"], runtime["kfold"], runtime["repeat_kfolds"]) == (0, kfold, repeats)

    models = ["RF"] if test_job == "reduced_cmd" else [m.upper() for m in generate_kwargs["model"]]
    variants = ["No_PFI"] if test_job == "reduced_noPFI" else ["No_PFI", "PFI"]
    selections = {}
    fitted_params = {}
    for index, model in enumerate(models, 1):
        assert f"- {index}/{len(models)} - ML model: {model}" in log
    if "RF" in models:
        assert "RF uses W055: 60% ordinary CV, 20% boundary/leverage validation" in log
    if "NN" in models:
        assert "NN uses 60% ordinary CV, 20% boundary/leverage validation" in log
    if set(models) - {"RF", "NN"}:
        assert f"1. 50% = RMSE from a {repeats}x repeated {kfold}-fold CV" in log
        assert f"2. 50% = RMSE from the bottom or top (worst performing) fold in a sorted {kfold}-fold CV" in log
    for variant in variants:
        folder = output / "Raw_data" / variant
        assert len(list(folder.glob("*.csv"))) == 2*len(models)
        scores = {}
        for model in models:
            stem = model + ("_PFI" if variant == "PFI" else "")
            params_frame = pd.read_csv(folder / (stem + ".csv"))
            assert len(params_frame) == 1
            required = {"model", "type", "kfold", "repeat_kfolds", "seed", "error_type",
                        "y", "names", "X_descriptors", "params", "split"}
            assert required <= set(params_frame)
            params = params_frame.iloc[0]
            database = pd.read_csv(folder / (stem + "_db.csv"))
            descriptors = _saved_value(params.X_descriptors)
            assert descriptors and len(set(descriptors)) == len(descriptors)
            assert set(descriptors) <= set(database.columns) - {"Name", "Target_values", "Set"}
            assert params.model == model
            assert params.type == ("clas" if test_job == "reduced_clas" else "reg")
            assert (params.seed, params.kfold, params.repeat_kfolds) == (0, kfold, repeats)
            assert (params.y, params.names) == ("Target_values", "Name")
            model_params = _saved_value(params.params)
            assert isinstance(model_params, dict)

            model_csv = Path(path_main, f"CURATE/Robert_example_CURATE_{model}.csv")
            model_source = (pd.read_csv(model_csv) if model_csv.is_file() and
                            test_job != "reduced_clas" else source)
            expected_columns = sorted(set(model_source) - metadata)
            expected_columns += [column for column in model_source if column in metadata]
            if "Set" not in expected_columns:
                expected_columns.append("Set")
            assert list(database.columns) == expected_columns
            expected_rows = model_source.sort_values("Name", kind="stable").reset_index(drop=True)
            pd.testing.assert_frame_equal(
                database.drop(columns="Set"),
                expected_rows.loc[:, database.columns.drop("Set")],
                check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
            if test_job in ("reduced", "reduced_cmd"):
                assert database.Set.head(5).tolist() == ["Training", "Training", "Training", "Test", "Test"]
                assert database.Target_values.head(5).tolist() == pytest.approx(
                    [1.854766065, 2.034511341, 0.860667495, 1.026447198, 0.952469022],
                    rel=1e-5, abs=1e-8)
            assert database.Set.isin(["Training", "Test"]).all()
            assert database.Set.value_counts().to_dict() == {"Training": 30, "Test": 7}
            membership = database.set_index("Name").Set.sort_index()
            if expected_membership is None:
                expected_membership = membership
            pd.testing.assert_series_equal(membership, expected_membership)
            metric = "mcc" if test_job == "reduced_clas" else "rmse"
            assert params.error_type == metric
            assert f"combined_{metric}" in params_frame
            assert math.isfinite(params[f"combined_{metric}"])
            scores[model] = params[f"combined_{metric}"]
            expected = EXPECTED_OBJECTIVES[test_job][model][variant == "PFI"]
            assert math.isclose(scores[model], expected, rel_tol=0.05, abs_tol=0.02), (test_job, model, variant)
            if metric == "rmse":
                assert params.combined_rmse >= 0
            else:
                assert -1 <= params.combined_mcc <= 1
            assert params["split"].upper() == ("STRATIFIED" if metric == "mcc" else "EVEN")
            if variant == "No_PFI":
                selections[model] = descriptors
                fitted_params[model] = model_params
                if model == "MVL":
                    assert set(descriptors) <= set(model_source) - metadata
                    prefix = f"o Combined {metric.upper()} for MVL (no BO needed) (no PFI filter):"
                else:
                    assert descriptors == sorted(set(model_source) - metadata)
                    prefix = f"o Best combined {metric.upper()} (target) found in BO for {model} (no PFI filter):"
            else:
                audit = json.loads((folder / f"{model}_pfi_selection.json").read_text())
                if model == 'MVL':
                    assert audit['mode'] == 'validate'
                    assert descriptors == _assert_mvl_candidates(
                        database, audit['candidates'], audit['tolerance'], kfold, repeats)
                else:
                    assert descriptors == EXPECTED_PFI_DESCRIPTORS[test_job][model]
                assert set(descriptors) <= set(selections[model])
                assert descriptors == [column for column in selections[model] if column in descriptors]
                assert model_params == fitted_params[model]
                if test_job == "reduced_PFImax":
                    assert len(descriptors) == 1
                assert audit["selected_columns"] == descriptors
                assert audit["base_columns"] == selections[model]
                assert audit["retune_budget"] == 0
                prefix = f"o Combined {metric.upper()} for {model} (with PFI filter):"
            _assert_logged_metric(log, prefix, scores[model])
        best_params, best_db = _read_best_model_pair(output / "Best_model" / variant)
        best_model = best_params.model.iloc[0]
        assert best_model in models
        optimum = min(scores.values()) if metric == "rmse" else max(scores.values())
        assert best_params[f"combined_{metric}"].iloc[0] == pytest.approx(optimum, abs=1e-12)
        best_stem = best_model + ("_PFI" if variant == "PFI" else "")
        pd.testing.assert_frame_equal(best_params, pd.read_csv(folder / f"{best_stem}.csv"))
        pd.testing.assert_frame_equal(best_db, pd.read_csv(folder / f"{best_stem}_db.csv"))
        chosen = _saved_value(best_params.X_descriptors.iloc[0])
        assert set(chosen) <= set(best_db.columns)
        assert (output / "Raw_data" / f"Heatmap_ML_models_{variant}.png").is_file()
    if test_job == "reduced_noPFI":
        assert not (output / "Raw_data/PFI").exists()
        assert not (output / "Raw_data/Heatmap_ML_models_PFI.png").exists()
    if "MVL" in models:
        trace = json.loads((output / "Raw_data/No_PFI/MVL_search.json").read_text())
        assert 1 <= len(trace["screened"]) <= 256
        assert 1 <= len(trace["evaluated"]) <= 8
        assert trace["selected"] == selections["MVL"]
        mvl_database = pd.read_csv(output / 'Raw_data/No_PFI/MVL_db.csv')
        assert trace['selected'] == _assert_mvl_candidates(
            mvl_database, trace['evaluated'], trace['tolerance'], kfold, repeats)
    if test_job == "reduced_clas":
        output.rename(Path(path_main) / "GENERATE_clas")
