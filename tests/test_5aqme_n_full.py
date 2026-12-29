#!/usr/bin/env python

######################################################.
# 	          Testing AQME with pytest   	         #
######################################################.

import os
import re
import sys
import glob
import json
import pytest
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
import pandas as pd

# saves the working directory
path_main = os.getcwd()
path_aqme = os.path.join(path_main, "AQME")
test_data = Path(__file__).resolve().parent
repository_root = test_data.parent


@contextmanager
def aqme_test_workspace():
    """Run an integration case under tests and remove its outputs on exit."""
    previous_directory = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="aqme-workflow-", dir=test_data) as directory:
        workspace = Path(directory)
        try:
            os.chdir(workspace)
            yield workspace
        finally:
            os.chdir(previous_directory)


@pytest.fixture
def aqme_workspace():
    with aqme_test_workspace() as workspace:
        yield workspace


def _section_b_scores(report_text):
    """
    Map linked Section B headings to their scores and any legacy score image.
    Current score bars are HTML elements, so their image field is None.
    """
    pattern = (
        r'>([^<>]{2,45})</a>(?:</span>|</u>)(?: &nbsp;|&nbsp;<span[^>]*>)'
        r'\(([-0-9.]+ / [0-9])(?: &nbsp;<img src="[^"]*report/(score_w_[0-9_]+\.jpg))?'
    )
    return {label: (score, image or None) for label, score, image in re.findall(pattern, report_text)}


def _regenerate_report_and_check(test_job, path_main):
    """
    Deletes the PDF/debug report artifacts the subprocess run above already left behind and
    regenerates them by calling report() directly, in-process, to retain the standalone
    Python REPORT protocol alongside CLI execution. Reuse the actual scientific artifacts
    produced by the workflow (the former test_8report.py assessed the same two datasets).
    """
    from checkml.report import report

    for report_file in [
        "CheckML_report_No_PFI.pdf",
        "CheckML_report_PFI.pdf",
        "report_debug_No_PFI.txt",
        "report_debug_PFI.txt",
    ]:
        file_path = os.path.join(path_main, report_file)
        if os.path.exists(file_path):
            os.remove(file_path)

    # all_models defaults to True now, but the VERIFY/PREDICT folders being reused here were
    # built by the subprocess run with --all_models False (see cmd_robert above), so this must
    # match or REPORT would look for per-model VERIFY_{model}_data.dat files that don't exist
    report(debug_report=True, all_models=False)

    assert os.path.exists(os.path.join(path_main, "CheckML_report_No_PFI.pdf"))
    assert os.path.exists(os.path.join(path_main, "CheckML_report_PFI.pdf"))

    with open(os.path.join(path_main, "report_debug_No_PFI.txt"), "r", encoding="utf-8") as f:
        debug_lines = f.readlines()
    debug_text = "".join(debug_lines)

    assert "Section A. CheckML Score" in debug_text

    # Score panels are drawn as vectors on page one, including an explicit
    # unavailable boundary panel for classification.
    import pymupdf
    with pymupdf.open(Path(path_main) / 'CheckML_report_No_PFI.pdf') as pdf:
        first_page = pdf[0].get_text()
    assert 'Interpolation' in first_page and 'Boundary robustness' in first_page
    assert first_page.count('SUB-SCORES') == (1 if test_job == 'full_clas' else 2)
    if test_job == "full_clas":
        assert 'Not applicable (classification)' in first_page
        assert "Boundary robustness" in debug_text
        assert "Disabled in classification problems" in debug_text
        # no boundary robustness items in Section B for classification
        assert "1. Top 20% (High)" not in debug_text
        assert "1a. Predictions" not in _section_b_scores(debug_text)
    else:
        assert first_page.count('TOTAL') == 2
        assert "Boundary robustness" in debug_text
        assert "1. Top 20% (High)" in debug_text
        assert "2. Bottom 20% (Low)" in debug_text


# AQME and full workflow tests
@pytest.mark.parametrize(
    "test_job",
    [
        ("full_workflow"),  # test for a full workflow
        ("full_workflow_test"),  # test for a full workflow with test
        ("full_clas"),  # test for a full workflow in classification
        ("full_clas_test"),  # test for a full workflow in classification with test
        ("aqme"),  # test for a full workflow starting from AQME
        ("2smiles_columns"),  # test for a full workflow with 2 columns for SMILES
    ],
)
def test_AQME(test_job, aqme_workspace):
    path_main = str(aqme_workspace)
    path_aqme = os.path.join(path_main, "AQME")

    # runs the program with the different tests
    if test_job in ["full_workflow", "full_workflow_test"]:
        y_var = "Target_values"
        csv_var = str(test_data / "Robert_example.csv")

    elif test_job in ["full_clas", "full_clas_test"]:
        y_var = "Target_values"
        csv_var = str(test_data / "Robert_example_clas.csv")

    elif test_job == "aqme":
        y_var = "solub"
        # for AQME-ROBERT workflows, the CSV file must be in the working dir
        shutil.copy(test_data / "solubility.csv", aqme_workspace / "solubility.csv")
        csv_var = "solubility.csv"

    elif test_job == "2smiles_columns":
        y_var = "solub"
        # for AQME-ROBERT workflows, the CSV file must be in the working dir
        shutil.copy(
            test_data / "solubility_solvent.csv",
            aqme_workspace / "solubility_solvent.csv",
        )
        csv_var = "solubility_solvent.csv"

    cmd_robert = [
        sys.executable,
        "-m",
        "robert",
        "--csv_name",
        csv_var,
        "--y",
        y_var,
        "--init_points",
        "1",
        "--n_iter",
        "1",
        "--model",
        "['RF']",
        "--pfi_epochs",
        "1",
        "--debug_report",
        "True",
        # all_models defaults to True now (see the design discussion in generate.py) - these
        # tests assert against the generic CheckML_report_No_PFI.pdf/PFI.pdf filenames, not the
        # per-model ones all_models produces (CheckML_report_RF_No_PFI.pdf, ...), so it's
        # pinned to the old single-best-model behavior
        "--all_models",
        "False",
    ]

    if test_job in [
        "full_workflow",
        "full_workflow_test",
        "full_clas",
        "full_clas_test",
    ]:
        cmd_robert = cmd_robert + ["--names", "Name"]

    if test_job in ["full_workflow", "full_workflow_test"]:
        cmd_robert = cmd_robert + ["--discard", "['xtest']"]

    if test_job == "full_workflow_test":
        cmd_robert = cmd_robert + ["--csv_test", str(test_data / "Robert_example_test.csv")]

    if test_job == "full_clas_test":
        cmd_robert = cmd_robert + ["--csv_test", str(test_data / "Robert_example_clas_test.csv")]

    if test_job in ["full_clas", "full_clas_test"]:
        cmd_robert = cmd_robert + ["--type", "clas"]

    if test_job == "aqme":
        cmd_robert = cmd_robert + [
            "--aqme",
            "--qdescp_keywords",
            "--qdescp_atoms ['C'] --sample 5",
            "--alpha",
            "0.5",
        ]

    if test_job == "2smiles_columns":
        cmd_robert = cmd_robert + ["--aqme", "--alpha", "0.5"]

    subprocess_environment = os.environ.copy()
    subprocess_environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(repository_root), subprocess_environment.get("PYTHONPATH", "")])
    )
    subprocess.run(
        cmd_robert, cwd=aqme_workspace, env=subprocess_environment, check=True
    )

    # check that all the plots, CSV and DAT files are created
    # find CheckML_report_No_PFI.pdf and CheckML_report_PFI.pdf
    assert os.path.exists(f"{path_main}/CheckML_report_No_PFI.pdf")
    assert os.path.exists(f"{path_main}/CheckML_report_PFI.pdf")

    # CURATE folder
    if (
        test_job != "aqme"
    ):  # in AQME, there are too many descriptors so the Pearson heatmap doesn't show
        assert len(glob.glob(f"{path_main}/CURATE/*.png")) == 1
    assert len(glob.glob(f"{path_main}/CURATE/*.dat")) == 1
    # Keep the original three modeling CSV checks separate from the replicate
    # audit and the newly exported regression screening pool.
    curate_csvs = [path for path in glob.glob(f"{path_main}/CURATE/*.csv")
                   if Path(path).name not in {"replicates.csv", "screening_pool.csv"}]
    assert len(curate_csvs) == 3
    if test_job not in ["full_clas", "full_clas_test"]:
        pool = pd.read_csv(Path(path_main) / "CURATE/screening_pool.csv")
        info = json.loads((Path(path_main) / "CURATE/screening_pool.json").read_text(encoding="utf-8"))
        assert info["protocol"] == "screening_pool_v1"
        assert pool[info["names"]].is_unique
        curated = pd.read_csv(next((Path(path_main) / "CURATE").glob("*_CURATE.csv")))
        # Additional candidates must reuse the curated observations, targets,
        # descriptors and saved test membership without changing their values.
        # CURATE sorts rows, so compare observations by their stable identifiers.
        aligned_pool = pool.set_index(info["names"], drop=False).loc[curated[info["names"]]].reset_index(drop=True)
        pd.testing.assert_frame_equal(aligned_pool.loc[:, curated.columns], curated)

    # GENERATE folder
    folders_gen = ["No_PFI", "PFI"]
    for folder in folders_gen:
        csv_amount = glob.glob(f"{path_main}/GENERATE/Raw_data/{folder}/*.csv")
        assert len(csv_amount) == 2
        best_amount = glob.glob(f"{path_main}/GENERATE/Best_model/{folder}/*.csv")
        assert len(best_amount) == 2

    # VERIFY folder
    assert len(glob.glob(f"{path_main}/VERIFY/*.png")) == 2
    assert len(glob.glob(f"{path_main}/VERIFY/*.dat")) == 1

    # Score panels are now vector elements in the PDF, rather than extra radar PNGs.
    # Keep checking all native prediction/diagnostic plots for both PFI variants.
    if test_job in ["full_clas", "full_clas_test"]:
        assert len(glob.glob(f"{path_main}/PREDICT/*.png")) == 12
    else:
        assert len(glob.glob(f"{path_main}/PREDICT/*.png")) == 24
    assert len(glob.glob(f"{path_main}/PREDICT/*.dat")) == 1

    if test_job == "full_clas_test":
        assert (
            len(glob.glob(f"{path_main}/PREDICT/csv_test/*.csv")) == 2
        )  # 2 extra CSV files for the test set
        assert (
            len(glob.glob(f"{path_main}/PREDICT/csv_test/*.png")) == 2
        )  # 2 extra PNG for test confusion matrices
    elif test_job == "full_workflow_test":
        assert (
            len(glob.glob(f"{path_main}/PREDICT/csv_test/*.csv")) == 2
        )  # 2 extra CSV files for the test set
        assert (
            len(glob.glob(f"{path_main}/PREDICT/csv_test/*.png")) == 2
        )  # 2 extra PNG for predictions ± SD
    else:
        prediction_csvs = [
            path for path in glob.glob(f"{path_main}/PREDICT/*.csv")
            if not os.path.basename(path).startswith("Results_boundary_williams_")
        ]
        williams_csvs = glob.glob(
            f"{path_main}/PREDICT/Results_boundary_williams_*.csv"
        )
        assert len(prediction_csvs) == 2
        assert len(williams_csvs) == (0 if test_job in ["full_clas", "full_clas_test"] else 2)

    if test_job == "aqme":
        assert os.path.exists(f"{path_main}/AQME-ROBERT_interpret_solubility.csv")
        db_aqme = pd.read_csv(f"{path_main}/AQME-ROBERT_interpret_solubility.csv")
        descps = ["code_name", "solub", "HOMO", "C_Partial charge", "C_Buried volume"]
        for descp in descps:
            assert descp in db_aqme.columns
        assert "smiles" in db_aqme.columns
        assert "C_DBSTEP_Vbur" not in db_aqme.columns

        outfile = open(f"{path_aqme}/AQME_data.dat", "r")
        outlines = outfile.readlines()
        outfile.close()
        assert "ROBERT v" in outlines[0]
        assert os.path.exists(f"{path_aqme}/CSEARCH")
        assert os.path.exists(f"{path_aqme}/QDESCP")
        assert len(glob.glob(f"{path_aqme}/*.csv")) == 0
        assert {Path(path).name for path in glob.glob(f"{path_aqme}/*.dat")} == {
            "AQME_data.dat", "CSEARCH_data.dat", "CMIN_data.dat", "QDESCP_data.dat",
        }

    if test_job == "2smiles_columns":
        assert os.path.exists(
            f"{path_main}/AQME-ROBERT_interpret_solubility_solvent.csv"
        )
        db_aqme = pd.read_csv(
            f"{path_main}/AQME-ROBERT_interpret_solubility_solvent.csv"
        )
        descps_2smiles = [
            "code_name",
            "smiles_sub",
            "smiles_solvent",
            "solub",
            "HOMO_sub",
            "C_Partial charge_sub",
            "HOMO_solvent",
        ]
        for descp in descps_2smiles:
            assert descp in db_aqme.columns

    # find important parts in CheckML_report
    outfile = open(f"{path_main}/report_debug_No_PFI.txt", "r")
    outlines = outfile.readlines()
    outfile.close()

    find_heatmap, find_verify = 0, 0
    find_shap, find_pfi, find_outliers = 0, 0, 0
    find_results_reg, find_results_test_clas = 0, 0
    find_results_test_clas, find_test, find_results_external = 0, 0, 0

    for line in outlines:
        if "Heatmap_ML_models_No_PFI.png" in line:
            find_heatmap += 1
        if "VERIFY_tests_RF_No_PFI.png" in line:
            find_verify += 1
        if "SHAP_RF_No_PFI.png" in line:
            find_shap += 1
        if "PFI_RF_No_PFI.png" in line:
            find_pfi += 1
        if "Outliers_RF_No_PFI.png" in line:
            find_outliers += 1
        if "Results_RF_No_PFI.png" in line:
            find_results_reg += 1
        if "Results_RF_No_PFI_test.png" in line:
            find_results_test_clas += 1
        if "Results_RF_No_PFI_external.png" in line:  # name in clas
            find_results_external += 1
        elif "CV_variability_RF_No_PFI_external.png" in line:  # name in reg
            find_results_external += 1
        if "External test metrics" in line:
            find_test += 1

    # more specific tests to check content from the CheckML score section
    if test_job in ["full_workflow", "full_clas"]:
        # Totals are vector PDF text now, rather than encoded raster filenames.
        structured = json.loads((Path(path_main) / 'PREDICT/evaluation_results.json').read_text(encoding='utf-8'))
        result = structured['models']['best']['No PFI']
        score_interpolation = [f"{result['score_interpolation']:.1f}"]
        score_boundary = ([f"{result['score_boundary']:.1f}"] if result['model_type'] == 'reg' else [])
        points_desc = []
        import pymupdf
        with pymupdf.open(Path(path_main) / 'CheckML_report_No_PFI.pdf') as pdf:
            first_page = pdf[0].get_text()
        ml_model_count, partition_count, metrics_train_count, metrics_test_count = (
            0,
            0,
            0,
            0,
        )
        (
            flawed_models,
            pred_ability,
            pred_test_ability,
            train_val_gap_models,
            cv_sd_models,
            cv_vs_test_models,
        ) = [], [], [], [], [], []
        # boundary robustness items (1a-1c, 2a-2c, 3) - several of them share a line of the
        # debug report, so they're read from the whole text instead of line by line
        section_b = _section_b_scores("".join(outlines))

        predict_graphs, flawed_image, cv_sd_image = False, False, False
        y_distrib_image, pearson_pred_image = False, False
        find_severe_red = False
        find_moder_correl, find_moder_y_dist = False, False

        for i, line in enumerate(outlines):
            if "Model = RF" in line:
                ml_model_count += 1
            if "CV:test = 81:19" in line:
                partition_count += 1
            # "Points = 37 (CV: 30, test: 7)&nbsp;&nbsp;·&nbsp;&nbsp;Descript. = 11" - appends the
            # CV (train+validation) points and the number of descriptors
            points_match = re.search(r"Points = \d+ \(CV: (\d+), test: \d+\).*Descript\. = (\d+)", line)
            if points_match:
                points_desc.extend(points_match.groups())
            if "Results_RF_No_PFI.png" in line:
                predict_graphs = True
            # the R2 of the CV predictions is shown as Q2 (see the abbreviations section)
            if re.search(r"10x 5-fold CV : Q<sup(?: [^>]*)?>2</sup> = ", line):
                metrics_train_count += 1
            if re.search(r"Test : R<sup(?: [^>]*)?>2</sup> = ", line):
                metrics_test_count += 1
            # interpolation
            if '1. Model vs "flawed" models</a>' in line:
                flawed_models.append(line)
            if (
                "VERIFY/VERIFY_tests_RF_No_PFI.png" in line
                or "VERIFY\\VERIFY_tests_RF_No_PFI.png" in line
            ):
                flawed_image = True
            if "2. CV predictions of the model</a>" in line:
                pred_ability.append(line)
            if "3. Test set predictions</a>" in line:
                pred_test_ability.append(line)
            if "4. Train vs validation gap</a>" in line:
                train_val_gap_models.append(line)
            if "5. CV vs test consistency</a>" in line:
                cv_vs_test_models.append(line)
            if "6. Prediction stability</a>" in line:
                cv_sd_models.append(line)
            if (
                "PREDICT/CV_variability_RF_No_PFI.png" in line
                or "PREDICT\\CV_variability_RF_No_PFI.png" in line
            ):
                cv_sd_image = True
            # others
            if "y_distribution_RF_No_PFI.png" in line:
                y_distrib_image = True
            if "Pearson_heatmap_RF_No_PFI.png" in line:
                pearson_pred_image = True
            # warnings are listed (all of them, never truncated) as cards on the results
            # summary page (page 2, see print_summary_page() in report.py): the card's
            # "SEVERE WARNING"/"MODERATE WARNING" label sits on the line right before its text
            if (
                "Failing required tests (Section B.1)" in line
                and "SEVERE WARNING" in outlines[i - 1]
            ):
                find_severe_red = True
            if (
                "Moderately correlated features (Section D)" in line
                and "MODERATE WARNING" in outlines[i - 1]
            ):
                find_moder_correl = True
            if (
                "Slightly uneven y distribution (Section C)" in line
                and "MODERATE WARNING" in outlines[i - 1]
            ):
                find_moder_y_dist = True
            if "How to predict new values with these models?" in line:
                break

        if test_job == "full_workflow":
            # model summary, checkml score, predict graphs and model metrics
            # NOTE: report_debug_{suffix}.txt now holds a SINGLE model/suffix's report (one
            # PDF per suffix - see report.py's "generate one PDF per model (No PFI / PFI)"
            # loop), not a combined No_PFI+PFI report like before 2.2.0 - so every field below
            # that used to be checked as a [0]/[1] pair (one per model) now appears exactly
            # once. The only field that legitimately has 2 entries is robert_score, since each
            # single-suffix report still shows 2 columns (Interpolation/Boundary robustness)
            # CV-only curation and the adopted RF objective select five descriptors.
            # Independent saved-model sklearn fits reproduce the approved five-seed
            # y-shuffle mean (0.7324176898346861), giving a -4.4 flawed-model penalty:
            # -4.4 + 0 + 0 + 2 + 2 + 2 = 1.6. Scoring thresholds are unchanged.
            assert score_interpolation[0] == "1.6"
            assert first_page.count("TOTAL") == 2
            assert score_boundary[0] == "0.0"
            assert "Boundary robustness" in first_page
            assert ml_model_count == 1
            assert partition_count == 1
            assert points_desc[0] == "30"
            assert points_desc[1] == "5"
            assert predict_graphs
            assert metrics_train_count == 1
            assert metrics_test_count == 1
            # advanced analysis, flawed models section 1
            assert "-4.4 / 0" in flawed_models[0]
            assert flawed_image
            # advanced analysis, predictive ability section 2
            assert "0.0 / 2" in pred_ability[0]
            assert 'aria-label="0.0 out of 2"' in pred_ability[0]
            # advanced analysis, predictive ability of external test set, item 3 (scaled RMSE
            # 18.8% gives 1.1 points, the R2 penalty for a test R2 of 0.47 takes them away)
            assert "0.0 / 2" in pred_test_ability[0]
            assert 'aria-label="0.0 out of 2"' in pred_test_ability[0]
            # advanced analysis, train vs validation gap, item 4
            assert "2.0 / 2" in train_val_gap_models[0]
            assert 'aria-label="2.0 out of 2"' in train_val_gap_models[0]
            # advanced analysis, CV vs test consistency, item 5
            assert "2.0 / 2" in cv_vs_test_models[0]
            assert 'aria-label="2.0 out of 2"' in cv_vs_test_models[0]
            # advanced analysis, prediction stability, item 6
            assert "2.0 / 2" in cv_sd_models[0]
            assert 'aria-label="2.0 out of 2"' in cv_sd_models[0]
            assert cv_sd_image
            # advanced analysis, boundary robustness: 1. Top 20% (High) and 2. Bottom 20%
            # (Low), each with a) predictions (0-2), b) Spearman rank (0-1) and c) degradation
            # ratio (0-1), plus 3. applicability domain (0-2)
            for side in ("1", "2"):
                assert section_b[f"{side}a. Predictions"] == ("0.0 / 2", None)
                assert section_b[f"{side}b. Spearman rank"] == ("0.0 / 1", None)
                assert section_b[f"{side}c. Degradation ratio"] == ("0.0 / 1", None)
            assert section_b["3. Applic. domain (leverage)"] == ("0.0 / 2", None)
            # y distribution and Pearson images
            assert y_distrib_image
            assert pearson_pred_image
            # warnings
            assert find_severe_red
            assert find_moder_y_dist

            _regenerate_report_and_check(test_job, path_main)

        elif test_job == "full_clas":
            # model summary, checkml score, predict graphs and model metrics
            # (see the NOTE above the full_workflow block: report_debug_{suffix}.txt now
            # holds a single model/suffix's report, so every field below appears once.
            # Unlike full_workflow, robert_score here has only 1 entry: classification
            # has no Boundary robustness score - see docs/CheckML/score.rst - so Section A
            # only ever renders the Interpolation column, with the right column left empty
            # rather than stretched. Classification's B.2/B.3a/B.3b/B.3c/B.3d are now
            # homogenized to the same 0-2-point structure as regression (see score.rst) -
            # items 2/3 used to go up to 3 points with different MCC thresholds)
            # Two optimization trials can choose a weak classifier. Preserve the
            # exact assessment and its weak-prediction warnings: do not require
            # high predictive accuracy from this small search budget.
            assert score_interpolation[0] == "5.3"
            assert len(score_interpolation) == 1
            assert "Not applicable (classification)" in first_page
            assert ml_model_count == 1
            assert points_desc[0] == "30"
            assert points_desc[1] == "6"
            # advanced analysis, flawed models section 1
            assert "0.0 / 0" in flawed_models[0]
            assert flawed_image
            # advanced analysis, predictive ability section 2
            assert "0.0 / 2" in pred_ability[0]
            assert 'aria-label="0.0 out of 2"' in pred_ability[0]
            # advanced analysis, predictive ability of external test set, item 3
            assert "0.0 / 2" in pred_test_ability[0]
            assert 'aria-label="0.0 out of 2"' in pred_test_ability[0]
            # advanced analysis, train vs validation gap, item 4 (new for classification -
            # homogenizes with regression, which already had this item)
            assert "2.0 / 2" in train_val_gap_models[0]
            assert 'aria-label="2.0 out of 2"' in train_val_gap_models[0]
            # advanced analysis, CV vs test consistency, item 5
            assert "2.0 / 2" in cv_vs_test_models[0]
            assert 'aria-label="2.0 out of 2"' in cv_vs_test_models[0]
            assert "1.3 / 2" in cv_sd_models[0]
            assert 'aria-label="1.3 out of 2"' in cv_sd_models[0]
            # no boundary robustness sub-items for classification (no sub-item 1 to check)
            assert not score_boundary
            assert "1a. Predictions" not in section_b
            # y distribution and Pearson images
            assert y_distrib_image
            assert pearson_pred_image
            # warnings
            assert not find_severe_red
            assert find_moder_correl
            assert 'Weak CV predictions (Section B.2)' in ''.join(outlines)
            assert 'Weak test-set predictions (Section B.3)' in ''.join(outlines)

            _regenerate_report_and_check(test_job, path_main)

    if test_job in ["full_workflow", "full_workflow_test", "aqme", "2smiles_columns"]:
        assert find_outliers > 0
        assert find_results_reg > 0
        assert find_results_test_clas == 0
    else:
        assert find_outliers == 0
        assert find_results_reg == 0
        assert find_results_test_clas > 0

    if test_job in ["full_workflow_test", "full_clas_test"]:
        assert find_test > 0
        assert find_results_external > 0
        if test_job == "full_clas_test":
            assert find_results_test_clas > 0
        else:
            assert find_results_test_clas == 0
    else:
        assert find_test == 0
        assert find_results_external == 0

    # common to all reports
    assert find_heatmap > 0
    assert find_verify > 0
    assert find_shap > 0
    assert find_pfi > 0



def test_aqme_multismiles_denovo_n_full_columns():
    """
    Regression test for ROBERT's own multi-SMILES-column stitching logic
    (robert.aqme.aqme.run_csearch_qdescp), covering the 'denovo' and 'full' descriptor
    levels. The slow, real test_AQME[2smiles_columns] test above only exercises the
    'interpret' level (AQME's default) through a full xtb-based workflow - this test locks in
    that smiles_sub/smiles_solvent survive the other two levels too, without paying for real
    xtb/CSEARCH calculations for every level: what's actually being tested here is ROBERT's
    own merge/suffix/concat logic that stitches the per-SMILES-column AQME outputs back
    together, not AQME's own descriptor generation (already covered elsewhere).

    Uses its own scratch subfolder (cleaned up at the end) instead of pytest's tmp_path
    fixture, matching the rest of this file's convention of working relative to path_main.
    """
    import robert.aqme as robert_aqme_mod

    work_dir = os.path.join(path_main, "_multismiles_scratch")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir)

    csv_path = os.path.join(work_dir, "multismiles.csv")
    pd.DataFrame({
        "code_name": ["mol_1", "mol_2"],
        "solub": [0.5, 0.7],
        "smiles_sub": ["CCO", "CCC"],
        "smiles_solvent": ["O", "CCO"],
    }).to_csv(csv_path, index=False)

    def fake_run_aqme(self, command, extra_keywords):
        # stands in for the real AQME subprocess call (which would run CSEARCH + xTB) -
        # fabricates the per-SMILES-column QDESCP output (code_name, SMILES, one descriptor)
        # that a real run would produce for a standard single-SMILES-column CSV
        input_idx = command.index("--input")
        input_csv = command[input_idx + 1]
        input_df = pd.read_csv(input_csv)
        basename = os.path.splitext(input_csv)[0]
        out = input_df[["code_name", "SMILES"]].copy()
        out["HOMO"] = [1.0, 2.0][: len(out)]
        for level in ("full", "denovo", "interpret"):
            out.to_csv(f"AQME-ROBERT_{level}_{basename}.csv", index=False)

    orig_run_aqme = robert_aqme_mod.aqme.run_aqme
    orig_init_aqme = robert_aqme_mod.aqme.init_aqme
    robert_aqme_mod.aqme.run_aqme = fake_run_aqme
    robert_aqme_mod.aqme.init_aqme = lambda self: None  # skip the "is AQME installed" check
    try:
        os.chdir(work_dir)
        for descp_lvl in ("denovo", "interpret", "full"):
            robert_aqme_mod.aqme(
                y="solub", names="code_name", csv_name="multismiles.csv",
                descp_lvl=descp_lvl, nprocs=2,
            )
            final_path = os.path.join(work_dir, f"AQME-ROBERT_{descp_lvl}_multismiles.csv")
            assert os.path.exists(final_path)
            df_final = pd.read_csv(final_path)
            assert "solub" in df_final.columns
            assert "smiles_sub" in df_final.columns
            assert "smiles_solvent" in df_final.columns
            assert "HOMO_sub" in df_final.columns
            assert "HOMO_solvent" in df_final.columns
    finally:
        os.chdir(path_main)
        robert_aqme_mod.aqme.run_aqme = orig_run_aqme
        robert_aqme_mod.aqme.init_aqme = orig_init_aqme
        shutil.rmtree(work_dir, ignore_errors=True)


def test_AQME_missing_smiles(capsys, monkeypatch):
    # the program must stop before running any AQME job if a SMILES is missing
    from robert.aqme import aqme
    # This input-validation test must not require optional molecular software.
    monkeypatch.setattr(aqme, 'init_aqme', lambda self: None)

    path_scratch = os.path.join(path_main, "scratch_missing_smiles")
    if os.path.exists(path_scratch):
        shutil.rmtree(path_scratch)
    os.makedirs(path_scratch)

    try:
        df = pd.read_csv(f"{path_main}/tests/solubility.csv")
        df.loc[2, "smiles"] = None  # row 4 of the CSV (header is line 1)
        df.to_csv(os.path.join(path_scratch, "solubility_missing.csv"), index=False)

        os.chdir(path_scratch)
        with pytest.raises(RuntimeError):
            aqme(csv_name="solubility_missing.csv", y="solub")

        assert "empty values in row(s) 4" in capsys.readouterr().out
        assert not os.path.exists(os.path.join(path_scratch, 'AQME'))
        assert len(glob.glob(f"{path_scratch}/**/*.sdf", recursive=True)) == 0
    finally:
        os.chdir(path_main)
        shutil.rmtree(path_scratch, ignore_errors=True)


def test_REPORT_classification_single_repeat_kfold():
    """
    Regression test for a crash (KeyError: 'cv_sd_score_No PFI') in adv_cv_sd() when building
    Section B's "Prediction stability" item. In classification, cv_sd_score_{suffix} is only
    populated once the "MCC coefficient of variation (10 repeats)" line is found in PREDICT's
    log, which itself is only printed when there's more than one CV repeat (see predict_utils.py:
    y_pred_train_all.shape[1] > 1). --repeat_kfolds 1 (a non-standard CV setup, already flagged
    elsewhere as score_available=False) never prints that line, so the key was never set - and
    the one place reading it used a raw dict access instead of the .get(...,0) fallback every
    other facet in that same function already uses. Section B still renders its real metrics
    even when the overall score isn't available (see print_score()), so REPORT must not crash.
    """
    import numpy as np

    path_scratch = os.path.join(path_main, "scratch_clas_single_repeat")
    if os.path.exists(path_scratch):
        shutil.rmtree(path_scratch)
    os.makedirs(path_scratch)

    try:
        rng = np.random.default_rng(0)
        n = 40
        df = pd.DataFrame({
            "Name": [f"m{i}" for i in range(n)],
            "y": [0, 1] * (n // 2),
        })
        for i in range(6):
            df[f"x{i}"] = rng.normal(size=n)
        csv_path = os.path.join(path_scratch, "clas.csv")
        df.to_csv(csv_path, index=False)

        os.chdir(path_scratch)
        from robert.curate import curate
        from robert.generate import generate
        from robert.verify import verify
        from robert.predict import predict
        from checkml.report import report

        curate(y="y", names="Name", csv_name="clas.csv", type="clas")
        generate(
            y="y", names="Name", csv_name="clas.csv", type="clas", model=["RF"],
            repeat_kfolds=1, init_points=1, n_iter=1, pfi_epochs=1, all_models=False,
        )
        verify(all_models=False)
        predict(all_models=False)
        report(debug_report=True, all_models=False)  # must not raise

        assert os.path.exists(os.path.join(path_scratch, "CheckML_report_No_PFI.pdf"))
        with open(os.path.join(path_scratch, "report_debug_No_PFI.txt"), encoding="utf-8") as f:
            debug_content = f.read()
        assert "Traceback (most recent call last)" not in debug_content
        assert "6. Prediction stability" in debug_content
        import pymupdf

        for suffix in ("No_PFI", "PFI"):
            with pymupdf.open(os.path.join(path_scratch, f"CheckML_report_{suffix}.pdf")) as pdf:
                first_page = pdf[0].get_text()
                for text in ("Model metrics", "MCC", "Accuracy", "F1",
                             "Not applicable (classification)", "CV-test split diagnostic",
                             "Scores are indicative", "User-defined cross-validation"):
                    assert text in first_page
                assert "1 \u00d7 5-fold CV" in first_page
                assert "Section B, right" not in first_page
                assert "Warnings" in pdf[1].get_text()
    finally:
        os.chdir(path_main)
        shutil.rmtree(path_scratch, ignore_errors=True)


def test_REPORT_pfi_filter_false_does_not_crash():
    """
    Regression test for a crash (UnboundLocalError: cannot access local variable 'params_df')
    when --pfi_filter False is used. GENERATE never creates a Best_model/PFI folder in that
    case, but REPORT's per-model PDF loop unconditionally tried the 'PFI' suffix too -
    get_transparency() found no CSV there and crashed instead of skipping it, the same way it
    already skips PFI for CHECKML runs (see skip_pfi in report.py).
    """
    path_scratch = os.path.join(path_main, "scratch_pfi_filter_false")
    if os.path.exists(path_scratch):
        shutil.rmtree(path_scratch)
    os.makedirs(path_scratch)

    try:
        df = pd.read_csv("tests/Robert_example.csv")
        csv_path = os.path.join(path_scratch, "reg.csv")
        df.to_csv(csv_path, index=False)

        os.chdir(path_scratch)
        from robert.curate import curate
        from robert.generate import generate
        from robert.verify import verify
        from robert.predict import predict
        from checkml.report import report

        kwargs = dict(
            y="Target_values", names="Name", csv_name="reg.csv", discard=["xtest"],
            model=["RF"], init_points=1, n_iter=1, pfi_epochs=1, pfi_filter=False, all_models=False,
        )
        curate(**{k: v for k, v in kwargs.items() if k not in ("model","init_points","n_iter","pfi_epochs","pfi_filter","all_models")})
        generate(**kwargs)
        verify(all_models=False)
        predict(all_models=False)
        # report() builds its own args from these kwargs, independent of the generate() call
        # above - pfi_filter has to be passed again here too, or self.args.pfi_filter defaults
        # back to True and skip_pfi never kicks in, silently missing the exact bug this test
        # is supposed to catch
        report(debug_report=True, pfi_filter=False, all_models=False)  # must not raise

        assert os.path.exists(os.path.join(path_scratch, "CheckML_report_No_PFI.pdf"))
        assert not os.path.exists(os.path.join(path_scratch, "CheckML_report_PFI.pdf"))
        with open(os.path.join(path_scratch, "report_debug_No_PFI.txt"), encoding="utf-8") as f:
            debug_content = f.read()
        assert "Traceback (most recent call last)" not in debug_content
    finally:
        os.chdir(path_main)
        shutil.rmtree(path_scratch, ignore_errors=True)


def _workflow_fingerprint(path_main):
    """Everything a full ROBERT run produces that must not depend on the row/column order of the CSV"""
    result = {}
    for folder in ["No_PFI", "PFI"]:
        best = os.path.join(path_main, "GENERATE", "Best_model", folder)
        params_csv = [f for f in glob.glob(os.path.join(best, "*.csv")) if not f.endswith("_db.csv")][0]
        params = pd.read_csv(params_csv).iloc[0]
        db = pd.read_csv(glob.glob(os.path.join(best, "*_db.csv"))[0])
        result[f"{folder}_model"] = (params["model"], params["params"], params["X_descriptors"])
        result[f"{folder}_sets"] = dict(zip(db["Name"].astype(str), db["Set"]))
    for module, tags in [("GENERATE", ["combined", "RMSE"]),
                         ("VERIFY", ["y_mean", "y_shuffle", "onehot", "cluster", "Sorted"]),
                         ("PREDICT", ["10x 5-fold CV :", "Test :", "Sorted CV extremes", "Sorted CV training pools", "Applicability domain",
                                      "Spearman rank", "Degradation baseline"])]:
        with open(os.path.join(path_main, module, f"{module}_data.dat"), encoding="utf-8") as dat_file:
            result[module] = [line.strip() for line in dat_file if any(tag in line for tag in tags)
                              and "Time" not in line and "Command line" not in line]
    for suffix in ["No_PFI", "PFI"]:
        with open(os.path.join(path_main, f"report_debug_{suffix}.txt"), encoding="utf-8") as debug_file:
            result[f"scores_{suffix}"] = re.findall(r"(report/score_(?:w_)?[\d_]+\.jpg|\(-?[\d.]+ / \d)", debug_file.read())
    return result


def test_full_workflow_row_and_column_order_do_not_change_results():
    """
    The same database with its rows and columns shuffled must give exactly the same results
    through the whole workflow (CURATE -> GENERATE -> VERIFY -> PREDICT -> REPORT): ROBERT sorts
    rows by the names column and descriptors alphabetically when loading a database, so CV folds,
    train/test splits, hyperparameter search and scores can't depend on the order of the CSV.
    Robert_example.csv includes a categorical descriptor (x4), so CURATE's one-hot encoding is
    covered too
    """
    original = pd.read_csv(test_data / "Robert_example.csv")
    shuffled = original.sample(frac=1, random_state=7)
    columns = list(shuffled.columns)
    shuffled = shuffled[columns[::-1]]
    assert list(shuffled["Name"]) != list(original["Name"]) and list(shuffled.columns) != list(original.columns)

    fingerprints = []
    for df in [original, shuffled]:
        with aqme_test_workspace() as workspace:
            df.to_csv(workspace / "order_check.csv", index=False)
            cmd_robert = [sys.executable, "-m", "robert", "--csv_name", "order_check.csv", "--y", "Target_values",
                          "--names", "Name", "--discard", "['xtest']", "--model", "['RF']", "--init_points", "1",
                          "--n_iter", "1", "--pfi_epochs", "1", "--debug_report", "True", "--all_models", "False"]
            subprocess_environment = os.environ.copy()
            subprocess_environment["PYTHONPATH"] = os.pathsep.join(
                filter(None, [str(repository_root), subprocess_environment.get("PYTHONPATH", "")]))
            subprocess.run(cmd_robert, cwd=workspace, env=subprocess_environment, check=True)
            fingerprints.append(_workflow_fingerprint(str(workspace)))

    first, second = fingerprints
    assert first.keys() == second.keys()
    for key in first:
        assert first[key], f"nothing found for {key}"
        assert first[key] == second[key], f"{key} changes with the row/column order of the CSV"

