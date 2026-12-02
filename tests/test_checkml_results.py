"""CHECKML's results object: the scores, sub-scores, CV-Test diagnostic and warnings of the PDF,
read in Python right after the run and saved as CHECKML/checkml_results.json."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from robert.checkml import checkml

path_main = os.getcwd()
path_tests = Path(path_main) / "tests"


@pytest.fixture
def regression_run(tmp_path, monkeypatch):
    df = pd.concat([pd.read_csv(path_tests / f) for f in ("CheckML_train.csv", "CheckML_valid.csv")])
    df.drop(columns="Set").to_csv(tmp_path / "data.csv", index=False)
    monkeypatch.chdir(tmp_path)
    return checkml(csv_name="data.csv", names="Name", y="Target_values")


def test_the_results_are_on_the_object_and_in_the_json(regression_run):
    r = regression_run
    saved = json.loads(Path("CHECKML/checkml_results.json").read_text(encoding="utf-8"))
    main = saved["No PFI"]
    assert saved["schema_version"] == 1
    assert main["model_type"] == "reg" and main["model"] == "MVL" and main["robert_version"]
    assert r.score_interpolation == main["score_interpolation"]
    assert r.score_boundary == main["score_boundary"]
    for score in (r.score_interpolation, r.score_boundary):
        assert 0 <= score <= 10 and round(score, 1) == score
    assert r.subscores.flawed <= 0   # a penalty
    assert r.subscores.flawed == main["subscores"]["flawed"]
    # the boundary score is the sum of its sub-scores, as in the PDF's Section A
    s = r.subscores
    parts = (s.high_prediction, s.high_spearman, s.high_degradation, s.low_prediction,
             s.low_spearman, s.low_degradation, s.leverage)
    assert sum(parts) == pytest.approx(r.score_boundary, abs=0.15)
    assert [row["check"] for row in r.cv_test][0] == "Interpolation"
    assert {row["status"] for row in r.cv_test} <= {"Pass", "Unclear", "Warning", "N/A"}
    assert r.warnings.severe == main["warnings"]["severe"]
    assert Path(r.pdf).exists()


def test_a_user_defined_split_gives_no_score(tmp_path, monkeypatch):
    df = pd.concat([pd.read_csv(path_tests / f) for f in ("CheckML_train.csv", "CheckML_valid.csv")])
    df["Set"] = ["Test" if i % 5 == 0 else "Training" for i in range(len(df))]
    df.to_csv(tmp_path / "data.csv", index=False)
    monkeypatch.chdir(tmp_path)
    r = checkml(csv_name="data.csv", names="Name", y="Target_values")
    assert r.score_available is False
    assert r.score_interpolation is None and r.score_boundary is None
    assert r.results["No PFI"].score_unavailable_reason == "user_set"
