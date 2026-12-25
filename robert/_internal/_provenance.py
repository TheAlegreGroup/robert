"""Selection provenance shared by CURATE and the independent CheckML package."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path


def _literal(value, default=None):
    if not isinstance(value, str):
        return value if value is not None else default
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return default


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _projection(rows, columns):
    """Match selected data independent of row/column order and numeric formatting."""
    def cell(value):
        try:
            return ("number", float(value))
        except (ValueError, TypeError):
            return ("text", str(value))
    return sorted(tuple(cell(row[column]) for column in columns) for row in rows)


def _same_data(left, right):
    if len(left) != len(right):
        return False
    for left_row, right_row in zip(left, right):
        for (left_kind, left_value), (right_kind, right_value) in zip(left_row, right_row):
            if left_kind != right_kind:
                return False
            if left_kind == "number":
                # pandas CSV read/write can change the last floating-point digit.
                if not math.isclose(left_value, right_value, rel_tol=1e-12, abs_tol=0):
                    return False
            elif left_value != right_value:
                return False
    return True


def find_curation(csv_path, columns, roots=()):
    """Only reuse provenance whose recorded CSV and evaluated data still match."""
    csv_path = Path(csv_path)
    folders = [folder for folder in dict.fromkeys([csv_path.parent, *map(Path, roots)])
               if (folder / "curation_methods.json").is_file()]
    if not folders:
        return None
    try:
        evaluated = _projection(_read_csv(csv_path), columns)
    except (OSError, KeyError, ValueError):
        return None
    for folder in folders:
        manifest = folder / "curation_methods.json"
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
            if record.get("schema_version") != 1:
                continue
            for entry in record.get("datasets", []):
                # Artifact paths are basenames, never arbitrary paths from JSON.
                if Path(entry["file"]).name != entry["file"]:
                    continue
                source = folder / entry["file"]
                if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
                    continue
                if _same_data(_projection(_read_csv(source), columns), evaluated):
                    return record
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def record_curation(folder, *, version, options, initial_count, training_count, test_count):
    """Record actual CURATE settings and bind them to its exported CSVs."""
    folder = Path(folder)
    record = {
        "schema_version": 1, "robert_version": version,
        "initial_descriptor_count": initial_count,
        "training_count": int(training_count), "test_count": int(test_count),
        "options": options,
        "datasets": [{"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                     for path in sorted(folder.glob("*_CURATE*.csv"))],
    }
    (folder / "curation_methods.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def load_evaluation_artifacts(root, *, parameters_path=None, metadata=None):
    """Read the saved evaluation settings/database without deserializing models."""
    root = Path(root)
    metadata = dict(metadata or {})
    if parameters_path is None:
        candidates = sorted((root / "GENERATE" / "Best_model" / "No_PFI").glob("*.csv"))
        candidates = [p for p in candidates if not p.name.endswith("_db.csv")]
        parameters_path = candidates[0] if len(candidates) == 1 else None
    parameters = {}
    if parameters_path is not None:
        parameters_path = Path(parameters_path)
        parameters = next(iter(_read_csv(parameters_path)), {})
        db = parameters_path.with_name(parameters_path.stem + "_db.csv")
        if db.exists():
            rows = _read_csv(db)
            metadata["entry_count"] = len(rows)
            if rows and "Set" in rows[0]:
                metadata["test_count"] = sum(row["Set"].strip().lower() == "test" for row in rows)
                metadata["cv_count"] = sum(row["Set"].strip().lower() in ("training", "cv") for row in rows)
            descriptors = _literal(parameters.get("X_descriptors"), [])
            columns = [parameters.get("names"), parameters.get("y"), *descriptors]
            curation = find_curation(db, columns, [root / "CURATE"])
            if curation:
                metadata["curation"] = curation
    saved_curation = root / "CHECKML" / "curation_methods.json"
    if saved_curation.exists():
        metadata["curation"] = json.loads(saved_curation.read_text(encoding="utf-8"))
    return metadata, parameters
