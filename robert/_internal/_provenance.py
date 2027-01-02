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


def record_feature_generation(csv_path, *, version, commands, workflow_command=None, options=None):
    """Bind the actual AQME invocation/version to its completed descriptor CSV."""
    csv_path = Path(csv_path)
    record = dict(schema_version=1, software='AQME', version=version,
                  file=csv_path.name, sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                  commands=commands, workflow_command=workflow_command, options=dict(options or {}))
    csv_path.with_suffix('.aqme_methods.json').write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return record


def find_feature_generation(csv_path):
    """Do not infer descriptor origins from an AQME-looking filename alone."""
    csv_path = Path(csv_path)
    try:
        record = json.loads(csv_path.with_suffix('.aqme_methods.json').read_text(encoding='utf-8'))
        if (isinstance(record, dict) and record.get('schema_version') == 1 and record.get('software') == 'AQME'
                and record.get('file') == csv_path.name
                and record.get('sha256') == hashlib.sha256(csv_path.read_bytes()).hexdigest()):
            return record
    except (OSError, ValueError, TypeError):
        pass
    return None


def record_curation(folder, *, version, options, initial_count, training_count, test_count,
                    feature_generation=None, selection=None):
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
    if feature_generation:
        record['feature_generation'] = feature_generation
    if selection:
        record['selection'] = selection
    (folder / "curation_methods.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def generation_record(owner, model, data):
    """Keep development-search settings with each selected model, including PFI copies."""
    from robert._version import ROBERT_VERSION
    args = owner.args
    record = dict(schema_version=1, robert_version=ROBERT_VERSION,
                  models=list(getattr(args, 'model', [model])), seed=args.seed,
                  kfold=args.kfold, repeat_kfolds=args.repeat_kfolds, split=args.split,
                  training_count=len(data['y_train']), test_count=len(data['y_test']))
    if model == 'MVL':
        record['method'] = ('bounded deterministic descriptor-subset search '
                            '(no estimator hyperparameter tuning)' if getattr(args, 'mvl_search', True)
                            else 'fixed ordinary least squares (no hyperparameter tuning)')
    else:
        from robert.utils import BO_hyperparams
        record.update(method='Bayesian optimization initialized by Latin hypercube sampling',
                      init_points=args.init_points, n_iter=args.n_iter,
                      search_space={name: dict(lower=bounds[0], upper=bounds[1],
                                              type='integer' if len(bounds) > 2 and bounds[2] is int else 'float',
                                              **({'step': bounds[3]} if len(bounds) > 3 else {}))
                                    for name, bounds in BO_hyperparams(model).items()})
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
        try:
            generation = json.loads(parameters.get('generation', 'null'))
        except (ValueError, TypeError):
            # Candidate manifests can pass through pandas' literal-dict format.
            generation = _literal(parameters.get('generation'))
        if isinstance(generation, dict) and generation.get('schema_version') == 1:
            metadata['generation'] = generation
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
            # Older GENERATE exports predate the embedded search record. Only
            # identify them as development runs when the GENERATE log exists;
            # standalone CheckML also writes parameter CSVs into GENERATE.
            if ('generation' not in metadata and (root / 'GENERATE/GENERATE_data.dat').is_file()
                    and not (root / 'CHECKML/CHECKML_data.dat').exists()
                    and parameters_path.resolve().is_relative_to((root / 'GENERATE').resolve())):
                metadata['generation'] = dict(
                    models=[parameters.get('model', 'not recorded')],
                    method='ROBERT development search (detailed search history not recorded)',
                    **{key: parameters.get(key) for key in ('seed', 'kfold', 'repeat_kfolds', 'split')},
                    training_count=metadata.get('cv_count'), test_count=metadata.get('test_count'))
    saved_curation = root / "CHECKML" / "curation_methods.json"
    if saved_curation.exists():
        metadata["curation"] = json.loads(saved_curation.read_text(encoding="utf-8"))
    return metadata, parameters
