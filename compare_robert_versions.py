#!/usr/bin/env python
"""Compare genuine ROBERT 2.2.3 with a frozen copy of the local working tree.

Run with the Python environment used for ROBERT, for example:
    python compare_robert_versions.py C:\\data\\datasets --classify Boryl_DFT
    python compare_robert_versions.py C:\\data\\datasets --resume

Only --csv_name, --y and --names reach ROBERT; explicitly classified datasets
also receive --type clas. The first two CSV columns supply names and target.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from html import escape
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

VERSIONS = ('v223', 'update')
STAGES = ('CURATE', 'GENERATE', 'VERIFY', 'PREDICT')
PROTOCOL = 'comparison_protocol.json'
STATE = 'comparison_state.json'
OUTPUT_CSVS = {'comparison_summary.csv', 'comparison_all_scores.csv', 'comparison_execution_times.csv',
               'comparison_scores.csv', 'comparison_execution_time_pairs.csv'}
CACHED_EXPERIMENT = Path(tempfile.gettempdir()) / 'robert-version-comparison-c463e98928'
DEPENDENCIES = ('numpy', 'scipy', 'pandas', 'scikit-learn', 'shap',
                'bayesian-optimization', 'weasyprint', 'PySide6', 'PyMuPDF')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    for attempt in range(20):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.2)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def package_root(path):
    path = Path(path).expanduser().resolve()
    if (path / 'robert/__init__.py').is_file():
        return path
    if path.name == 'robert' and (path / '__init__.py').is_file():
        return path.parent
    raise ValueError(f'No robert package found in {path}')


def environment(python, source=None):
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.pop('COVERAGE_PROCESS_START', None)
    env.pop('COVERAGE_FILE', None)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
               PYTHONUNBUFFERED='1', QT_QPA_PLATFORM='offscreen', MPLBACKEND='Agg')
    if source is not None:
        env['PYTHONPATH'] = str(source)
    # Keep administrator/user worker ceilings and numerical settings intact.
    # A venv's native libraries can live in its base Conda environment.
    if os.name == 'nt':
        probe = subprocess.run([str(python), '-B', '-c', 'import sys; print(sys.base_prefix)'],
                               capture_output=True, text=True, check=True, env=env)
        native = Path(probe.stdout.strip()) / 'Library/bin'
        if native.is_dir():
            env.setdefault('WEASYPRINT_DLL_DIRECTORIES', str(native))
            env['PATH'] = str(native) + os.pathsep + env.get('PATH', '')
    return env


def probe(python, source, cwd):
    code = '''import json, pathlib, runpy, robert, importlib.metadata as m
from robert.argument_parser import var_dict
p=pathlib.Path(robert.__file__).resolve().parent
v=runpy.run_path(str(p/'_version.py'))['ROBERT_VERSION'] if (p/'_version.py').is_file() else __import__('robert.utils',fromlist=['robert_version']).robert_version
print('ROBERT_PROBE='+json.dumps(dict(module=str(p),source_version=v,distribution_version=m.version('robert'),defaults=var_dict,dependencies={name:m.version(name) for name in %r}),default=str))
''' % (DEPENDENCIES,)
    result = subprocess.run([str(python), '-B', '-c', code], cwd=cwd,
                            env=environment(python, source), capture_output=True,
                            text=True, encoding='utf-8', check=True)
    line = next((line for line in result.stdout.splitlines() if line.startswith('ROBERT_PROBE=')), None)
    if line is None:
        raise ValueError(f'Could not identify ROBERT in {python}: {result.stdout[-1000:]}')
    info = json.loads(line.split('=', 1)[1])
    if Path(info['module']).resolve() != (source / 'robert').resolve():
        raise ValueError(f'Wrong ROBERT imported: {info["module"]}')
    if not info['defaults']['all_models'] or not info['defaults']['pfi_filter']:
        raise ValueError('This comparison requires the standard all_models/PFI defaults.')
    return info


def copy_package(source, destination):
    if destination.resolve().is_relative_to((source / 'robert').resolve()):
        raise ValueError('Comparison output must be outside the source robert package directory.')
    shutil.copytree(source / 'robert', destination / 'robert',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))


def cache_published(args, destination, cwd):
    """Reuse the previous genuine pip installation; otherwise fetch one wheel."""
    if args.v223_source:
        source = package_root(args.v223_source)
        metadata = next(source.glob('robert-2.2.3.dist-info'), None)
        if metadata is None:
            raise ValueError('--v223-source must include the original robert-2.2.3.dist-info metadata.')
        copy_package(source, destination)
        shutil.copytree(metadata, destination / metadata.name)
        return dict(origin='previous frozen package', cache=str(source))
    executable = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    cached = Path(args.v223_python).expanduser().absolute() if args.v223_python else CACHED_EXPERIMENT / 'v223-env' / executable
    if cached.is_file():
        code = '''import json,pathlib,importlib.util,importlib.metadata as m
d=m.distribution('robert')
meta=next(pathlib.Path(d.locate_file(f)).parent for f in d.files if str(f).endswith('.dist-info/METADATA'))
print(json.dumps(dict(version=d.version,package=str(pathlib.Path(importlib.util.find_spec('robert').origin).parent),metadata=str(meta))))'''
        result = subprocess.run([str(cached), '-B', '-c', code], cwd=cwd,
                                env=environment(cached), capture_output=True, text=True,
                                encoding='utf-8', check=True)
        info = json.loads(result.stdout)
        if info['version'] != '2.2.3':
            raise ValueError(f'{cached} contains ROBERT {info["version"]}, expected 2.2.3.')
        copy_package(Path(info['package']).parent, destination)
        metadata = Path(info['metadata'])
        shutil.copytree(metadata, destination / metadata.name)
        return dict(origin='previous cached PyPI installation', cache=str(cached))
    if args.v223_python:
        raise ValueError(f'Published-version interpreter does not exist: {cached}')
    if args.offline:
        raise ValueError('Cached 2.2.3 is missing. Supply --v223-python, or omit --offline to download its wheel.')
    wheels = cwd / 'wheels'
    wheels.mkdir(exist_ok=True)
    print('Cached v2.2.3 not found; downloading the pinned PyPI wheel (no dependencies).', flush=True)
    subprocess.run([str(args.python), '-B', '-m', 'pip', 'download', '--no-deps',
                    '--only-binary=:all:', '--dest', str(wheels), 'robert==2.2.3'], check=True)
    wheel = next(wheels.glob('robert-2.2.3-*.whl'))
    with zipfile.ZipFile(wheel) as archive:
        for item in archive.infolist():
            parts = Path(item.filename).parts
            if not parts or (parts[0] != 'robert' and not parts[0].endswith('.dist-info')):
                continue
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Invalid wheel member path.')
            archive.extract(item, destination)
    return dict(origin='PyPI wheel', wheel=wheel.name, wheel_sha256=sha(wheel))


def describe_dataset(path, force_classification=False):
    import pandas as pd
    with path.open(encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader(stream), [])
    if len(set(header)) != len(header):
        raise ValueError(f'{path.name}: duplicate CSV column names.')
    frame = pd.read_csv(path)
    if len(frame.columns) < 3 or frame.empty or frame.iloc[:, :2].isna().any().any():
        raise ValueError(f'{path.name}: need names, target, descriptors and nonempty names/targets.')
    return dict(name=path.stem, filename=path.name, original=str(path.resolve()),
                sha256=sha(path), names=str(frame.columns[0]), y=str(frame.columns[1]),
                rows=len(frame), force_classification=force_classification)


def datasets(args):
    paths = sorted((p for p in args.datasets.iterdir() if p.is_file()
                    and p.suffix.lower() == '.csv' and p.name not in OUTPUT_CSVS), key=lambda p:p.name.casefold())
    if not paths:
        raise ValueError(f'No input CSV datasets in {args.datasets}')
    excluded = {Path(name).stem if name.lower().endswith('.csv') else name
                for name in getattr(args, 'exclude', [])}
    unknown_exclusions = excluded - {path.stem for path in paths}
    if unknown_exclusions:
        raise ValueError('Unknown exclusion dataset(s): ' + ', '.join(sorted(unknown_exclusions)))
    paths = [path for path in paths if path.stem not in excluded]
    if not paths:
        raise ValueError('At least one dataset must remain in the comparison.')
    forced = {Path(name).stem if name.lower().endswith('.csv') else name for name in args.classify}
    unknown = forced - {p.stem for p in paths} - excluded
    if unknown:
        raise ValueError('Unknown classification dataset(s): ' + ', '.join(sorted(unknown)))
    result, seen = [], set()
    for path in paths:
        if path.stem in ('.', '..') or path.stem.casefold() in seen:
            raise ValueError(f'Ambiguous dataset folder name: {path.name}')
        seen.add(path.stem.casefold())
        result.append(describe_dataset(path, path.stem in forced))
    return result


def refresh_plan(args, protocol):
    requested = {Path(name).stem if name.lower().endswith('.csv') else name
                 for name in getattr(args, 'refresh', [])}
    unknown = requested - {item['name'] for item in protocol['datasets']}
    if unknown:
        raise ValueError('Unknown refresh dataset(s): ' + ', '.join(sorted(unknown)))
    planned = {}
    for item in protocol['datasets']:
        if item['name'] not in requested:
            continue
        source = args.datasets / item['filename']
        if not source.is_file():
            source = Path(item['original'])
        new = describe_dataset(source, item['force_classification'])
        new.update(name=item['name'], filename=item['filename'])
        planned[item['name']] = new
    return planned


def exclusion_names(args, protocol):
    requested = {Path(name).stem if name.lower().endswith('.csv') else name
                 for name in getattr(args, 'exclude', [])}
    names = {item['name'] for item in protocol['datasets']}
    historical = {item['dataset']['name'] for item in protocol.get('excluded_datasets', [])}
    if requested - names - historical:
        raise ValueError('Unknown exclusion dataset(s): ' + ', '.join(sorted(requested - names - historical)))
    if not names - requested:
        raise ValueError('At least one dataset must remain in the comparison.')
    return requested


def exclude_results(root, protocol, removed):
    for item in removed:
        archives = {}
        for version in VERSIONS:
            folder = root / version / item['name']
            if folder.exists():
                archive = archive_attempt(root, folder, version, item, recreate=False)
                archives[version] = archive.relative_to(root).as_posix()
        protocol.setdefault('excluded_datasets', []).append(dict(time=now(), dataset=item,
            archived_attempts=archives))
        print(f'EXCLUDE {item["name"]}: previous outputs archived; omitted from runs and summary.', flush=True)


def ensure_idle(root, protocol):
    """Never refresh/archive inputs while another invocation has active jobs."""
    import psutil
    for item in protocol['datasets']:
        for version in VERSIONS:
            path = root / version / item['name'] / 'run.json'
            if not path.is_file():
                continue
            state = read_json(path)
            if state['status'] != 'running':
                continue
            try:
                process = psutil.Process(state['pid'])
                if abs(process.create_time() - state['process_created']) < .5:
                    raise ValueError(f'A workflow is still running: {version}/{item["name"]} '
                                     f'(PID {process.pid}). Let the current batch finish or stop it before resuming.')
            except psutil.NoSuchProcess:
                pass


def verified_consumed_input(root, item):
    """Recover stale preparation hashes only from two completed runtime records.

    A file edited between preparation and execution can have a stale protocol
    hash. CURATE records the bytes actually consumed. Never infer equivalence
    from matching current copies alone, and never accept changed target names.
    """
    digests = {sha(root / version / item['name'] / 'input.csv') for version in VERSIONS}
    if len(digests) != 1:
        return None
    digest = digests.pop()
    for version in VERSIONS:
        folder = root / version / item['name']
        state_path = folder / 'run.json'
        runtime_path = folder / 'CURATE/reproducibility.json'
        if not state_path.is_file() or not runtime_path.is_file():
            return None
        state = read_json(state_path)
        if state['status'] != 'completed' or read_json(runtime_path).get('input_sha256') != digest:
            return None
        command = state.get('command', [])
        for option, field in [('--names', 'names'), ('--y', 'y')]:
            if option not in command or command.index(option) + 1 >= len(command):
                return None
            if command[command.index(option) + 1] != item[field]:
                return None
    actual = describe_dataset(root / VERSIONS[0] / item['name'] / 'input.csv')
    if (actual['names'], actual['y']) != (item['names'], item['y']):
        return None
    return dict(item, sha256=digest, rows=actual['rows'])


def refresh_inputs(args, protocol, planned):
    """Preflight everything before archiving only explicitly selected datasets."""
    root = args.output
    reconciled = {}
    for item in protocol['datasets']:
        if item['name'] in planned:
            continue
        if any(sha(root / version / item['name'] / 'input.csv') != item['sha256'] for version in VERSIONS):
            actual = verified_consumed_input(root, item)
            if actual is None:
                raise ValueError(f'Copied input changed: {item["name"]}. '
                                 f'Use --resume --refresh "{item["name"]}" to explicitly rerun both versions.')
            reconciled[item['name']] = actual
    for index, previous in enumerate(protocol['datasets']):
        name = previous['name']
        if name in reconciled:
            actual = reconciled[name]
            protocol.setdefault('input_hash_reconciliations', []).append(dict(
                time=now(), dataset=name, old_sha256=previous['sha256'], actual_sha256=actual['sha256'],
                reason='Both completed CURATE runtime manifests verify the actual input bytes; names/target unchanged.'))
            protocol['datasets'][index] = actual
            print(f'VERIFIED {name}: both completed runs consumed the same current input; retaining results.', flush=True)
        if name not in planned:
            continue
        new = planned[name]
        archives = {}
        for version in VERSIONS:
            folder = root / version / name
            archive = archive_attempt(root, folder, version, previous)
            archives[version] = archive.relative_to(root).as_posix()
            shutil.copyfile(new['original'], folder / 'input.csv')
            if sha(folder / 'input.csv') != new['sha256']:
                raise ValueError(f'{name} changed again during refresh; finish editing and repeat --resume --refresh.')
        protocol.setdefault('dataset_refreshes', []).append(dict(time=now(), dataset=name,
            previous=previous, replacement=new, archived_attempts=archives))
        protocol['datasets'][index] = new
        print(f'REFRESH {name}: names={new["names"]!r}, target={new["y"]!r}; both versions will run again.', flush=True)


def command(python, item):
    # The copy has a fixed safe name: ROBERT rejects CSV filenames with spaces.
    args = [str(python), '-m', 'robert', '--csv_name', 'input.csv', '--y', item['y'], '--names', item['names']]
    return args + ['--type', 'clas'] if item['force_classification'] else args


def source_hashes(folder):
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}


def prepare(args):
    root = args.output
    protocol_path = root / PROTOCOL
    work = root / '.comparison'
    if args.resume:
        protocol = read_json(protocol_path if protocol_path.exists() else work / PROTOCOL)
        if protocol.get('schema_version') != 1 or 'driver_sha256' not in protocol:
            raise ValueError('This is an older/different comparison format. Select a new --output folder.')
        ensure_idle(root, protocol)
        # Recover an interruption during the last, atomic preparation moves.
        for version in VERSIONS:
            if not (root / version).exists() and (work / version).is_dir():
                (work / version).rename(root / version)
        if not protocol_path.exists():
            write_json(protocol_path, protocol)
        excluded = exclusion_names(args, protocol)
        removed = [item for item in protocol['datasets'] if item['name'] in excluded]
        selected = dict(protocol, datasets=[item for item in protocol['datasets'] if item['name'] not in excluded])
        refresh_names = {Path(name).stem if name.lower().endswith('.csv') else name
                         for name in getattr(args, 'refresh', [])}
        if refresh_names & excluded:
            raise ValueError('A dataset cannot be both refreshed and excluded.')
        if args.classify:
            requested = {Path(name).stem if name.lower().endswith('.csv') else name for name in args.classify}
            requested -= excluded | {row['dataset']['name'] for row in protocol.get('excluded_datasets', [])}
            if requested != {row['name'] for row in selected['datasets'] if row['force_classification']}:
                raise ValueError('Classification settings cannot change when resuming.')
        for version in VERSIONS:
            source = work / 'packages' / version
            if source_hashes(source) != protocol['versions'][version]['source_sha256']:
                raise ValueError(f'The frozen {version} package changed; use a new output directory.')
            current = probe(args.python, source, work)
            if current['dependencies'] != protocol['versions'][version]['dependencies']:
                raise ValueError('Scientific dependency versions changed since this comparison started.')
        refresh_inputs(args, selected, refresh_plan(args, selected))
        protocol = selected
        exclude_results(root, protocol, removed)
        protocol.setdefault('execution_history', []).append(dict(time=now(), jobs=args.jobs, python=str(args.python)))
        protocol['jobs'] = max(protocol['jobs'], args.jobs)
        write_json(protocol_path, protocol)
        write_json(work / PROTOCOL, protocol)
        return protocol
    existing = (PROTOCOL, STATE, 'v223', 'update', '.comparison', 'comparison_report.pdf',
                'comparison_report.md', 'comparison_all_scores.json', *OUTPUT_CSVS)
    if any((root / name).exists() for name in existing):
        raise ValueError('Comparison outputs already exist. Use --resume or choose a new --output directory.')
    items = datasets(args)
    source = package_root(args.update_source)
    root.mkdir(parents=True, exist_ok=True)
    # Failed dependency checks/downloads must leave no half-prepared batch.
    with tempfile.TemporaryDirectory(prefix='.robert-compare-prepare-', dir=root) as temporary:
        stage = Path(temporary)
        packages = stage / 'packages'
        packages.mkdir()
        published = packages / 'v223'
        published.mkdir()
        origin = cache_published(args, published, stage)
        copy_package(source, packages / 'update')
        versions = {}
        for version in VERSIONS:
            info = probe(args.python, packages / version, stage)
            if version == 'v223' and (info['source_version'] != '2.2.3' or info['distribution_version'] != '2.2.3'):
                raise ValueError('The published snapshot is not ROBERT 2.2.3.')
            info['source_sha256'] = source_hashes(packages / version)
            info['module'] = str(work / 'packages' / version / 'robert')
            versions[version] = info
        if versions['v223']['dependencies'] != versions['update']['dependencies']:
            raise ValueError('The two snapshots are not using identical scientific dependencies.')
        git = {}
        for key, options in [('commit', ['rev-parse','HEAD']), ('branch', ['branch','--show-current']), ('working_tree', ['status','--short'])]:
            result = (subprocess.run(['git', *options], cwd=source, capture_output=True, text=True,
                                    encoding='utf-8', errors='replace') if shutil.which('git') else None)
            git[key] = result.stdout.strip() if result is not None and result.returncode == 0 else None
        protocol = dict(schema_version=1, created=now(), datasets=items, versions=versions,
            published=origin, update_source=str(source), git=git, python=str(args.python),
            jobs=args.jobs, inherited_worker_ceiling=os.environ.get('ROBERT_MAX_ML_WORKERS'),
            options='Only --csv_name, --y, --names; explicitly classified datasets add --type clas. All modeling defaults retained.',
            timing='Native CURATE+GENERATE+VERIFY+PREDICT sum excludes REPORT. Wall time includes REPORT/startup and any retained-candidate assessment.')
        protocol['execution_history'] = [dict(time=now(), jobs=args.jobs, python=str(args.python))]
        protocol['driver_sha256'] = sha(Path(__file__))
        shutil.copyfile(Path(__file__), stage / 'compare_robert_versions.py')
        for version in VERSIONS:
            for item in items:
                folder = stage / version / item['name']
                folder.mkdir(parents=True)
                shutil.copyfile(item['original'], folder / 'input.csv')
                if sha(folder / 'input.csv') != item['sha256']:
                    raise ValueError(f'Input changed while preparing: {item["filename"]}')
        write_json(stage / PROTOCOL, protocol)
        if not stage.resolve().is_relative_to(root.resolve()) or work.resolve().parent != root.resolve():
            raise ValueError('Preparation output is outside the comparison directory.')
        stage.rename(work)
        for version in VERSIONS:
            (work / version).rename(root / version)
        write_json(protocol_path, protocol)
    return protocol


def pdf_score(text, label, required=True):
    match = re.search(re.escape(label) + r'[^A-Za-z0-9]{0,40}Score\s+(-?\d+(?:\.\d+)?|N/?A)', text)
    if not match:
        if required:
            raise ValueError(f'Missing {label} score in native PDF')
        return None
    return None if match[1].startswith('N') else float(match[1])


def inspect_run(folder):
    """Read actual PDFs/JSON and native model logs, not console duplicates."""
    import pandas as pd
    import pymupdf
    models, kinds = set(), set()
    for path in (folder / 'GENERATE/Raw_data/No_PFI').glob('*.csv'):
        if not path.stem.endswith('_db'):
            row = pd.read_csv(path).iloc[0]
            models.add(str(row['model']))
            kinds.add(str(row['type']))
    if len(models) != 4 or len(kinds) != 1:
        raise ValueError('The full default four-model workflow did not complete.')
    kind = kinds.pop()
    structured = folder / 'PREDICT/evaluation_results.json'
    official = read_json(structured)['models'] if structured.is_file() else {}
    scores, rendered = [], set()
    pdfs = sorted((folder / 'REPORT_models').glob('*.pdf'))
    for path in pdfs:
        match = re.fullmatch(r'[^_]+_report_(.+?)_(No_PFI|PFI)\.pdf', path.name)
        if not match:
            continue
        model, variant = match.groups()
        with pymupdf.open(path) as document:
            if len(document) < 5 or document.is_encrypted:
                raise ValueError(f'Invalid workflow report: {path}')
            text = document[0].get_text()
            interpolation = pdf_score(text, 'Interpolation')
            boundary = pdf_score(text, 'Boundary robustness', required=kind == 'reg')
        if any(value is not None and not 0 <= value <= 10 for value in (interpolation, boundary)):
            raise ValueError(f'Invalid score in {path}')
        record = dict(model=model, variant=variant, interpolation=interpolation, boundary=boundary,
                      pdf=path.relative_to(folder).as_posix(), pdf_sha256=sha(path),
                      source='native PDF Section A', selected=False)
        if model in official and variant.replace('_',' ') in official[model]:
            result = official[model][variant.replace('_',' ')]
            if (interpolation, boundary) != (result['score_interpolation'], result['score_boundary']):
                raise ValueError(f'PDF/JSON scores disagree: {path}')
            record['json_verified'] = True
        scores.append(record)
        rendered.add((model, variant))
    # A screened alternative can supply the final PDF for its algorithm. Native
    # models and losing alternatives remain available in the assessment JSON.
    covered = {(next((family for family in models if model == family or
                     (model.startswith(family+'-') and variant.replace('_',' ') in official.get(model, {}))), model), variant)
               for model, variant in rendered}
    if not {(model, variant) for model in models for variant in ('No_PFI','PFI')} <= covered:
        raise ValueError('One or more algorithm/PFI reports are missing.')
    # Any assessed model may be retained numerically without its own PDF.
    for model, variants in official.items():
        for variant, result in variants.items():
            key = model, variant.replace(' ', '_')
            if key not in rendered:
                scores.append(dict(model=model, variant=key[1], interpolation=result['score_interpolation'],
                    boundary=result['score_boundary'], pdf=None, pdf_sha256=None, source='assessment JSON', selected=False))
    retained = list(folder.glob('*_report_*.pdf'))
    if len(retained) > 1:
        raise ValueError('Expected at most one automatically retained overall-best PDF.')
    if retained:
        selected = next((r for r in scores if r['pdf'] and Path(r['pdf']).name == retained[0].name), None)
        if selected is None or selected['pdf_sha256'] != sha(retained[0]):
            raise ValueError('Retained overall-best PDF does not match an archived report.')
        selected['selected'] = True
    timing, evidence = {}, []
    for module in STAGES:
        logs = ([folder / module / f'{module}_data.dat'] if module in ('CURATE','GENERATE')
                else [folder / module / f'{module}_{model}_data.dat' for model in sorted(models)])
        total = 0.0
        for path in logs:
            values = re.findall(r'(?m)^Time ' + module + r':\s*([0-9]+(?:\.[0-9]+)?)\s+seconds\s*$',
                                path.read_text(encoding='utf-8', errors='replace'))
            if len(values) != 1:
                raise ValueError(f'Expected exactly one completed stage timing in {path}')
            total += float(values[0])
            evidence.append(dict(log=path.relative_to(folder).as_posix(), sha256=sha(path), seconds=float(values[0])))
        timing[module.lower() + '_seconds'] = round(total, 2)
    timing['stage_seconds'] = round(sum(timing.values()), 2)
    return dict(type=kind, scores=scores, timing=timing, timing_sources=evidence)


def stop_process(process):
    import psutil
    if process.poll() is not None:
        return
    try:
        tree = psutil.Process(process.pid).children(recursive=True) + [psutil.Process(process.pid)]
        for child in tree:
            try: child.terminate()
            except psutil.NoSuchProcess: pass
        _, survivors = psutil.wait_procs(tree, timeout=3)
        for child in survivors:
            try: child.kill()
            except psutil.NoSuchProcess: pass
    except psutil.NoSuchProcess:
        pass
    process.wait()


def archive_attempt(root, folder, version, item, recreate=True):
    """Keep failed/interrupted outputs; only move this comparison's own folder."""
    if (folder.resolve().parent != (root / version).resolve()
            or not folder.resolve().is_relative_to(root.resolve())):
        raise ValueError('Attempt folder is outside the comparison output.')
    destination = root / '.comparison/attempts' / version / item['name'] / str(time.time_ns())
    if not destination.resolve().is_relative_to(root.resolve()):
        raise ValueError('Attempt archive is outside the comparison output.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(destination)
    if recreate:
        folder.mkdir()
        shutil.copyfile(destination / 'input.csv', folder / 'input.csv')
    return destination


def run_all(args, protocol):
    import psutil
    root = args.output
    pending, runs, active = [], [], []
    for item in protocol['datasets']:
        for version in VERSIONS:
            folder = root / version / item['name']
            state = folder / 'run.json'
            if state.exists():
                previous = read_json(state)
                if previous['status'] == 'completed':
                    inspected = inspect_run(folder)
                    if inspected != previous['inspection']:
                        raise ValueError(f'Completed outputs changed: {folder}')
                    runs.append(previous)
                    continue
                if previous.get('status') == 'running':
                    try:
                        process = psutil.Process(previous['pid'])
                        if abs(process.create_time() - previous['process_created']) < .5:
                            raise ValueError(f'A workflow is still running (PID {process.pid}): {folder}')
                    except psutil.NoSuchProcess:
                        pass
                archive_attempt(root, folder, version, item)
            pending.append((item, version))
    if not pending:
        return runs
    envs = {version: environment(args.python, root / '.comparison/packages' / version) for version in VERSIONS}
    last_progress = last_save = 0
    try:
        while pending or active:
            changed = False
            while pending and len(active) < args.jobs:
                item, version = pending.pop(0)
                folder = root / version / item['name']
                argv = command(args.python, item)
                log = (folder / 'run.log').open('w', encoding='utf-8')
                started = time.monotonic()
                try:
                    process = subprocess.Popen(argv, cwd=folder, env=envs[version], stdin=subprocess.DEVNULL,
                                               stdout=log, stderr=subprocess.STDOUT)
                except BaseException:
                    log.close()
                    raise
                try:
                    created = psutil.Process(process.pid).create_time()
                except psutil.NoSuchProcess:
                    created = time.time()  # A failed child can exit before the PID probe.
                record = dict(version=version, dataset=item['name'], command=argv, status='running',
                    started=now(), pid=process.pid, process_created=created)
                active.append(dict(item=item, version=version, folder=folder, process=process,
                                   log=log, record=record, start=started))
                runs.append(record)
                write_json(folder / 'run.json', record)
                changed = True
                print(f'START {version:6} {item["name"]} (PID {process.pid})', flush=True)
            for job in list(active):
                code = job['process'].poll()
                if code is None: continue
                job['log'].close()
                record = job['record']
                record.update(returncode=code, finished=now(), wall_seconds=round(time.monotonic()-job['start'], 2))
                try:
                    if code:
                        raise ValueError(f'ROBERT exited with code {code}; see run.log')
                    record['inspection'] = inspect_run(job['folder'])
                    if record['inspection']['timing']['stage_seconds'] > record['wall_seconds'] + .1:
                        raise ValueError('Native stage times exceed measured workflow wall time.')
                    record['status'] = 'completed'
                except Exception as error:
                    record.update(status='failed', error=str(error))
                write_json(job['folder'] / 'run.json', record)
                active.remove(job)
                changed = True
                print(f'{record["status"].upper():9} {job["version"]:6} {job["item"]["name"]}: {record["wall_seconds"]:.1f} s', flush=True)
            if changed or time.monotonic() - last_save >= 30:
                write_json(root / STATE, dict(updated=now(), total=2*len(protocol['datasets']),
                    completed=sum(r['status']=='completed' for r in runs), pending=len(pending), runs=runs))
                last_save = time.monotonic()
            if time.monotonic() - last_progress >= 60:
                print(f'{sum(r["status"]=="completed" for r in runs)}/{2*len(protocol["datasets"])} complete; {len(active)} active; {len(pending)} queued.', flush=True)
                last_progress = time.monotonic()
            if active: time.sleep(1)
    finally:
        for job in active:
            stop_process(job['process'])
            job['log'].close()
            job['record'].update(status='interrupted', finished=now())
            write_json(job['folder'] / 'run.json', job['record'])
        write_json(root / STATE, dict(updated=now(), total=2*len(protocol['datasets']),
            completed=sum(r['status']=='completed' for r in runs), pending=len(pending), runs=runs))
    return runs


def summaries(root, protocol, runs):
    summary, all_scores, times = [], [], []
    for item in protocol['datasets']:
        row = dict(dataset=item['name'])
        for version in VERSIONS:
            run = next(r for r in runs if r['version']==version and r['dataset']==item['name'])
            selected = None
            if run['status'] == 'completed':
                inspection = run['inspection']
                selected = next((r for r in inspection['scores'] if r['selected']), None)
                for score in inspection['scores']:
                    all_scores.append(dict(version=version, dataset=item['name'], type=inspection['type'], **score))
                times.append(dict(version=version, dataset=item['name'], **inspection['timing'], wall_seconds=run['wall_seconds']))
            row.update({version+'_status':run['status'], version+'_type':run.get('inspection',{}).get('type'),
                version+'_model':f'{selected["model"]}/{selected["variant"]}' if selected else None,
                version+'_interpolation':selected['interpolation'] if selected else None,
                version+'_boundary':selected['boundary'] if selected else None,
                version+'_stage_seconds':run.get('inspection',{}).get('timing',{}).get('stage_seconds'),
                version+'_wall_seconds':run.get('wall_seconds')})
        for key in ('interpolation','boundary'):
            old, new = (row[version+'_'+key] for version in VERSIONS)
            row['delta_'+key] = round(new-old, 1) if old is not None and new is not None else None
        summary.append(row)
    write_csv(root / 'comparison_summary.csv', summary)
    if all_scores: write_csv(root / 'comparison_all_scores.csv', all_scores)
    if times: write_csv(root / 'comparison_execution_times.csv', times)
    write_json(root / 'comparison_all_scores.json', all_scores)
    return summary


def report_summary(root, protocol, rows, python=None):
    def fmt(value, digits=1):
        return 'N/A' if value is None else f'{value:.{digits}f}'
    def table(headers, values):
        return ('<table><thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'
                + ''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in values)+'</tbody></table>')
    scores = [[row['dataset'], row['v223_model'] or row['v223_status'], fmt(row['v223_interpolation']), fmt(row['v223_boundary']),
               row['update_model'] or row['update_status'], fmt(row['update_interpolation']), fmt(row['update_boundary']),
               fmt(row['delta_interpolation']), fmt(row['delta_boundary'])] for row in rows]
    timing = [[row['dataset'], fmt(row['v223_stage_seconds'],2), fmt(row['update_stage_seconds'],2),
               fmt(row['v223_wall_seconds'],2), fmt(row['update_wall_seconds'],2)] for row in rows]
    notes = [protocol['options'],
        'Each row uses the overall-best report retained automatically by that ROBERT run. I = interpolation; B = boundary robustness; scores are out of 10. Deltas are update minus v223. Classification has no B score.',
        f'Frozen updated source version: {protocol["versions"]["update"]["source_version"]}; commit: {protocol["git"]["commit"]}. The snapshot includes uncommitted changes present at preparation time.',
        'Both versions use the same Python executable and scientific dependencies. Package snapshots and hashes are preserved in .comparison/packages and comparison_protocol.json.',
        'Stage sum = CURATE + GENERATE + native-model VERIFY + native-model PREDICT. Shared summaries, nested candidate logs and exported alternative logs are excluded to avoid double counting.',
        'Wall time covers the whole CLI process, including REPORT, startup and extra MVL candidate assessment. Stage and wall times answer different questions; compare both.',
        f'Up to {protocol["jobs"]} workflows ran concurrently. These are elapsed times on this computer under its actual load, not controlled CPU benchmarks.',
        'N/A means unavailable or no report was selected. Failed/interrupted runs retain their logs; use --resume to retry them without rerunning completed workflows.',
        'comparison_execution_times.csv contains all four native stage times per run. comparison_all_scores.csv includes archived PDFs and additional numerical MVL alternatives.']
    for revision in protocol.get('report_refreshes', []):
        notes.insert(0, f'Report-only refresh {revision["version"]}/{revision["dataset"]} '
            f'({revision["time"]}): {revision["reason"]} '
            f'Report regeneration took {revision["wall_seconds"]:.2f} s and is recorded separately; '
            'the original four-stage and full-workflow times are retained. '
            f'Renderer snapshot: {revision["source_snapshot"]}.')
    for metric in ('interpolation','boundary'):
        deltas = [row['delta_'+metric] for row in rows if row['delta_'+metric] is not None
                  and row['v223_type'] == row['update_type']]
        if deltas:
            notes.insert(0, f'{metric.capitalize()}: {sum(v>0 for v in deltas)} improved, '
                f'{sum(v<0 for v in deltas)} decreased, {sum(v==0 for v in deltas)} tied; '
                f'mean paired change {sum(deltas)/len(deltas):+.2f} points (n={len(deltas)}).')
    paired = [row for row in rows if row['v223_status']==row['update_status']=='completed']
    if paired:
        old, new = (sum(row[version+'_stage_seconds'] for row in paired) for version in VERSIONS)
        notes.insert(0, f'Paired completed workflows: native stage totals {old/60:.2f} min (v223) '
            f'and {new/60:.2f} min (update). Totals sum individual durations, not the concurrent batch duration.')
    headers = ['Dataset','v223 model','I','B','update model','I','B','Delta I','Delta B']
    time_headers = ['Dataset','v223 stages (s)','update stages (s)','v223 wall (s)','update wall (s)']
    lines = ['# ROBERT 2.2.3 vs frozen local update', '', '| '+' | '.join(headers)+' |', '|'+ '|'.join(['---']*len(headers))+'|']
    lines += ['| '+' | '.join(row)+' |' for row in scores]
    lines += ['', '## Execution times', '', '| '+' | '.join(time_headers)+' |', '|'+ '|'.join(['---']*len(time_headers))+'|']
    lines += ['| '+' | '.join(row)+' |' for row in timing]
    lines += ['', '## Protocol', ''] + ['- '+note for note in notes]
    (root / 'comparison_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    # Configure the same native PDF runtime as the workflow before importing it.
    pdf_env = environment(python or protocol['python'])
    for key in ('WEASYPRINT_DLL_DIRECTORIES','PATH'):
        if key in pdf_env: os.environ[key] = pdf_env[key]
    from weasyprint import HTML, CSS
    html = ('<h1>ROBERT 2.2.3 vs frozen local update</h1>'+table(headers,scores)
            + '<h2>Execution times</h2>'+table(time_headers,timing)
            + '<h2>Protocol and interpretation</h2><ul>'+''.join('<li>'+escape(note)+'</li>' for note in notes)+'</ul>')
    HTML(string=html).write_pdf(root / 'comparison_report.pdf', stylesheets=[CSS(string='''
        @page{size:A4 landscape;margin:12mm}body{font-family:Arial,sans-serif;font-size:11px;line-height:1.35;color:#253343}
        h1{font-size:20px;color:#204569}h2{font-size:15px;color:#204569;margin-top:18px}table{width:100%;border-collapse:collapse;font-size:10px}
        td,th{padding:5px;border-bottom:1px solid #d5dee6;text-align:right}td:first-child,th:first-child{text-align:left}
        th{background:#e8eef5}tr{break-inside:avoid}thead{display:table-header-group}li{margin:5px 0}
    ''')])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('datasets', type=Path, help='Folder of CSVs: first column names, second target.')
    parser.add_argument('--output', type=Path, help='Results folder; default: the dataset folder.')
    parser.add_argument('--classify', action='append', default=[], metavar='DATASET', help='Force classification for a filename/stem; repeat for more datasets.')
    parser.add_argument('--jobs', type=int, default=1, help='Concurrent workflows (default: 1 for cleaner timing; use 4 to match the previous batch).')
    parser.add_argument('--resume', action='store_true', help='Resume the frozen batch; retry failed/interrupted runs, preserving their earlier outputs.')
    parser.add_argument('--refresh', nargs='+', action='extend', default=[], metavar='DATASET',
                        help='With --resume, reload the named original CSVs/headers and rerun BOTH versions; archive previous attempts.')
    parser.add_argument('--exclude', nargs='+', action='extend', default=[], metavar='DATASET',
                        help='Omit these datasets; on resume, preserve their previous outputs in the attempt archive.')
    parser.add_argument('--dry-run', action='store_true', help='Show datasets and exact ROBERT commands without creating outputs.')
    parser.add_argument('--python', type=Path, default=Path(sys.executable), help='ROBERT Python runtime for BOTH versions (default: this interpreter).')
    parser.add_argument('--update-source', type=Path, default=Path(__file__).resolve().parent, help='Local updated repository or frozen package parent.')
    parser.add_argument('--v223-python', type=Path, help='Optional existing 2.2.3 environment, used only to obtain its genuine package/metadata.')
    parser.add_argument('--v223-source', type=Path, help='Reuse packages/v223 from a previous comparison, including its dist-info directory.')
    parser.add_argument('--offline', action='store_true', help='Require cached v2.2.3; never download a missing wheel.')
    args = parser.parse_args(argv)
    args.datasets = args.datasets.expanduser().resolve()
    args.output = (args.output or args.datasets).expanduser().resolve()
    # Resolving a POSIX venv's python symlink would bypass that environment.
    args.python = args.python.expanduser().absolute()
    if args.jobs < 1:
        parser.error('--jobs must be positive.')
    if args.refresh and not args.resume:
        parser.error('--refresh requires --resume.')
    if not args.python.is_file() or not args.datasets.is_dir():
        parser.error('The Python executable and dataset folder must exist.')
    if args.dry_run:
        protocol = read_json(args.output / PROTOCOL) if args.resume else None
        if protocol:
            excluded = exclusion_names(args, protocol)
            protocol = dict(protocol, datasets=[item for item in protocol['datasets'] if item['name'] not in excluded])
        items = protocol['datasets'] if protocol else datasets(args)
        refreshed = refresh_plan(args, protocol) if protocol else {}
        for original in items:
            item = refreshed.get(original['name'], original)
            for version in VERSIONS:
                state = args.output / version / item['name'] / 'run.json'
                if protocol and item['name'] not in refreshed and state.is_file() and read_json(state)['status']=='completed':
                    continue
                print(f'{version}/{item["name"]}: '+subprocess.list2cmdline(command(args.python,item)))
        return 0
    protocol = prepare(args)
    runs = run_all(args, protocol)
    rows = summaries(args.output, protocol, runs)
    report_summary(args.output, protocol, rows, args.python)
    failures = sum(row['status'] != 'completed' for row in runs)
    print(f'Finished: {len(runs)-failures}/{len(runs)} complete. Report: {args.output / "comparison_report.pdf"}')
    return 1 if failures else 0


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nStopped. Completed runs are kept; use --resume to continue.', file=sys.stderr)
        sys.exit(130)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f'Comparison failed: {error}', file=sys.stderr)
        sys.exit(1)
