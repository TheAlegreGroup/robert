"""Numerical candidate screening with one published PDF per algorithm/variant."""
import copy
from contextlib import contextmanager, redirect_stdout
import json
import os
from pathlib import Path
import shutil

MANIFEST = 'Raw_data/No_PFI/MVL_candidates.json'
CONTROLS = 'Raw_data/No_PFI/control_candidates.json'

ROLES = ('cv_best', 'full', 'simple', 'pfi')


def _write(path, payload):
    from robert._internal.checkml_results import _plain
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(payload), indent=2, allow_nan=False)+'\n', encoding='utf-8')


def enabled(args):
    return getattr(args, 'mvl_candidates', True) and getattr(args, 'mvl_search', True)


def save_search(owner, evaluated, chosen, columns):
    """Keep the original MVL alternatives without changing the CV winner."""
    if not enabled(owner.args):
        return
    best = min(evaluated, key=lambda row: (row['loss'], len(row['columns']), row['columns']))
    full = next((row for row in evaluated if row['columns'] == columns), None)
    _write(owner.args.destination / MANIFEST, dict(protocol='mvl_candidates_v1', limit=4,
        cv_selected=chosen['model'], candidates=[dict(role=role, variant='No_PFI', model=row['model'])
        for role, row in [('cv_best', best), ('full', full), ('simple', chosen)] if row is not None],
        evaluated=[dict(columns=row['columns'], loss=row['loss']) for row in evaluated]))


def save_pfi(owner, data, base, proposed):
    path = owner.args.destination / MANIFEST
    if not enabled(owner.args) or not path.is_file():
        return
    payload = json.loads(path.read_text(encoding='utf-8'))
    full = copy.deepcopy(next((row['model'] for row in payload['candidates'] if row['role'] == 'full'), payload['cv_selected']))
    work = len(full['X_descriptors'])*owner.args.kfold*owner.args.pfi_epochs
    columns = base['X_descriptors'] if work > owner.args.mvl_max_subsets else full['X_descriptors']
    payload['pfi_proposal_pool'] = columns
    model = copy.deepcopy(full)
    if columns == base['X_descriptors']:
        model['X_descriptors'] = list(proposed['X_descriptors'])
        metric = model['error_type']
        model[f'combined_{metric}'] = float(proposed[f'combined_{metric}'])
    else:
        from robert._internal._mvl_search import subset_data
        from robert._internal._screen_controls import evaluate, training_only
        from robert.generate_utils import pfi_columns
        from robert.utils import PFI_filter
        selected_data = subset_data(data, columns)
        discarded, ranked = PFI_filter(owner, training_only(selected_data), full)
        model['X_descriptors'] = pfi_columns(owner, selected_data, discarded, ranked)
        if not model['X_descriptors']:
            return
        cached = next((row for row in payload['evaluated'] if row['columns'] == model['X_descriptors']), None)
        metric = model['error_type']
        if cached is not None:
            model[f'combined_{metric}'] = -cached['loss'] if metric == 'r2' else cached['loss']
        else:
            model = evaluate(owner, model, subset_data(selected_data, model['X_descriptors']))
    from robert._internal._pfi_search import reduced_subset
    if not reduced_subset(model['X_descriptors'], base['X_descriptors']):
        # Preserve the original reduced proposal when full-pool ranking leaves the native support.
        model = copy.deepcopy(proposed)
    if not reduced_subset(model['X_descriptors'], base['X_descriptors']):
        return
    payload['candidates'] = [row for row in payload['candidates'] if row['role'] != 'pfi']
    payload['candidates'].append(dict(role='pfi', variant='PFI', model=model))
    _write(path, payload)


def retain(owner, model, frame, data, variant, role):
    """Persist a screened control outside the native parameter-CSV folders."""
    from robert.generate_utils import set_sets
    name = model['model']+'-'+role
    database = Path('Raw_data/Controls') / f'{name}_{variant}_db.csv'
    destination = owner.args.destination / database
    destination.parent.mkdir(parents=True, exist_ok=True)
    set_sets(frame.copy(), data).to_csv(destination, index=False)
    path = owner.args.destination / CONTROLS
    payload = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else dict(protocol='model_controls_v1', candidates=[])
    row = dict(name=name, role=role, variant=variant, model=model, database=database.as_posix())
    payload['candidates'] = [item for item in payload['candidates'] if (item['name'], item['variant']) != (name, variant)] + [row]
    _write(path, payload)
    owner.args.log.write(f'   o Retained {name}/{variant} for numerical assessment; native CV recommendation unchanged.')


def _clear_published(parent):
    """Remove historical extra reports so a REPORT rerun respects the new cap."""
    names = ['MVL-' + role.replace('_', '-') for role in ROLES]
    names += ['MVL-raw-full', 'NN-simple-nn', 'RF-compact-rf']
    for name in names:
        for variant in ('No_PFI', 'PFI'):
            for directory in (parent, parent / 'REPORT_models'):
                (directory / f'CheckML_report_{name}_{variant}.pdf').unlink(missing_ok=True)
                (directory / f'CheckML_report_{name}_{variant}_methods.docx').unlink(missing_ok=True)
            for directory in (parent / 'PREDICT', parent / 'PREDICT/csv_test', parent / 'VERIFY'):
                for path in directory.glob(f'*{name}_{variant}.*'):
                    if path.suffix in ('.csv', '.png'):
                        path.unlink()
        (parent / 'PREDICT' / f'PREDICT_{name}_data.dat').unlink(missing_ok=True)
        (parent / 'VERIFY' / f'VERIFY_{name}_data.dat').unlink(missing_ok=True)
        for variant in ('No_PFI', 'PFI'):
            for path in (parent / 'GENERATE/Assessed_models' / variant / name).glob('*.csv'):
                path.unlink()


@contextmanager
def _working_directory(path):
    previous = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)


def _options(owner, output_mode):
    from robert._internal.argument_parser import var_dict
    options = {key: copy.deepcopy(getattr(owner.args, key)) for key in var_dict if hasattr(owner.args, key)}
    options.update(params_dir='GENERATE/Best_model', all_models=False, varfile=None,
                   destination=None, csv_name='', mvl_candidates=False, pfi_filter=True,
                   output_mode=output_mode, csv_test=str(Path(owner.args.csv_test).resolve()) if owner.args.csv_test else '',
                   report_modules=['GENERATE', 'VERIFY', 'PREDICT'])
    return options


def _run(owner, folder, mode):
    """Replay a saved model without GENERATE; used by diagnostic evidence tools."""
    import pandas as pd
    from robert.verify import verify
    from robert.predict import predict
    from checkml.report import report
    options = _options(owner, mode)
    saved = [path for path in (folder / 'GENERATE/Best_model').glob('*/*.csv')
             if not path.stem.endswith('_db')]
    if saved:
        metadata = pd.read_csv(sorted(saved)[0]).iloc[0]
        # A REPORT-only invocation may use default options. Replay the saved
        # protocol, including its seed, rather than silently changing the model.
        for key in ('seed', 'kfold', 'repeat_kfolds'):
            options[key] = int(metadata[key])
        for key in ('y', 'names', 'type', 'error_type', 'split', 'group_column', 'smiles_column', 'time_column'):
            if key in metadata and pd.notna(metadata[key]):
                options[key] = str(metadata[key])
    with (folder / f'{mode}_run.log').open('w', encoding='utf-8') as log:
        with _working_directory(folder), redirect_stdout(log):
            verify(**options)
            predict(**options)
            return report(**options)


def assess(owner):
    """Numerically assess internal alternatives, without generating their PDFs."""
    if not owner.args.all_models or Path(owner.args.params_dir).name != 'Best_model':
        return []
    import pandas as pd
    import re
    from robert.utils import pd_to_dict, dict_formating
    source = Path(owner.args.params_dir).resolve().parent
    rows = []
    legacy = source / MANIFEST
    if enabled(owner.args) and legacy.is_file():
        payload = json.loads(legacy.read_text(encoding='utf-8'))
        if payload.get('protocol') != 'mvl_candidates_v1' or len(payload['candidates']) > 4:
            raise ValueError('Invalid MVL candidate manifest.')
        for row in payload['candidates']:
            if row['role'] not in ROLES:
                raise ValueError('Invalid MVL candidate role.')
            rows.append(dict(row, name='MVL-'+row['role'].replace('_','-'), database='Raw_data/No_PFI/MVL_db.csv'))
    controls = source / CONTROLS
    if getattr(owner.args, 'screening_controls', True) and controls.is_file():
        payload = json.loads(controls.read_text(encoding='utf-8'))
        if payload.get('protocol') != 'model_controls_v1' or len(payload['candidates']) > 3:
            raise ValueError('Invalid screening-control manifest.')
        rows.extend(payload['candidates'])
    references = {}
    seen = set()
    for family in ('MVL','NN','RF'):
        for variant in ('No_PFI','PFI'):
            folder = source / 'All_models' / variant / family
            files = [p for p in folder.glob('*.csv') if not p.stem.endswith('_db')]
            if len(files) == 1:
                model = dict_formating(pd_to_dict(pd.read_csv(files[0])),
                                       allow_unsafe_pickle=getattr(owner.args, 'trust_artifacts', False))
                references[family, variant] = model
                seen.add((family, variant, tuple(model['X_descriptors']), json.dumps(model['params'], sort_keys=True)))
    entries = []
    for row in rows:
        model = copy.deepcopy(row['model'])
        family, variant, name = model['model'], row['variant'], row['name']
        if (family not in ('MVL','NN','RF') or model['type'] != 'reg' or variant not in ('No_PFI','PFI') or
                not re.fullmatch(re.escape(family)+r'-[A-Za-z0-9-]+', name) or not isinstance(model['params'], dict)):
            raise ValueError('Invalid screening candidate model.')
        if (family, variant) not in references or (variant == 'PFI' and not owner.args.pfi_filter):
            continue
        if variant == 'PFI':
            from robert._internal._pfi_search import reduced_subset
            base = references.get((family, 'No_PFI'))
            if base is None or not reduced_subset(model['X_descriptors'], base['X_descriptors']):
                continue
        if family == 'MVL' and not enabled(owner.args):
            continue
        if family == 'NN' and not getattr(owner.args, 'nn_control', True):
            continue
        key = (family, variant, tuple(model['X_descriptors']), json.dumps(model['params'], sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        database = (source / row['database']).resolve()
        if not database.is_relative_to(source.resolve()) or not database.is_file():
            raise ValueError('Candidate database must be inside GENERATE.')
        folder = Path.cwd() / 'PREDICT/Model_candidates' / name / variant
        parameters = folder / 'GENERATE/Best_model' / variant
        parameters.mkdir(parents=True, exist_ok=True)
        for path in folder.glob('CheckML_report_*.pdf'):
            path.unlink()
            path.with_name(path.stem + '_methods.docx').unlink(missing_ok=True)
        encoded = copy.deepcopy(model)
        encoded['params'] = json.dumps(encoded['params'])
        encoded['X_descriptors'] = json.dumps(encoded['X_descriptors'])
        pd.DataFrame([encoded]).to_csv(parameters / f'{family}.csv', index=False)
        shutil.copyfile(database, parameters / f'{family}_db.csv')
        if (source / 'GENERATE_data.dat').is_file():
            shutil.copyfile(source / 'GENERATE_data.dat', folder / 'GENERATE/GENERATE_data.dat')
        if (source / 'input_encoder.joblib').is_file():
            shutil.copyfile(source / 'input_encoder.joblib', folder / 'GENERATE/input_encoder.joblib')
        reference = references[family, variant]
        metric = model['error_type']
        note = dict(algorithm=family, role=row['role'], variant=variant, error_type=metric,
                    candidate_cv=model[f'combined_{metric}'], selected_cv=reference[f'combined_{metric}'],
                    descriptors=model['X_descriptors'], cv_selected=reference['X_descriptors'])
        _write(folder / 'GENERATE/model_candidate.json', note)
        evaluated = _run(owner, folder, 'scores')
        suffix = variant.replace('_',' ')
        result = evaluated.results[None][suffix]
        result.raw['screening_candidate'] = note
        raw = result.raw
        low, high = raw.get('scaled_rmse_low'), raw.get('scaled_rmse_high')
        owner.model_scores[suffix][name] = (result.score_interpolation, result.score_boundary,
            raw.get('scaled_rmse_cv'), (low+high)/2 if low is not None and high is not None else None)
        entries.append(dict(name=name, family=family, suffix=suffix, folder=folder, result=result))
    if entries:
        print(f'o  Assessed {len(entries)} internal alternatives numerically; PDF publication is capped per algorithm/variant.')
    return entries


def pdf_choices(owner, entries):
    """Choose one final PDF per algorithm/variant using the existing score rule."""
    families = {entry['name']:entry['family'] for entry in entries}
    choices = {}
    for suffix, models in owner.model_scores.items():
        groups = {}
        for name, values in models.items():
            groups.setdefault(families.get(name,name), []).append((name,*values))
        for family, candidates in groups.items():
            best = (owner._pick_best_model(candidates,1,2,3) if owner.all_models_clas else
                    owner._pick_best_overall(candidates))
            # Keep an unranked native report when every score is unavailable.
            choices[family,suffix] = best[0] if best else next((row[0] for row in candidates if row[0]==family), candidates[0][0])
    return choices


def _publish_predictions(entry):
    family, name = entry['family'], entry['name']
    for module in ('PREDICT', 'VERIFY'):
        source = entry['folder'] / module
        for path in source.rglob('*'):
            if not path.is_file() or path.suffix not in ('.png','.csv'):
                continue
            filename = path.name
            if filename.startswith(family+'_'):
                filename = name+filename[len(family):]
            elif '_'+family+'_' in filename:
                filename = filename.replace('_'+family+'_','_'+name+'_')
            else:
                continue
            target = Path(module) / path.relative_to(source).parent / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path,target)
        Path(module).mkdir(exist_ok=True)
        shutil.copyfile(source/f'{module}_data.dat',Path(module)/f'{module}_{name}_data.dat')
    variant = entry['suffix'].replace(' ','_')
    target = Path('GENERATE/Assessed_models')/variant/name
    target.mkdir(parents=True,exist_ok=True)
    stem = name+('_PFI' if variant=='PFI' else '')
    for suffix in ('','_db'):
        shutil.copyfile(entry['folder']/f'GENERATE/Best_model/{variant}/{family}{suffix}.csv',target/f'{stem}{suffix}.csv')


def publish_pdfs(owner, entries):
    """Render selected alternatives and discard losing published PDFs."""
    choices = pdf_choices(owner, entries)
    for entry in entries:
        if choices[entry['family'],entry['suffix']] != entry['name']:
            continue
        evaluated = _run(owner,entry['folder'],'full')
        rendered = evaluated.results[None][entry['suffix']]
        expected = entry['result']
        if (rendered.score_interpolation,rendered.score_boundary) != (expected.score_interpolation,expected.score_boundary):
            raise ValueError('Candidate PDF and numerical assessment disagree.')
        name = f'CheckML_report_{entry["name"]}_{entry["suffix"].replace(" ","_")}.pdf'
        # Publish one copy; the numerical candidate folder does not need a PDF.
        shutil.move(str(entry['folder']/rendered.pdf),name)
        child_methods = (entry['folder'] / rendered.pdf).with_name(Path(rendered.pdf).stem + '_methods.docx')
        if child_methods.is_file():
            shutil.move(str(child_methods), Path(name).stem + '_methods.docx')
        # The child assessment has no local PDF after publication.
        rendered.pdf = None
        from robert._internal._assessment import write_results
        with _working_directory(entry['folder']):
            write_results(evaluated.results)
        expected.pdf = name
        _publish_predictions(entry)
    allowed = {f'CheckML_report_{name}_{suffix.replace(" ","_")}.pdf' for (_,suffix),name in choices.items()}
    for directory in (Path.cwd(),Path('REPORT_models')):
        for path in directory.glob('CheckML_report_*.pdf'):
            if path.name not in allowed:
                path.unlink()
                path.with_name(path.stem + '_methods.docx').unlink(missing_ok=True)
    for name, variants in owner.results.items():
        for suffix, result in variants.items():
            if f'CheckML_report_{name}_{suffix.replace(" ","_")}.pdf' not in allowed:
                result.pdf = None


def provenance_text():
    """Retain explanations when opening an old exported candidate directly."""
    path = Path('GENERATE/model_candidate.json')
    if not path.is_file():
        path = Path('GENERATE/MVL_candidate.json')
    if not path.is_file():
        return ''
    from html import escape
    note = json.loads(path.read_text(encoding='utf-8'))
    return ('<p><b>' + escape(note.get('algorithm','MVL')) + ' screening alternative (' + escape(note['role']) + ')</b>. '
            'GENERATE\'s CV-selected predictive recommendation is unchanged. Combined development-CV '
            + escape(note['error_type'].upper()) + ': candidate '
            + f'{note["candidate_cv"]:.4g}; original CV-selected model {note["selected_cv"]:.4g}.</p>')
