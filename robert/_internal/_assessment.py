"""Structured assessment results shared by PDF and scores-only workflows."""
import json
from pathlib import Path


def write_results(results):
    payload = {model or 'best': {suffix: result.to_dict() for suffix, result in variants.items()}
               for model, variants in results.items()}
    Path('PREDICT/evaluation_results.json').write_text(
        json.dumps({'schema_version': 1, 'models': payload}, indent=2, allow_nan=False), encoding='utf-8')


def collect(owner):
    from robert.utils import build_params_dirs
    from robert._internal.checkml_results import build
    from robert._version import ROBERT_VERSION
    from robert._internal._metrics import score_protocol_available
    folders, _, variants, models = build_params_dirs(owner)
    owner.model_scores = {'No PFI': {}, 'PFI': {}}
    entries = []
    for folder, variant, model in zip(folders, variants, models):
        folder = Path(folder)
        if not folder.is_dir():
            continue
        paths = sorted(path for path in folder.glob('*.csv') if not path.name.endswith('_db.csv'))
        if len(paths) != 1:
            raise ValueError(f'Expected one model parameter CSV in {folder}.')
        import pandas as pd
        params = pd.read_csv(paths[0])
        kind = str(params['type'][0]).lower()
        suffix = 'No PFI' if variant == 'No_PFI' else 'PFI'
        owner.model_suffix = f'_{model}' if model is not None else ''
        logs = {module: Path(f'{module}/{module}{owner.model_suffix}_data.dat').read_text(
            encoding='utf-8').splitlines(keepends=True) for module in ('VERIFY', 'PREDICT')}
        owner.report_split = str(params['split'][0]).lower() if 'split' in params else ''
        owner.report_seed = int(params['seed'][0]) if 'seed' in params else 0
        scores = owner.calculate_scores(logs, kind, suffix)
        entries.append((model, suffix, params, logs, scores))
        if model is not None:
            low, high = (scores.get(f'scaled_rmse_{side}_{suffix}') for side in ('low', 'high'))
            available = score_protocol_available(scores, suffix)
            owner.model_scores[suffix][model] = (
                scores.get(f'interp_score_{suffix}') if available else None,
                scores.get(f'extrap_score_{suffix}') if available else None,
                scores.get(f'scaled_rmse_cv_{suffix}'),
                (low + high) / 2 if low is not None and high is not None else None)
    results = {}
    for model, suffix, params, logs, scores in entries:
        owner.model_suffix = f'_{model}' if model is not None else ''
        owner.report_model_name = str(params['model'][0])
        kind = str(params['type'][0]).lower()
        _, warnings = owner.print_warnings(logs, kind, scores, suffix)
        result = build(scores, warnings, suffix, kind, owner.report_model_name,
                       pdf=None, robert_version=ROBERT_VERSION)
        result.raw['explanations_assessed'] = owner.args.explanations
        if not owner.args.explanations:
            result.raw['diagnostics_unavailable'] = ['SHAP/PFI feature relevance']
        results.setdefault(model, {})[suffix] = result
    from robert._internal._mvl_candidates import assess
    for entry in assess(owner):
        results.setdefault(entry['name'], {})[entry['suffix']] = entry['result']
    return results
