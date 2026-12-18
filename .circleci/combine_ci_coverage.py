"""Require every collected test exactly once before combining CI coverage."""

import argparse
import json
from pathlib import Path

from ci_bins import TOTAL_BINS, collection_digest


def validate_bins(data_dir):
    data_dir = Path(data_dir)
    plans, data_files = [], []
    for index in range(TOTAL_BINS):
        manifest = data_dir / f'plan-{index}.json'
        data_file = data_dir / f'.coverage.bin-{index}'
        if not manifest.is_file() or not data_file.is_file() or not data_file.stat().st_size:
            raise ValueError(f'Missing plan or coverage for CI bin {index}')
        plan = json.loads(manifest.read_text(encoding='utf-8'))
        if (plan.get('bin') != index or plan.get('total_bins') != TOTAL_BINS
                or not plan.get('nodeids') or plan.get('completed') is not True):
            raise ValueError(f'Invalid, incomplete or empty CI bin {index}')
        suite_ids = [nodeid for nodes in plan['suites'].values() for nodeid in nodes]
        if len(suite_ids) != len(set(suite_ids)) or set(suite_ids) != set(plan['nodeids']):
            raise ValueError(f'Phase assignments differ from CI bin {index}')
        if set(plan['results']) != set(plan['suites']) or any(
                result.get('passed') is not True or result.get('tests') != len(plan['suites'][suite])
                for suite, result in plan['results'].items()):
            raise ValueError(f'Not every phase completed in CI bin {index}')
        plans.append(plan)
        data_files.append(str(data_file))
    if len({(plan['collected_count'], plan['collection_digest']) for plan in plans}) != 1:
        raise ValueError('CI bins collected different suites')
    nodeids = [nodeid for plan in plans for nodeid in plan['nodeids']]
    if len(nodeids) != len(set(nodeids)):
        raise ValueError('Tests assigned to multiple CI bins')
    if len(nodeids) != plans[0]['collected_count'] or collection_digest(nodeids) != plans[0]['collection_digest']:
        raise ValueError('CI bins omitted tests from the collected suite')
    return data_files


def combine(data_dir, report):
    from coverage import Coverage, CoverageData
    paths = validate_bins(data_dir)
    for path in paths:
        data = CoverageData(basename=path)
        data.read()
        if not data.has_arcs() or not data.measured_files():
            raise ValueError(f'No branch coverage recorded: {path}')
    report = Path(report).resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    coverage = Coverage(config_file=False, data_file=str(report.parent / '.coverage'), branch=True)
    coverage.config.relative_files = True
    coverage.config.source = ['robert']
    # CLI children record absolute paths in each disposable checkout, while
    # pytest records relative paths. Merge both into the same source files.
    coverage.config.paths = {'source': ['robert', '*/robert-ci-*/robert']}
    coverage.config.report_omit = ['*/test_*.py']
    coverage.combine(data_paths=paths, strict=True, keep=True)
    coverage.save()
    coverage.xml_report(outfile=str(report))
    coverage.report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    try:
        combine(args.data_dir, args.report)
    except (ValueError, KeyError) as error:
        parser.exit(1, f'Cannot combine CI coverage: {error}\n')
