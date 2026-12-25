"""Run one complete CI bin in a disposable checkout, retaining external artifacts."""

import argparse
import codecs
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from ci_bins import CORE_BINS, GUI_BINS, TOTAL_BINS


def stage_workspace(project_root, workspace):
    for folder in ('robert', 'tests', 'docs', 'Examples', 'environment', '.circleci'):
        source = project_root / folder
        if source.is_dir():
            shutil.copytree(source, workspace / folder, ignore=shutil.ignore_patterns(
                '__pycache__', '.pytest_cache', '_build', 'aqme-workflow-*', 'test-easyrob-*'))
    for name in ('conftest.py', 'pytest.ini', 'setup.cfg', 'setup.py', '.coveragerc', 'README.md',
                 'compare_robert_versions.py', 'packaging_dependencies.py', 'MANIFEST.in'):
        source = project_root / name
        if source.is_file():
            shutil.copy2(source, workspace / name)


def run_process(command, cwd, environment, logfile, *, echo=True):
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    with logfile.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=cwd, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT)
        # Pytest's quiet progress dots have no newline until a whole row is
        # complete. Reading lines can hide minutes of progress from CircleCI's
        # no-output watchdog, especially in bins containing a few long tests.
        while chunk := process.stdout.read1(65536):
            output = decoder.decode(chunk)
            log.write(output)
            log.flush()
            if echo:
                print(output, end='', flush=True)
        tail = decoder.decode(b'', final=True)
        log.write(tail)
        if echo and tail:
            print(tail, end='', flush=True)
        return process.wait()


def validate_result(returncode, report, expected_count, *, gui=False):
    """Accept Qt shutdown crashes only after the entire assigned suite passed."""
    try:
        root = ET.parse(report).getroot()
        suites = [root] if root.tag == 'testsuite' else root.findall('testsuite')
        count = sum(int(suite.get('tests', 0)) for suite in suites)
        failures = sum(int(suite.get('failures', 0)) + int(suite.get('errors', 0)) for suite in suites)
    except (OSError, ET.ParseError, ValueError):
        return False
    acceptable = returncode == 0 or gui and returncode in (139, 134, -11, -6)
    cases = root.findall('.//testcase')
    actual_cases = len(cases)
    unique_cases = {(case.get('classname'), case.get('name')) for case in cases}
    # Pytest 9 includes successful subtests in the suite's `tests` attribute,
    # but emits one testcase per collected parent. Require every parent exactly
    # once; a larger aggregate must never allow a partial run to pass.
    return bool(acceptable and actual_cases == expected_count and len(unique_cases) == actual_cases
                and count >= actual_cases > 0 and failures == 0
                and root.find('.//failure') is None and root.find('.//error') is None)


def failure_diagnostics(workspace, artifacts):
    for path in workspace.rglob('*'):
        if path.is_file() and (path.suffix in ('.log', '.dat')
                               or path.name == 'MVL_search.json'
                               or path.name.endswith('_pfi_selection.json')):
            target = artifacts / 'failure-logs' / path.relative_to(workspace)
            target.parent.mkdir(parents=True, exist_ok=True)
            with path.open('rb') as handle:
                handle.seek(max(0, path.stat().st_size - 1024 * 1024))
                target.write_bytes(handle.read())


def run_bin(index, artifacts, pytest_args=(), project_root=None):
    if index not in range(TOTAL_BINS):
        raise ValueError(f'Bin must be between 0 and {TOTAL_BINS - 1}')
    if any(arg in ('-k', '-m', '--lf', '--last-failed', '--collect-only') for arg in pytest_args):
        raise ValueError('CI bins must run their complete assigned collection')
    project_root = Path(project_root or Path(__file__).resolve().parents[1])
    artifacts = Path(artifacts).resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    plan_path = artifacts / 'ci-plan.json'
    # Never mistake previous output for a successful current run.
    plan_path.unlink(missing_ok=True)
    coverage_file = artifacts / '.coverage'
    coverage_file.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix='robert-ci-') as directory:
        workspace = Path(directory)
        stage_workspace(project_root, workspace)
        environment = os.environ.copy()
        environment.update(PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
                           MPLBACKEND='Agg', QT_QPA_PLATFORM='offscreen', QT_OPENGL='software',
                           QT_RHI='software', QTWEBENGINE_DISABLE_SANDBOX='1',
                           QTWEBENGINE_CHROMIUM_FLAGS='--no-sandbox --disable-gpu',
                           COVERAGE_FILE=str(coverage_file),
                           ROBERT_CI_SCORE_ARTIFACTS=str(artifacts / 'checkml-score-comparison'))
        # Set these before collection imports NumPy/SciPy, just as CircleCI
        # does. Limiting already initialized libraries can be too late.
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
            environment[name] = '1'
        environment['PYTHONPATH'] = os.pathsep.join(filter(None, (
            str(workspace / '.circleci'), str(workspace), environment.get('PYTHONPATH', ''))))
        if sys.platform == 'win32':
            dlls = str(Path(sys.prefix) / 'Library/bin')
            environment['PATH'] = dlls + os.pathsep + environment.get('PATH', '')
            environment.setdefault('WEASYPRINT_DLL_DIRECTORIES', dlls)
        command = [sys.executable, '-m', 'pytest', '--collect-only', '-q', '-p', 'ci_bins',
                   '--robert-ci-bin', str(index), '--robert-ci-plan', str(plan_path),
                   'tests', 'robert/gui_easyrob']
        code = run_process(command, workspace, environment, artifacts / 'collection.log', echo=False)
        if code:
            print((artifacts / 'collection.log').read_text(encoding='utf-8')[-8000:])
            return code
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        if not plan['nodeids']:
            raise ValueError('Refusing to run an empty bin')
        print(f'[CI] Bin {index + 1}/{TOTAL_BINS}: {len(plan["nodeids"])} of '
              f'{plan["collected_count"]} tests; phases: {", ".join(plan["suites"])}', flush=True)
        failed = 0
        plan['results'] = {}
        for suite, nodeids in plan['suites'].items():
            # Pytest argument files preserve long parametrized IDs and avoid
            # command-line length limits. No empty-path discovery fallback.
            arguments = artifacts / f'{suite}-tests.txt'
            arguments.write_text('\n'.join(nodeids) + '\n', encoding='utf-8')
            report = artifacts / 'test-results' / f'{suite}.xml'
            report.parent.mkdir(exist_ok=True)
            report.unlink(missing_ok=True)
            # Retain pytest's native-crash handler without a periodic background
            # stack dump interrupting long Matplotlib/WeasyPrint calls.
            command = [sys.executable, '-m', 'pytest', '--cov=robert', '--cov-branch',
                       '--cov-append', '--cov-report=', f'--junitxml={report}',
                       '--basetemp', str(workspace / f'pytest-{suite}'),
                       *pytest_args, '@' + str(arguments)]
            suite_environment = environment.copy()
            if suite == 'webengine':
                suite_environment['EASYROB_WEBENGINE_TEST'] = '1'
            if suite != 'core' and sys.platform != 'win32':
                xvfb = shutil.which('xvfb-run')
                if xvfb:
                    command = [xvfb, '-a', '-s', '-screen 0 1920x1080x24', *command]
                elif suite == 'webengine' and not environment.get('DISPLAY'):
                    raise RuntimeError('Chromium tests require xvfb-run or an X display')
                if suite == 'webengine':
                    suite_environment['QT_QPA_PLATFORM'] = 'xcb'
            code = run_process(command, workspace, suite_environment, artifacts / f'{suite}.log')
            passed = validate_result(code, report, len(nodeids), gui=suite != 'core')
            if passed and code:
                print(f'[CI] {suite}: all {len(nodeids)} tests passed before Qt shutdown exit {code}.')
            plan['results'][suite] = dict(tests=len(nodeids), returncode=code, passed=passed)
            if not passed:
                failed = code or 1
        plan['completed'] = failed == 0
        plan_path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
        if failed:
            failure_diagnostics(workspace, artifacts)
        return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=('core', 'gui'), required=True)
    parser.add_argument('--bin', type=int, required=True)
    parser.add_argument('--artifacts', type=Path, required=True)
    args, pytest_args = parser.parse_known_args()
    if pytest_args[:1] == ['--']:
        pytest_args = pytest_args[1:]
    count = CORE_BINS if args.family == 'core' else GUI_BINS
    if args.bin not in range(count):
        parser.error(f'{args.family} requires a bin between 0 and {count - 1}')
    index = args.bin + (CORE_BINS if args.family == 'gui' else 0)
    return run_bin(index, args.artifacts, pytest_args)


if __name__ == '__main__':
    raise SystemExit(main())
