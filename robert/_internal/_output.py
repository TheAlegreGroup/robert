"""Stage module outputs beside their destination and publish only completed runs."""

from contextvars import ContextVar
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import shutil
import tempfile
import os

_active = ContextVar('robert_output_transaction', default=None)
_workflow = ContextVar('robert_workflow_transaction', default=None)
_INPUT_PATHS = ('csv_name', 'csv_test', 'varfile', 'model_file', 'model_params', 'params_dir')


def _check_sources(options, target):
    for name in _INPUT_PATHS:
        source = options.get(name)
        if source and isinstance(source, (str, Path)) and Path(source).resolve().is_relative_to(target):
            raise ValueError(f'{name} must be outside the output destination: {target}')


def validate_input_locations(options):
    run = _active.get()
    if run is not None:
        _check_sources(vars(options), run['target'])


def output_path():
    run = _active.get()
    return run['stage'] if run is not None else None


def register_log(log):
    run = _active.get()
    if run is not None:
        run['logs'].append(log)
    workflow = _workflow.get()
    if workflow is not None:
        workflow.append(log)


def public_text(text):
    run = _active.get()
    if run is None:
        return text
    # Normalize both forms because plots and CSV writers use POSIX paths too.
    for source, target in ((str(run['stage']), str(run['target'])),
                           (run['stage'].as_posix(), run['target'].as_posix()),
                           (run['stage'].name, Path(os.path.relpath(run['target'])).as_posix())):
        text = text.replace(source, target)
    return text


def _publish(stage, target):
    """Keep the old directory available for rollback if the final rename fails."""
    backup = stage.parent / (stage.name + '-previous')
    if target.exists():
        target.rename(backup)
    try:
        stage.rename(target)
    except BaseException:
        if backup.exists():
            backup.rename(target)
        raise
    if backup.exists():
        # Publication has succeeded. A locked obsolete backup must not turn a
        # completed run into a failure after its previous output was replaced.
        shutil.rmtree(backup, ignore_errors=True)


def staged_output(module):
    """Wrap an initializer whose paths are rooted at args.destination."""
    def decorate(function):
        @wraps(function)
        def run(self, **kwargs):
            options = dict(kwargs)
            if options.get('varfile'):
                import yaml
                with open(options['varfile'], encoding='utf-8') as stream:
                    from_file = yaml.safe_load(stream)
                if isinstance(from_file, dict):
                    options.update(from_file)
            root = Path.cwd().resolve()
            requested = Path(options.get('destination') or root / module.upper()).expanduser()
            target = requested.resolve()
            if target == root or target in root.parents or requested.is_symlink():
                raise ValueError('destination must be a dedicated output directory, not the working directory or its parent.')
            if target.exists() and not target.is_dir():
                raise ValueError(f'Output destination is not a directory: {target}')
            _check_sources(kwargs, target)
            _check_sources(options, target)
            target.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=f'.{module.upper()}-', dir=target.parent))
            state = {'stage': stage, 'target': target, 'logs': []}
            token = _active.set(state)
            from robert._internal._errors import RobertError, last_diagnostic
            diagnostic = last_diagnostic.set('ROBERT could not complete the run. See the diagnostic above.')
            try:
                try:
                    function(self, **kwargs)
                except SystemExit as error:
                    raise RobertError(f'{module.upper()} exited before completing its outputs.') from error
                # CURATE records the generated CSV path for subsequent GENERATE calls.
                options_path = stage / 'CURATE_options.csv'
                if options_path.is_file():
                    text = options_path.read_text(encoding='utf-8')
                    options_path.write_text(public_text(text), encoding='utf-8')
                for log in state['logs']:
                    log.finalize()
                _publish(stage, target)
                self.args.destination = target
            finally:
                for log in state['logs']:
                    log.finalize()
                _active.reset(token)
                last_diagnostic.reset(diagnostic)
                if stage.exists():
                    shutil.rmtree(stage)
        return run
    return decorate


def _workflow_outputs(root):
    folders = ('CURATE', 'GENERATE', 'VERIFY', 'PREDICT', 'CHECKML', 'AQME', 'CSEARCH', 'QDESCP', 'REPORT_models')
    paths = {root / name for name in folders if (root / name).exists()}
    for path in paths:
        if path.is_dir() and (path / '__init__.py').is_file():
            raise ValueError(
                f'{path.name} contains Python package source, not disposable results. '
                'Run the workflow in a separate working directory.')
    for pattern in ('CheckML_report*.pdf', 'CheckML_report*_methods.docx',
                    'report_debug*.txt', 'AQME-ROBERT*.csv', 'AQME-ROBERT*.aqme_methods.json',
                    'report.css', '_robert_train.csv'):
        paths.update(root.glob(pattern))
    return paths


def _remove(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


@contextmanager
def preserve_outputs(root=None):
    """Restore the previous complete workflow if a downstream module fails.

    Nested modules share one snapshot; individual numerical modules also stage
    new output. This covers legacy AQME/CHECKML paths and REPORT's cross-module
    plots without redirecting input paths or changing the working directory.
    """
    root = Path.cwd() if root is None else Path(root)
    if _workflow.get() is not None or not root.is_dir():
        yield
        return
    previous = _workflow_outputs(root)
    with tempfile.TemporaryDirectory(prefix='.ROBERT-previous-', dir=root) as temporary:
        backup = Path(temporary)
        for path in previous:
            if path.is_symlink():
                raise ValueError(f'Workflow output must not be a symbolic link: {path}')
            if path.is_dir():
                shutil.copytree(path, backup / path.name)
            else:
                shutil.copy2(path, backup / path.name)
        logs = []
        token = _workflow.set(logs)
        from robert._internal._errors import last_diagnostic
        diagnostic = last_diagnostic.set('ROBERT could not complete the run. See the diagnostic above.')
        try:
            yield
        except BaseException:
            for log in logs:
                log.finalize()
            for path in _workflow_outputs(root):
                saved = backup / path.name
                if path.is_file() and saved.is_file() and path.read_bytes() == saved.read_bytes():
                    continue
                _remove(path)
            for path in previous:
                if not path.exists():
                    (backup / path.name).rename(path)
            raise
        finally:
            for log in logs:
                log.finalize()
            _workflow.reset(token)
            last_diagnostic.reset(diagnostic)


def protected_workflow(function):
    @wraps(function)
    def run(*args, **kwargs):
        # Managed API workdirs are new and have no prior results to restore.
        if function.__name__ == 'fit':
            root = getattr(args[0], 'workdir_', None)
            if root is None:
                return function(*args, **kwargs)
        else:
            root = Path.cwd()
        with preserve_outputs(root):
            try:
                return function(*args, **kwargs)
            except SystemExit as error:
                from robert._internal._errors import RobertError
                raise RobertError('ROBERT exited before completing the workflow.') from error
    return run
