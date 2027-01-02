"""Run file-producing API discovery without changing the caller's directory."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from collections import deque

import joblib

from robert._internal._errors import RobertError
from robert._internal._param_codec import serialize


def run_discovery(workdir, train_path, target, names, options, checkml):
    workdir = Path(workdir)
    with tempfile.TemporaryDirectory(prefix='.robert-api-request-', dir=workdir) as directory:
        request = Path(directory) / 'request.json'
        result = Path(directory) / 'result.joblib'
        error_file = Path(directory) / 'error.json'
        config = dict(options=options, csv_name=str(Path(train_path).resolve()), y=target, names=names, checkml=checkml)
        request.write_text(serialize(config), encoding='utf-8')
        environment = dict(os.environ)
        environment['PYTHONPATH'] = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[2]),
                                                               environment.get('PYTHONPATH')]))
        environment['MPLBACKEND'] = 'Agg'
        environment['PYTHONIOENCODING'] = 'utf-8'
        environment.setdefault('QT_QPA_PLATFORM', 'offscreen')
        tail = deque(maxlen=50)
        with (workdir / '_robert_fit.log').open('w', encoding='utf-8') as log:
            with subprocess.Popen([sys.executable, '-u', '-m', 'robert._internal._api_worker', str(request),
                                   str(result), str(error_file)], cwd=workdir, env=environment,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding='utf-8', errors='replace', bufsize=1,
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
                try:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        tail.append(line)
                        print(line, end='', flush=True)
                    returncode = process.wait()
                except BaseException:
                    process.kill()
                    process.wait()
                    raise
        if returncode:
            error = json.loads(error_file.read_text(encoding='utf-8')) if error_file.exists() else {}
            classes = {'ValueError': ValueError, 'TypeError': TypeError, 'RobertError': RobertError}
            message = error.get('message') or ''.join(tail)[-4000:] or f'Child process exited with status {returncode}.'
            raise classes.get(error.get('type'), RuntimeError)(
                f'{message} See the module logs and _robert_fit.log in {workdir}.')
        if not result.is_file():
            raise RuntimeError(f'API discovery produced no fitted result. See {workdir / "_robert_fit.log"}.')
        # This is our freshly launched child's result in a private request
        # directory, never a user-supplied import path. External pickle imports
        # retain their separately documented trust requirements.
        return joblib.load(result)
