"""Private model searches; parent prepares splits and owns publication/logging."""
from contextlib import redirect_stdout, redirect_stderr
import copy
import io
from pathlib import Path
from types import SimpleNamespace


class BufferedLog:
    def __init__(self):
        self.messages = []

    def write(self, text):
        self.messages.append(text)
        from robert._internal._errors import last_diagnostic
        last_diagnostic.set(text.strip())

    def finalize(self):
        pass


def search_model(job):
    options, model, frame, data = job
    from robert.generate_utils import BO_workflow, PFI_workflow
    from robert._internal.reproducibility import reproducible
    options = copy.deepcopy(options)
    log = BufferedLog()
    options['log'] = log
    owner = SimpleNamespace(args=SimpleNamespace(**options))
    for variant in ('No_PFI', 'PFI'):
        (Path(options['destination']) / 'Raw_data' / variant).mkdir(parents=True, exist_ok=True)
    stream = io.StringIO()
    @reproducible
    def evaluate():
        BO_workflow(owner, copy.deepcopy(data), frame.copy(), model)
        if owner.args.pfi_filter:
            PFI_workflow(owner, frame.copy(), model, copy.deepcopy(data))
    with redirect_stdout(stream), redirect_stderr(stream):
        evaluate()
    return log.messages
