"""Workflow failures are exceptions in Python and nonzero statuses in the CLI."""

from contextvars import ContextVar

last_diagnostic = ContextVar('robert_diagnostic', default='ROBERT could not complete the run.')


class RobertError(RuntimeError):
    def __init__(self, message=None):
        super().__init__(last_diagnostic.get() if message is None else message)
