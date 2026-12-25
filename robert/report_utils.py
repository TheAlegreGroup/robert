"""Compatibility import; implementation is maintained by the CheckML package."""
import importlib
import sys

try:
    _implementation = importlib.import_module("checkml.report_utils")
except ModuleNotFoundError as error:
    if error.name == "checkml":
        raise ModuleNotFoundError("Reporting/evaluation moved to CheckML. Install 'robert[reporting]' or 'checkml'.") from error
    raise
sys.modules[__name__] = _implementation
