"""Compatibility import; implementation is maintained by the CheckML package."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("checkml.report_utils")
