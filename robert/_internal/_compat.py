"""Lazy aliases for imports and models saved before helpers moved subpackages."""

import importlib
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys

_INTERNAL = (
    'argument_parser', 'checkml_results', 'checkml_score', 'reproducibility',
    '_api_execution', '_api_preprocessing', '_api_worker', '_assessment',
    '_classification_validation', '_csv', '_curate_partition', '_curation_execution',
    '_cv', '_cv_execution', '_data_policy', '_errors', '_evaluation',
    '_generate_execution', '_metrics', '_mvl_candidates', '_mvl_search',
    '_nn_objective', '_output', '_parallel', '_param_codec', '_pfi_search',
    '_presentation', '_resources', '_rf_objective', '_runtime', '_screen_controls', '_shap',
)
_TOOLS = ('evaluate_bot_retrieval', 'evaluate_bot_support',
          'evaluate_workflow_summaries', 'export_bot_docs_knowledge')
ALIASES = {f'robert.{name}': f'robert._internal.{name}' for name in _INTERNAL}
ALIASES.update({f'robert.{name}': f'robert.tools.{name}' for name in _TOOLS})


class _AliasLoader(Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # Return the canonical module itself: caches, exception classes and
        # fitted preprocessing types must never have a second independent copy.
        sys.modules[module.__name__] = importlib.import_module(self.target)

    def get_filename(self, fullname):
        return find_spec(self.target).origin

    def get_code(self, fullname):
        # Keep older ``python -m`` invocations usable, including API workers.
        return find_spec(self.target).loader.get_code(self.target)


class _AliasFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        canonical = ALIASES.get(fullname)
        return spec_from_loader(fullname, _AliasLoader(canonical)) if canonical else None


def install():
    if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
