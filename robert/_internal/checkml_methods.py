"""Legacy Word API; provenance remains available without the reporting extra."""
from robert._internal._provenance import find_curation, record_curation, load_evaluation_artifacts


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    from checkml import methods_report
    return getattr(methods_report, name)
