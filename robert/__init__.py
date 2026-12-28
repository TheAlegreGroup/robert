from robert._internal._compat import install as _install_import_aliases
from robert._internal._runtime import configure_environment

_install_import_aliases()
del _install_import_aliases
configure_environment()

__all__ = ("robert", "RobertRun")


def __getattr__(name: str):
    if name in {"robert", "RobertRun", "RobertModel"}:
        from robert import api
        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
