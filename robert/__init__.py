from robert._internal._compat import install as _install_import_aliases
from robert._internal._runtime import configure_environment

_install_import_aliases()
del _install_import_aliases
configure_environment()

__all__ = ("RobertModel",)


def __getattr__(name: str):
    if name == "RobertModel":
        from robert.api import RobertModel

        return RobertModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
