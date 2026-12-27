"""Desktop package initialization before importing Qt modules."""

from robert._internal._runtime import configure_windows_qt

configure_windows_qt()
