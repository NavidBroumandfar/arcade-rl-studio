"""Single runtime version surface backed by installed package metadata."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version


def package_version() -> str:
    """Return the installed distribution version with a truthful source fallback."""

    try:
        return version("arcade-rl-studio")
    except PackageNotFoundError:
        return "0.0.0+uninstalled"


__version__ = package_version()

__all__ = ["__version__", "package_version"]
