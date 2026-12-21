"""Top-level package for SCE-UA."""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sceua.sceua import CCallback, Result, minimize

try:
    __version__ = version("sceua")
except PackageNotFoundError:
    __version__ = "999"

_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    "CCallback": ("sceua.sceua", "CCallback"),
    "Result": ("sceua.sceua", "Result"),
    "minimize": ("sceua.sceua", "minimize"),
}

__all__ = [
    "CCallback",
    "Result",
    "__version__",
    "minimize",
]


def __dir__() -> list[str]:
    return __all__


def __getattr__(name: str) -> object:
    if name in _LAZY_IMPORTS:
        module_path, attr = _LAZY_IMPORTS[name]
        import importlib

        mod = importlib.import_module(module_path)
        val = mod if attr is None else getattr(mod, attr)
        globals()[name] = val
        return val
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


if os.environ.get("EAGER_IMPORT", "") not in ("", "0"):
    for _name in _LAZY_IMPORTS:
        __getattr__(_name)
