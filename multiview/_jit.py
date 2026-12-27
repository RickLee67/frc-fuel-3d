"""Wrapper around numba. Without numba everything runs as plain Python: same results, just much slower.

numba keeps compiled code on disk for the next run, but it only checks whether the function's own file has changed. If a
function calls one in another file and that file changes, numba keeps running the old version. So the cache here is
keyed by the contents of the file plus every package file it imports, directly or not, and a change in any of them
triggers a recompile.
"""
from __future__ import annotations

import ast
import hashlib
import shutil
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def _read(path: Path) -> tuple[bytes, list[str]]:
    """Source of one module, and the package modules it imports directly."""
    source = path.read_bytes()
    used = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            used += [node.module] if node.module else [alias.name for alias in node.names]
    return source, used


@lru_cache(maxsize=None)
def cache_folder(name: str, package: Path = _PACKAGE) -> Path:
    """Folder for one module's compiled code. Changed sources get a new folder, and the old ones are deleted."""
    sources: dict[str, bytes] = {}
    waiting = [name]
    while waiting:
        path = package / f"{waiting.pop()}.py"
        if path.stem not in sources and path.is_file():
            sources[path.stem], used = _read(path)
            waiting += used
    digest = hashlib.sha256()
    for _, source in sorted(sources.items()):
        digest.update(source)
    folder = package / "__pycache__" / f"{name}-{digest.hexdigest()[:16]}"
    if not folder.exists():
        for outdated in folder.parent.glob(f"{name}-*"):
            shutil.rmtree(outdated, ignore_errors=True)
    return folder


try:
    import numba
    from numba.core import config
except ImportError:  # pragma: no cover - only runs without numba
    def njit(**_options) -> Callable[[Callable], Callable]:
        return lambda function: function
else:
    # Keep fastmath off. It lets the compiler reorder the math, so freshly compiled code and code loaded from
    # the cache round differently. The choices made later amplify that, and analyzing the same match twice would
    # not give exactly the same result.
    _DEFAULTS = {"error_model": "numpy"}

    def njit(**options) -> Callable[[Callable], Callable]:
        def compiled(function: Callable) -> Callable:
            usual = config.CACHE_DIR
            config.CACHE_DIR = str(cache_folder(function.__module__.rpartition(".")[2]))
            try:
                return numba.njit(**{**_DEFAULTS, **options})(function)
            finally:
                config.CACHE_DIR = usual

        return compiled
