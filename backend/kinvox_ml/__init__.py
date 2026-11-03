"""Kinvox ML package.

Includes a lightweight stat-based path finder fallback for 9p / virtualized container
filesystems where `os.listdir()` may truncate directories exceeding 34 entries.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys

_PKG_DIR = os.path.dirname(__file__)


class _KinvoxSubpackageFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path=None, target=None):
        if not fullname.startswith("kinvox_ml."):
            return None
        rel = fullname[len("kinvox_ml.") :].replace(".", os.sep)
        pkg_init = os.path.join(_PKG_DIR, rel, "__init__.py")
        if os.path.isfile(pkg_init):
            return importlib.util.spec_from_file_location(
                fullname,
                pkg_init,
                submodule_search_locations=[os.path.join(_PKG_DIR, rel)],
            )
        mod_file = os.path.join(_PKG_DIR, f"{rel}.py")
        if os.path.isfile(mod_file):
            return importlib.util.spec_from_file_location(fullname, mod_file)
        return None


if not any(type(f).__name__ == "_KinvoxSubpackageFinder" for f in sys.meta_path):
    sys.meta_path.append(_KinvoxSubpackageFinder())
