"""Experimental Demucs adapter placeholder.

Demucs is not used by the default VNLB pipeline and is not treated as a
reliable narrator-vs-source separator.
"""

from __future__ import annotations


def is_demucs_available() -> bool:
    """Return whether the optional Demucs package is installed."""

    try:
        import demucs  # type: ignore  # noqa: F401
    except Exception:
        return False
    return True
