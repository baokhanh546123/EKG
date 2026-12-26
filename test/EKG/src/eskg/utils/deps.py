"""Optional dependency loading."""

from __future__ import annotations


def import_optional(module_name: str, purpose: str):
    try:
        return __import__(module_name, fromlist=["_"])
    except ImportError as exc:
        raise RuntimeError(f"Missing dependency '{module_name}' required for {purpose}") from exc
