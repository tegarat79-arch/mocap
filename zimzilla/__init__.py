"""Scavenger — a private red-team agent built on ZimZilla.

The import package remains ``zimzilla`` for upstream compatibility. Scavenger
keeps the green-on-black streaming TUI, scoped tooling, and provider framework,
with OpenKilo inference and the Obscura browser selected by default.
"""

PRODUCT_NAME = "Scavenger"
__version__ = "1.1.0"
__all__ = ["PRODUCT_NAME", "__version__"]
