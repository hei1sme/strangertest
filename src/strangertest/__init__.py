"""Run a pipeline on groups it has never seen, then give a verdict with reasons."""

from .gate import Finding, Result, Settings, check

__all__ = ["Finding", "Result", "Settings", "check"]
__version__ = "0.1.0"
