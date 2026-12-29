"""Errors that the command line reports without a traceback."""


class SupportIQError(Exception):
    """Base class for expected failures caused by input, data or artifacts."""
