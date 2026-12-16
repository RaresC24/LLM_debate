"""Resolve runtime directories from the process environment."""

import os
from pathlib import Path

from arena.tuning.constants import (
    DATA_DIR_ENV,
    DEFAULT_DATA_DIR,
    DEFAULT_RUNS_DIR,
    RUNS_DIR_ENV,
)


def data_directory():
    """Return the configured data folder, falling back to the project default.

    ARENA_DATA_DIR is read when the function is called so callers can configure
    the path through the process environment without editing Python files.
    """
    return Path(os.getenv(DATA_DIR_ENV) or DEFAULT_DATA_DIR)


def runs_directory():
    """Return the configured training-artifact folder or its default path.

    Training runs, adapters, metrics, and exported models are stored below this
    directory unless ARENA_RUNS_DIR points somewhere else.
    """
    return Path(os.getenv(RUNS_DIR_ENV) or DEFAULT_RUNS_DIR)
