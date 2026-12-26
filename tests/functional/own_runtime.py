"""Importing this gives the servers that this process starts a server list of
their own.

The servers of one user find each other in the data directory and log it.
Without this, a test would meet the servers of the user and of tests running
beside it, and they would list the test's. Models and extensions stay where they
are.
"""

import os
from pathlib import Path
import tempfile

if os.name != "nt":  # Windows has no such list.
    _user = Path(os.environ.get("XDG_DATA_HOME")
                 or Path(os.environ.get("HOME") or "/", ".local/share"), "gufo")
    os.environ["GUFO_MODELS_DIR"] = (
        os.environ.get("GUFO_MODELS_DIR") or str(_user / "models"))
    os.environ["GUFO_EXTENSIONS_DIR"] = (
        os.environ.get("GUFO_EXTENSIONS_DIR") or str(_user / "extensions"))
    # Removed when this process ends.
    _directory = tempfile.TemporaryDirectory(prefix="gufo-", ignore_cleanup_errors=True)
    os.environ["XDG_DATA_HOME"] = _directory.name
