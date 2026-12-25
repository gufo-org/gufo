"""Importing this gives the servers that this process starts a runtime directory
of their own.

The servers of one user find each other there and log it. Without this, a test
would meet the servers of the user and of tests running beside it, and they
would list the test's.
"""

import os
import tempfile

# Short: a socket's path has at most 107 bytes. Removed when this process ends.
_directory = tempfile.TemporaryDirectory(prefix="gufo-", ignore_cleanup_errors=True)
os.environ["XDG_RUNTIME_DIR"] = _directory.name
