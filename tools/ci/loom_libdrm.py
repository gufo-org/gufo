#!/usr/bin/env python3
"""Fetches the libdrm archive hrx-system pins with git instead of over HTTP.

gitlab.freedesktop.org refuses its archive URLs to CI at times (HTTP 429) while
it serves the same commit to git. `git archive` with bzip2 gives the archive
GitLab serves, byte for byte. URL and SHA-256 come from hrx-system's
MODULE.cmake.lock, which then names the local file; hrx-system still checks
the hash. When anything goes wrong the lock file stays as it is and
hrx-system downloads the archive itself.

Usage: loom_libdrm.py <hrx-source> <directory for the archives>
"""

import bz2
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

URL = re.compile(r"(https://gitlab\.freedesktop\.org/[\w./-]+?)/-/archive/([0-9a-f]{40})/([\w.-]+)\.tar\.bz2")
ENTRY = re.compile(rf'set\(IREE_DEP_(\w+)_URLS\s+"({URL.pattern})"\s*\)')


def git_archive(repository, commit, prefix):
    """The commit's tree as GitLab archives it; ignores line-ending settings."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        def git(*arguments):
            return subprocess.run(
                # A stalled transfer ends by itself: on Windows the timeout below
                # does not stop git's helper processes.
                ["git", "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=60", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "tar.umask=0002", *arguments],
                cwd=directory, check=True, stdout=subprocess.PIPE, timeout=180).stdout
        git("init", "--quiet")
        git("fetch", "--quiet", "--depth", "1", repository, commit)
        return bz2.compress(git("archive", "--format=tar", f"--prefix={prefix}/", commit))


def localize(source, out):
    """Points the lock file at local archives; returns how many it replaced."""
    lock = source / "MODULE.cmake.lock"
    text = lock.read_bytes().decode()
    replaced = 0
    entries = ENTRY.findall(text)
    if not entries:
        print("::warning::loom_libdrm.py: no gitlab.freedesktop.org archive in MODULE.cmake.lock; "
              "update the pattern, or drop this step if hrx-system no longer uses one")
    for name, url, repository, commit, prefix in entries:
        try:
            expected = re.search(rf'set\(IREE_DEP_{name}_SHA256 "([0-9a-f]{{64}})"\)', text)[1]
            archive = git_archive(f"{repository}.git", commit, prefix)
            actual = hashlib.sha256(archive).hexdigest()
            if actual != expected:
                raise ValueError(f"the archive made with git has SHA-256 {actual}, hrx-system pins {expected}")
        except (OSError, TypeError, ValueError, subprocess.SubprocessError) as error:
            print(f"::warning::{prefix}: {error}; hrx-system downloads {url} instead")
            continue
        out.mkdir(parents=True, exist_ok=True)
        local = out.resolve() / f"{prefix}.tar.bz2"
        local.write_bytes(archive)
        text = text.replace(f'"{url}"', f'"{local.as_posix()}"')
        lock.write_bytes(text.encode())
        print(f"{prefix}: fetched with git, SHA-256 as pinned")
        replaced += 1
    return replaced


if __name__ == "__main__":
    localize(Path(sys.argv[1]), Path(sys.argv[2]))
