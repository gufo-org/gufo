"""Run a clang-cl HIP compile through ccache, which alone could not cache it.

ccache rejects /clang: options as unsupported and compiles such objects
uncached; every HIP compile has one (/clang:-O3). Prefixed with
--ccache-skip, ccache passes the option on and still hashes it.

ccache hands clang-cl the object as /Fo. Under /Fo, clang-cl writes the
device image and the .hipfb into the working directory, named after the
source, so two sources of the same name compiling at once swap device code.
Each object therefore compiles in "<object>.cwd" beside it, removed after.

Usage: python hip_ccache_cwd.py <ccache> [setting=value ...] <clang-cl> <args>
with the object given as -o <absolute path>.
"""
import os
import shutil
import subprocess
import sys


def main(argv):
    command = []
    for arg in argv[1:]:
        if arg.startswith(("/clang:", "-clang:")):
            command.append("--ccache-skip")
        command.append(arg)
    try:
        obj = command[command.index("-o") + 1]
    except (ValueError, IndexError):
        sys.exit("hip_ccache_cwd.py: the compile has no -o <object>")
    if not os.path.isabs(obj):
        sys.exit(f"hip_ccache_cwd.py: the object path {obj} is not absolute")
    cwd = obj + ".cwd"
    os.makedirs(cwd, exist_ok=True)
    try:
        return subprocess.run(subprocess.list2cmdline(command), cwd=cwd).returncode
    finally:
        shutil.rmtree(cwd, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
