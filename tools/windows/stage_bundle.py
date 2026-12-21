#!/usr/bin/env python3
"""Copy the DLLs a Windows Gufo bundle needs, computed, into a directory.

The bundle is the import closure (normal and delay imports, read by
check_bundle.py) of the given programs, plus the libraries Gufo opens itself
(src/platform/os/runtime_libraries.json) and what the vendor runtimes open
themselves (tools/ci/vendor-runtime-loads.json). Each DLL comes from the first
search directory that has it; list the output first when it already holds
installed files. A library that cannot be found, and an SDK
library a shipped binary names that is neither bundled nor declared unused,
fail the staging: nothing is dropped by name, and nothing missing is found
only at run time.

--build-tree stages the HIP runtime beside gufo.exe in a build directory:
it copies what it finds in the search directories and leaves the rest
(vcpkg and the build's own DLLs) to the build.
"""

import argparse
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ci"))
import check_bundle  # noqa: E402
import runtime_bundle  # noqa: E402

MANIFEST = "runtime-libraries.txt"


def copy_file(source, target):
    """Copy unless target already is an up-to-date copy (as cmake -E copy_if_different)."""
    if target.is_file() and target.stat().st_size == source.stat().st_size \
            and target.stat().st_mtime >= source.stat().st_mtime:
        return
    shutil.copy2(source, target)


def copy_tree(source, target):
    for path in sorted(source.rglob("*")):
        if path.is_file():
            (target / path.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
            copy_file(path, target / path.relative_to(source))


def index(directories):
    """Lower-case DLL file name -> path, from the first directory that has it."""
    found = {}
    for directory in directories:
        for path in sorted(Path(directory).glob("*")):
            if path.is_file() and path.suffix.lower() == ".dll":
                found.setdefault(path.name.lower(), path)
    return found


def stage(output, roots, search, registry, vendor, extensions, build_tree=False):
    """Copy the closure into output; returns (copied names, required registry names, problems)."""
    output = Path(output)
    available = index(search)
    problems, required = [], []
    pending = [Path(root) for root in roots]
    if registry is not None:
        for name, pattern in runtime_bundle.required(registry, "windows", extensions):
            matches = sorted(n for n in available if runtime_bundle.matches(pattern, n, "windows"))
            if not matches:
                problems.append(f"no {pattern} to bundle, which Gufo opens itself ({name})")
                continue
            required += [available[n].name for n in matches]
            pending += [available[n] for n in matches]
    drivers = [pattern for _, pattern in runtime_bundle.forbidden(registry, "windows")] if registry else []
    closure = {}
    while pending:
        path = pending.pop(0)
        key = path.name.lower()
        if key in closure:
            continue
        closure[key] = path
        for dependency in sorted(check_bundle.imported_dlls(path)):
            if check_bundle.is_system_dll(dependency) or dependency in check_bundle.DRIVER_DLLS:
                continue
            if any(runtime_bundle.matches(pattern, dependency, "windows") for pattern in drivers):
                continue
            if dependency in closure:
                continue
            if dependency in available:
                pending.append(available[dependency])
            elif not build_tree:
                problems.append(f"{path.name} imports {dependency}, which no search directory has")
        for load in vendor["loads"]:
            if load["by"].lower() != key:
                continue
            for pattern in load.get("beside", []):
                found = [p for n, p in available.items() if runtime_bundle.matches(pattern, n, "windows")]
                if not found:
                    problems.append(f"{path.name} opens {pattern}, which no search directory has: {load['why']}")
                pending += found
            if "data" in load:
                data = path.parent / load["data"]
                if not data.is_dir():
                    problems.append(f"{path.name} reads {load['data']} beside it, which {path.parent} lacks")
                elif (output / load["data"]).resolve() != data.resolve():
                    copy_tree(data, output / load["data"])
    output.mkdir(parents=True, exist_ok=True)
    for key, path in sorted(closure.items()):
        target = output / path.name
        if target.resolve() != path.resolve():
            copy_file(path, target)
    if not build_tree:
        shipped = {p.name.lower() for p in output.glob("*")}
        binaries = {p.name: p for p in output.glob("*") if p.suffix.lower() in (".dll", ".exe")}
        problems += runtime_bundle.tripwire({"windows": vendor}, "windows", shipped, set(available),
                                            binaries)
        stale = runtime_bundle.unused_declarations({"windows": vendor}, "windows", set(available))
        problems += [f"{pattern} is declared unused but no search directory has it" for pattern in stale]
    return sorted(closure), sorted(set(required)), problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, action="append", required=True,
                        help="a program or module of the bundle (repeatable)")
    parser.add_argument("--search", type=Path, action="append", required=True,
                        help="a directory to take DLLs from, in order (repeatable)")
    parser.add_argument("--source", type=Path, default=runtime_bundle.ROOT,
                        help="Gufo source tree with the runtime library registry")
    parser.add_argument("--gufo", type=Path, help="gufo.exe whose built extensions select registry libraries")
    parser.add_argument("--build-tree", action="store_true")
    args = parser.parse_args()
    vendor = runtime_bundle.load_vendor()["windows"]
    registry = extensions = None
    if not args.build_tree:
        registry = runtime_bundle.load_registry(args.source)
        extensions = runtime_bundle.gufo_extensions(args.gufo or args.root[0])
    try:
        copied, required, problems = stage(args.output, args.root, args.search, registry, vendor,
                                           extensions, args.build_tree)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if problems:
        parser.exit(1, "\n".join(problems) + "\n")
    if not args.build_tree:
        # check_bundle.py requires each of these in the final bundle.
        (args.output / MANIFEST).write_text("".join(f"{name}\n" for name in required), encoding="utf-8")
    print(f"Staged {len(copied)} images and their data into {args.output}")


if __name__ == "__main__":
    main()
