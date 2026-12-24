#!/usr/bin/env python3
"""Export hrx-system's libraries and headers from a finished loom_upstream build.

usage: export_upstream.py <hrx source> <hrx build> <prefix> <hrx revision>

Reads how HRX compiled and linked the loom_upstream stub (loom_upstream.cmake)
and writes a prefix with the same libraries in the same order, every header of
the include directories at its upstream path, and loom_upstream.cmake, which
defines the target loom_upstream_libraries and names the hrx-system revision.
Build the stub with
`ninja -d keeprsp`, or long link commands lose their arguments.
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HEADERS = {".h", ".hpp", ".inc", ".inl", ".def"}
LIBRARIES = {".a", ".o", ".lib", ".obj"}
STUB = "loom_upstream_stub"
# Arguments that name the stub's own outputs; the pairs also take the next one.
COMPILE_PAIRS = {"-o", "-c", "-MF", "-MT", "-MQ", "/c"}
COMPILE_DROP = re.compile(r"^(-MMD|[-/]F[odp].*|[-/]showIncludes|[-/]nologo|--|[-/]TC|-clang:-M.*)$")
LINK_DROP = re.compile(r"^([-/](out|implib|pdb|version|machine|nologo|dll|manifest\w*)(:.*)?|-shared|-fPIC"
                       r"|-Wl,-soname,.*|-Wl,--dependency-file=.*)$", re.IGNORECASE)


def split(command, windows):
    """Splits a command line as the platform's compilers do."""
    if not windows:
        return shlex.split(command)
    # Backslashes are ordinary characters, except before a quote: there each
    # pair is one backslash, and an odd one makes the quote part of the word.
    words, word, quoted = [], None, False
    for backslashes, quote, space, other in re.findall(r'(\\*)(?:(")|(\s+)|([^\\"\s]|$))', command):
        if quote:
            word = (word or "") + "\\" * (len(backslashes) // 2)
            if len(backslashes) % 2:
                word += '"'
            else:
                quoted = not quoted
            continue
        if backslashes or other or quoted and space:
            word = (word or "") + backslashes + other + (space if quoted else "")
        if space and not quoted and word is not None:
            words.append(word)
            word = None
    return words if word is None else [*words, word]


def commands(build, windows):
    """The stub's compile and link arguments, without the tools' names."""
    lines = subprocess.run(["ninja", "-C", str(build), "-t", "commands", "loom_upstream"],
                           check=True, capture_output=True, text=True).stdout.splitlines()
    compiles = [line for line in lines if re.search(rf"{STUB}\.c(\s|\"|$)", line)]
    if len(compiles) != 1 or not lines:
        raise SystemExit(f"export_upstream: expected one compile command of {STUB}.c, found {len(compiles)}")
    link = lines[-1]
    # CMake chains the pre- and post-link steps with &&; the link names the output.
    parts = [part for part in link.split("&&") if re.search(r"-shared\b|/dll\b", part, re.IGNORECASE)]
    if len(parts) != 1:
        raise SystemExit("export_upstream: cannot find the link command of loom_upstream")
    words = split(parts[0], windows)
    # On Windows: cmake -E vs_link_dll ... -- python ... --iree-native-linker <linker> ...
    start = max((n for n, word in enumerate(words) if word in ("--", "--iree-native-linker")), default=-1)
    words = words[start + 1:]
    expanded = []
    for word in words:
        if word.startswith("@"):
            expanded += split((build / word[1:]).read_text(encoding="utf-8"), windows)
        else:
            expanded.append(word)
    return split(compiles[0], windows), expanded


def compile_interface(words, build, windows):
    """Include directories in order as (kind, path), and the remaining flags."""
    first = next(n for n, word in enumerate(words) if re.match(r"^[-/](D|I|O|W|f|std|isystem|imsvc)", word))
    includes, flags, rest = [], [], iter(words[first:])
    for word in rest:
        if word in ("-isystem", "-imsvc", "/imsvc", "-I", "/I"):
            includes.append(("SYSTEM" if "I" not in word else "", next(rest)))
        elif match := re.match(r"^(-isystem|[-/]imsvc|[-/]I|[-/]external:I)(.+)$", word):
            includes.append(("" if match[1][1:] == "I" else "SYSTEM", match[2]))
        elif word in COMPILE_PAIRS:
            next(rest, None)
        # -MD writes a dependency file, but for MSVC it selects the C runtime.
        elif not COMPILE_DROP.match(word) and STUB not in word and (windows or word != "-MD"):
            flags.append(word)
    return [(kind, (build / path).resolve()) for kind, path in includes], flags


def link_interface(linked, build, windows):
    """What to link, in order, and the files to copy as {path: name in lib/}."""
    # With clang, CMake passes the link's depfile in two words.
    linked = [word for n, word in enumerate(linked) if not word.startswith("--dependency-file=")
              and not (word == "-Xlinker" and "".join(linked[n + 1:n + 2]).startswith("--dependency-file="))]
    libraries, numbers, words = [], {}, iter(linked[1:])
    for word in words:
        path = build / word
        if word == "-o":
            next(words)
        elif STUB in word or LINK_DROP.match(word):
            continue
        elif path.suffix in LIBRARIES and path.is_file():
            # Numbered: many object files share a name. On Windows by number
            # alone, as the linker limits the length of a response file's line.
            numbers.setdefault(path, f"{len(numbers):04}" + (path.suffix if windows else f"-{path.name}"))
            libraries.append(f"${{CMAKE_CURRENT_LIST_DIR}}/lib/{numbers[path]}")
        elif path.suffix in LIBRARIES and (os.sep in word or "/" in word):
            raise SystemExit(f"export_upstream: {word} is linked but was not built")
        elif windows and word.startswith("/"):
            # CMake takes /OPTION for a file to depend on; the linkers accept both.
            libraries.append(f"-{word[1:]}")
        else:
            libraries.append(word)
    if not numbers:
        raise SystemExit("export_upstream: the link command names no libraries")
    return libraries, numbers


def cmake_file(revision, interface, flags, libraries):
    """The text of the prefix's loom_upstream.cmake."""

    def block(command, scope, values):
        return "\n".join([f"{command}(loom_upstream_libraries {scope}",
                          *(f"  [==[{value}]==]" if "$" not in value else f'  "{value}"' for value in values), ")"])

    text = ["# Written by export_upstream.py.", f'set(LOOM_UPSTREAM_REVISION "{revision}")',
            "add_library(loom_upstream_libraries INTERFACE)"]
    for kind, path in interface:
        text.append(block("target_include_directories", f"{kind} INTERFACE".strip(), [path]))
    # As definitions, CMake quotes their values again.
    defines = [flag[2:] for flag in flags if flag[:2] in ("-D", "/D")]
    text.append(block("target_compile_definitions", "INTERFACE", [d for d in defines if d != "loom_upstream_EXPORTS"]))
    text.append(block("target_compile_options", "INTERFACE", [f for f in flags if f[:2] not in ("-D", "/D")]))
    text.append(block("target_link_libraries", "INTERFACE", libraries))
    return "\n".join(text) + "\n"


def export(source, build, prefix, revision):
    windows = os.name == "nt"
    source, build = source.resolve(), build.resolve()
    compiled, linked = commands(build, windows)
    includes, flags = compile_interface(compiled, build, windows)
    if prefix.exists():
        shutil.rmtree(prefix)
    (prefix / "lib").mkdir(parents=True)

    def exported(path):
        """Where a directory of the source or build tree goes in the prefix."""
        for root, name in ((build, "include/build"), (source, "include/source")):
            if path.is_relative_to(root):
                return Path(name) / path.relative_to(root)
        return None

    interface = []
    for kind, path in dict.fromkeys(includes):
        target = exported(path)
        interface.append((kind, f"${{CMAKE_CURRENT_LIST_DIR}}/{target.as_posix()}" if target else path.as_posix()))
        if target is None or not path.is_dir():
            continue
        for directory, names, files in os.walk(path):
            # The build tree may lie inside the source tree.
            names[:] = [n for n in names if n not in (".git", "CMakeFiles")
                        and (path.is_relative_to(build) or Path(directory, n) != build)]
            for name in files:
                if Path(name).suffix in HEADERS:
                    to = prefix / target / Path(directory, name).relative_to(path)
                    if not to.exists():
                        to.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(Path(directory, name), to)

    libraries, numbers = link_interface(linked, build, windows)
    for path, name in numbers.items():
        shutil.copyfile(path, prefix / "lib" / name)
    (prefix / "loom_upstream.cmake").write_text(cmake_file(revision, interface, flags, libraries), encoding="utf-8")
    shutil.copyfile(source / "LICENSE", prefix / "LICENSE")
    print(f"export_upstream: {len(numbers)} libraries and objects, {len(interface)} include directories")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    export(*map(Path, sys.argv[1:4]), sys.argv[4])
