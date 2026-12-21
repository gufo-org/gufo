#!/usr/bin/env python3
"""Keep src/platform/os/runtime_libraries.json complete.

Packaging bundles the import closure of Gufo's programs plus every library
the registry declares (tools/ci/runtime_bundle.py). A library Gufo opens
itself but the registry omits would be dropped from a package and fail only
at run time, so this check rejects, under src/:

- a call that opens or probes a library (dlopen, LoadLibrary*,
  GetModuleHandle*, platform::Library, LoadModule, ModuleLoaded,
  __HrLoadAllImportsForDll) in a file that no registry entry lists;
- a library file name in a string literal, or a /DELAYLOAD in CMake, that
  no registry entry of that file declares;
- a registry entry whose source no longer opens anything.
"""

import argparse
import fnmatch
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path('src/platform/os/runtime_libraries.json')
SOURCE_SUFFIXES = {'.c', '.cc', '.cpp', '.h', '.hpp', '.rs'}
CMAKE_NAMES = ('CMakeLists.txt',)

CALL = re.compile(
    r'\b(?:dlopen|LoadLibrary(?:Ex)?[AW]?|GetModuleHandle(?:Ex)?[AW]?|LoadModule|ModuleLoaded|'
    r'__HrLoadAllImportsForDll)\s*\(|'
    r'\bLibrary\b(?!Error)\s*(?:[({]|>\s*\(|[A-Za-z_]\w*\s*[({;])')
LITERAL = re.compile(r'L?"([^"\\\n]*)"')
LIBRARY = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9_.+-]*\.(?:dll|DLL|so(?:\.[0-9]+)*)$')
DELAYLOAD = re.compile(r'/DELAYLOAD:([A-Za-z0-9_.+-]+)')
COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/', re.DOTALL)


def sources(root):
    src = root / 'src'
    for path in sorted(src.rglob('*')):
        if path.is_file() and (path.suffix in SOURCE_SUFFIXES or path.name in CMAKE_NAMES
                               or path.suffix == '.cmake'):
            yield path


def declared(registry, name, path):
    """Registry entries that declare file name `name` for the source `path`."""
    entries = []
    for entry in registry['libraries']:
        if path not in entry['sources']:
            continue
        for system in ('linux', 'windows'):
            pattern = entry.get(system)
            if pattern and fnmatch.fnmatchcase(name.lower() if system == 'windows' else name,
                                               pattern.lower() if system == 'windows' else pattern):
                entries.append(entry['name'])
    return entries


def check(root=ROOT):
    root = Path(root)
    registry = json.loads((root / REGISTRY).read_text(encoding='utf-8'))
    listed = {source for entry in registry['libraries'] for source in entry['sources']}
    loaders = set(registry['loaders']['sources'])
    not_loaded = {item['name']: item for item in registry.get('not_loaded', [])}
    problems = []
    opening = set()
    for path in sources(root):
        relative = path.relative_to(root).as_posix()
        text = path.read_text(encoding='utf-8', errors='replace')
        if path.suffix in SOURCE_SUFFIXES:
            code = COMMENT.sub('', text)
            if CALL.search(code):
                opening.add(relative)
                if relative not in listed and relative not in loaders:
                    problems.append(f'{relative} opens a library; declare it in {REGISTRY}')
            names = [match for match in LITERAL.findall(code) if LIBRARY.match(match)]
        else:
            names = DELAYLOAD.findall(text)
            if names:
                opening.add(relative)
        for name in names:
            if name in not_loaded and relative in not_loaded[name]['sources']:
                continue
            if not declared(registry, name, relative):
                problems.append(f'{relative} names library {name}, which no {REGISTRY} entry '
                                f'declares for that file')
    for entry in registry['libraries']:
        for source in entry['sources']:
            if not (root / source).is_file():
                problems.append(f'{entry["name"]}: source {source} does not exist')
            elif source not in opening:
                problems.append(f'{entry["name"]}: {source} no longer opens a library')
    for source in loaders:
        if source not in opening:
            problems.append(f'loader {source} no longer opens a library')
    for name, item in not_loaded.items():
        for source in item['sources']:
            if not (root / source).is_file() or f'"{name}"' not in (root / source).read_text():
                problems.append(f'not_loaded {name}: {source} no longer names it')
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    problems = check(args.root)
    if problems:
        print('\n'.join(problems), file=sys.stderr)
        return 1
    print(f'Every library Gufo opens is declared in {REGISTRY}.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
