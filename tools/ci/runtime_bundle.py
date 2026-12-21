#!/usr/bin/env python3
"""What a Gufo bundle must ship besides the import closure of its programs.

Packaging computes a bundle from import tables (ELF DT_NEEDED through the ELF
loader, PE normal and delay imports). Two declared lists cover the libraries
no import table names, and this module turns them into packaging failures:

- src/platform/os/runtime_libraries.json, every library Gufo opens itself
  (tools/ci/check-runtime-libraries.py keeps it complete);
- tools/ci/vendor-runtime-loads.json, the libraries and data that the
  vendor runtimes Gufo ships open themselves.

The tripwire reads every shipped vendor binary for library file names. A name
that the SDK or closure holds but the bundle lacks fails the package unless
the vendor list declares why the runtime never needs it. Nothing is dropped by
name: a library missing from the bundle is a packaging error, never a
run-time one.
"""

import fnmatch
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path('src/platform/os/runtime_libraries.json')
VENDOR = Path(__file__).resolve().with_name('vendor-runtime-loads.json')
PROVIDERS = ('bundle', 'system', 'driver', 'host')
SYSTEMS = ('linux', 'windows')

# A library file name inside a binary: ASCII (ELF sonames, Windows ANSI
# strings) or UTF-16LE (Windows wide strings). Bare suffixes and paths are not
# names.
_NAME = rb'[A-Za-z0-9_][A-Za-z0-9_.+-]*?'
_ELF_NAME = re.compile(rb'(?<![A-Za-z0-9_.+/-])(lib' + _NAME + rb'\.so(?:\.[0-9]+)*)(?![A-Za-z0-9_.+-])')
_PE_NAME = re.compile(rb'(?<![A-Za-z0-9_.+-])(' + _NAME + rb'\.dll)(?![A-Za-z0-9_.+-])', re.IGNORECASE)
_PE_WIDE = re.compile(rb'(?<![A-Za-z0-9_.+-]\x00)((?:[A-Za-z0-9_.+-]\x00){1,80}\.\x00[dD]\x00[lL]\x00[lL]\x00)')


def load_registry(source=ROOT):
    """The registry of a Gufo source tree, validated."""
    path = Path(source) / REGISTRY
    try:
        registry = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise ValueError(f'{path} is missing: the bundle cannot be checked') from None
    names = set()
    for entry in registry['libraries']:
        if entry['name'] in names:
            raise ValueError(f'runtime library {entry["name"]} is declared twice')
        names.add(entry['name'])
        if entry['provided_by'] not in PROVIDERS:
            raise ValueError(f'{entry["name"]}: unknown provider {entry["provided_by"]}')
        if not any(system in entry for system in SYSTEMS) or not entry.get('sources'):
            raise ValueError(f'{entry["name"]}: needs a file name and its sources')
    return registry


def load_vendor(path=VENDOR):
    vendor = json.loads(Path(path).read_text(encoding='utf-8'))
    for system in SYSTEMS:
        for entry in vendor[system]['loads']:
            if not entry.get('why') or not entry.get('by'):
                raise ValueError(f'{system} vendor load needs "by" and "why": {entry}')
        for name, why in vendor[system]['unused'].items():
            if not why:
                raise ValueError(f'{system}: unused vendor library {name} needs a reason')
    return vendor


def matches(pattern, name, system):
    if system == 'windows':
        return fnmatch.fnmatchcase(name.lower(), pattern.lower())
    return fnmatch.fnmatchcase(name, pattern)


def built_extensions(version_text):
    """Extension directory names from `gufo --version`'s "Built extensions:" list."""
    extensions = set()
    listing = False
    for line in version_text.splitlines():
        if line.startswith('Built extensions:'):
            listing = True
        elif listing and line.startswith('  ') and not line.startswith('  provider '):
            extensions.add(line.split()[0])
        elif listing and not line.startswith('  '):
            listing = False
    if not extensions:
        raise ValueError('gufo --version lists no built extensions')
    return extensions


def gufo_extensions(executable, runner=None):
    command = [*(runner or []), str(executable), '--version']
    return built_extensions(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


def required(registry, system, extensions):
    """(name, file pattern) of every registry library the bundle must ship."""
    return [(entry['name'], entry[system]) for entry in registry['libraries']
            if entry['provided_by'] == 'bundle' and system in entry
            and entry.get('extension', None) in (None, *extensions)]


def forbidden(registry, system):
    """Patterns that must not be shipped: a driver's own libraries."""
    return [(entry['name'], entry[system]) for entry in registry['libraries']
            if entry['provided_by'] == 'driver' and system in entry]


def check_registry(registry, system, extensions, names):
    """Problems with a bundle holding the library file names `names`."""
    problems = []
    for name, pattern in required(registry, system, extensions):
        if not any(matches(pattern, shipped, system) for shipped in names):
            problems.append(f'bundle lacks {pattern}, which Gufo opens itself ({name}, '
                            f'{REGISTRY.as_posix()})')
    for name, pattern in forbidden(registry, system):
        for shipped in sorted(names):
            if matches(pattern, shipped, system):
                problems.append(f'bundle ships {shipped}, which must come from its driver ({name})')
    return problems


def library_names(data, system):
    """Library file names a binary mentions."""
    if system == 'linux':
        return {match.decode() for match in _ELF_NAME.findall(data)}
    found = {match.decode().lower() for match in _PE_NAME.findall(data)}
    found |= {match.decode('utf-16-le').lower() for match in _PE_WIDE.findall(data)}
    return found


def tripwire(vendor, system, shipped, available, binaries):
    """Names the shipped vendor binaries mention that the SDK has but the bundle lacks.

    shipped and available are sets of file names (lower case on Windows);
    binaries maps a shipped binary's name to its path.
    """
    unused = vendor[system]['unused']
    problems = []
    for binary, path in sorted(binaries.items()):
        for name in sorted(library_names(Path(path).read_bytes(), system)):
            # A library names its own soname and development link.
            if name in shipped or name not in available or Path(path).name.startswith(name):
                continue
            if any(matches(pattern, name, system) for pattern in unused):
                continue
            problems.append(f'{binary} names {name}, which the SDK has and the bundle lacks; '
                            f'bundle it or declare it unused in {VENDOR.relative_to(ROOT).as_posix()}')
    return problems


def unused_declarations(vendor, system, available):
    """Declared-unused patterns no SDK file matches any more (stale)."""
    return [pattern for pattern in vendor[system]['unused']
            if not any(matches(pattern, name, system) for name in available)]
