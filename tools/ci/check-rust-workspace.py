#!/usr/bin/env python3
"""Check that Cargo, the static library, and CMake expose every Rust component."""
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[2]
# Rust components live beside the C++ code of their layer, anywhere under src/
# except the model and family trees.
EXCLUDED = ('src/models/', 'src/families/')
# Shared by the tests of other crates; it must not reach the static library.
TEST_ONLY = 'tests/support/rust'


def check(root):
    workspace = tomllib.loads((root / 'Cargo.toml').read_text())['workspace']['members']
    discovered = {path for p in (root / 'src').rglob('Cargo.toml')
                  if not (path := p.parent.relative_to(root).as_posix()).startswith(EXCLUDED)
                  and 'target' not in p.parts}
    discovered.add(TEST_ONLY)
    errors = []
    if set(workspace) != discovered:
        errors.append(f'workspace members differ from component manifests: {set(workspace) ^ discovered}')
    crates = {tomllib.loads((root / p / 'Cargo.toml').read_text())['package']['name']: p
              for p in workspace}
    manifests = {name: tomllib.loads((root / p / 'Cargo.toml').read_text())
                 for name, p in crates.items()}
    linked = set()

    def visit(name):
        if name in linked:
            return
        linked.add(name)
        for dependency in manifests[name].get('dependencies', {}):
            if dependency in crates:
                visit(dependency)

    visit('gufo-rust')
    test_only = {name for name, path in crates.items() if path == TEST_ONLY}
    if linked & test_only:
        errors.append(f'crates for tests linked through gufo-rust: {linked & test_only}')
    if missing := set(crates) - linked - test_only:
        errors.append(f'crates not linked through gufo-rust: {missing}')
    direct = {name.replace('-', '_') for name in manifests['gufo-rust']['dependencies'] if name in crates}
    externs = set(re.findall(r'^extern crate (\w+);', (root / 'src/platform/ffi/rust_bundle/src/lib.rs').read_text(), re.M))
    if direct != externs:
        errors.append(f'gufo-rust dependencies and extern crates differ: {direct ^ externs}')
    expected = {p + '/include' for p in workspace if (root / p / 'include').is_dir()}
    cmake = (root / 'src/platform/ffi/rust_bundle/CMakeLists.txt').read_text()
    includes = set(re.findall(r'\$\{PROJECT_SOURCE_DIR\}/(src/[^;" ]+/include)', cmake))
    if includes != expected:
        errors.append(f'CMake include directories differ from component headers: {includes ^ expected}')
    return errors


if __name__ == '__main__':
    errors = check(ROOT)
    if errors:
        raise SystemExit('\n'.join(errors))
    print('PASS: Rust workspace, static library and CMake registrations agree')
