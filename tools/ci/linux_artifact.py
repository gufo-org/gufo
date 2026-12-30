#!/usr/bin/env python3
"""Package Linux binaries with a relocatable RDNA 3.5 runtime; Nix is build-host only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npu_artifacts import check_artifacts, read_manifest
import ctest_bundle
import runtime_bundle


STORE = Path('/nix/store')
# GPU targets Gufo ships code for, mirroring src/runtime/hip/arch.hpp: the
# RDNA 3.5 parts gfx1150/gfx1151 and the RDNA 3 APU gfx1103 (Phoenix/Hawk
# Point). Tensile and hipBLASLt libraries carry the target architecture in
# their file name, and the ROCm closure also holds kernels for other GPUs
# (gfx942, gfx1030, gfx1101). Keep the kernels for every supported part and
# drop the rest: a package built for one target must not lose its GEMM
# kernels just because it is not built for another.
SUPPORTED_ARCHES = ('gfx1103', 'gfx1150', 'gfx1151')


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def runtime_path(source, root):
    return root / 'runtime' / source.relative_to(STORE)


def kernel_file(path):
    """False for a kernel file built only for GPUs Gufo does not support."""
    architectures = re.findall(r'gfx[0-9a-f]+', path.name)
    return not architectures or all(arch in SUPPORTED_ARCHES for arch in architectures)


def copy_runtime(source, root):
    destination = runtime_path(source, root)
    if destination.exists() or destination.is_symlink():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        # Bundle the target too: a lib/ link may point outside every scanned
        # lib/ directory (XRT installs under opt/xilinx/xrt/lib).
        resolved = source.resolve(strict=True)
        copy_runtime(resolved, root)
        target = runtime_path(resolved, root)
        destination.symlink_to(os.path.relpath(target, destination.parent))
    else:
        shutil.copyfile(source, destination)
        destination.chmod(source.stat().st_mode & 0o777)


def resolved_directories(lines):
    """Store directories of the libraries in ld.so --list output, in resolution order."""
    directories = []
    for line in lines:
        found = re.search(r'=> (/nix/store/\S+)', line)
        if found and (directory := Path(found[1]).parent) not in directories:
            directories.append(directory)
    return directories


def resolved_files(loader, search, path):
    """Every file the ELF loader maps for path (its import closure), searching search first."""
    text = output(str(loader), '--library-path', ':'.join(str(directory) for directory in search),
                  '--list', str(path))
    files = []
    for line in text.splitlines():
        if 'not found' in line:
            raise ValueError(f'{path.name}: {line.strip()}')
        found = re.search(r'=> (/\S+)', line) or re.match(r'\s*(/nix/store/\S+)', line)
        if found:
            files.append(Path(found[1]))
    return files


def store_root(path):
    return STORE / path.relative_to(STORE).parts[0]


def find_library(pattern, search):
    """The files named pattern in the first search directory that has any."""
    for directory in search:
        found = sorted(path for path in directory.glob(pattern) if path.is_file())
        if found:
            return found
    return []


def import_closure(loader, search, roots, vendor):
    """The roots, every library they import, and what those libraries open themselves.

    Returns (files, data): the library files in load order and the vendor data
    paths (tools/ci/vendor-runtime-loads.json) with the environment that names them.
    """
    files, data, pending = [], {}, list(roots)
    while pending:
        root = pending.pop(0)
        for path in [root, *resolved_files(loader, search, root)]:
            if path in files:
                continue
            files.append(path)
            for load in vendor['loads']:
                if path.name != load['by']:
                    continue
                for pattern in load.get('beside', []):
                    found = sorted(path.parent.glob(pattern))
                    if not found:
                        raise ValueError(f'{path.name} opens {pattern} beside it, '
                                         f'which {path.parent} lacks: {load["why"]}')
                    pending += [library for library in found if library not in files]
                if 'data' in load:
                    target = store_root(path.resolve()) / load['data']
                    if not target.exists():
                        target = store_root(path) / load['data']
                    if not target.exists():
                        raise ValueError(f'{path.name} reads {load["data"]}, which its package lacks')
                    data[target] = load.get('environment')
    return files, data


def copy_share(source, destination):
    shutil.copytree(source, destination, symlinks=False)
    # Nix store directories are read-only. Persistent self-hosted workspaces
    # must be able to delete the unpacked copy before the next run.
    for directory in [destination, *destination.rglob('*')]:
        if directory.is_dir():
            directory.chmod(directory.stat().st_mode | 0o700)


def launcher(directory, name, loader, libraries, environment, depth=1):
    """A script in directory that runs libexec/name; depth is directory's distance from the bundle root."""
    script = directory / name
    # Use shell builtins only before invoking the bundled ELF loader. The
    # loader's --library-path applies to Gufo and dlopen, without leaking a
    # newer libc through LD_LIBRARY_PATH into host programs spawned by Gufo.
    # Started through a symbolic link (~/.local/bin/gufo -> bin/gufo), the
    # launcher follows the link chain to find the bundle; only then does it
    # run the host's readlink.
    text = '#!/bin/sh\nset -eu\n'
    text += 'self=$0\n'
    text += 'case $self in */*) ;; *) self=./$self ;; esac\n'
    text += 'while [ -L "$self" ]; do\n'
    text += '  link=$(readlink "$self")\n'
    text += '  case $link in /*) self=$link ;; *) self=${self%/*}/$link ;; esac\n'
    text += 'done\n'
    # cd -P: a relative link target counts from the link's real directory,
    # also when that directory is reached through a symbolic link.
    text += 'here=$(CDPATH= cd -P -- "${self%/*}" && pwd -P)\n'
    text += f'root=$(CDPATH= cd -P -- "$here/{"/".join([".."] * depth)}" && pwd -P)\n'
    text += 'unset LD_LIBRARY_PATH\n'
    for key, value in environment.items():
        text += f'export {key}="$root/{value}"\n'
    paths = ':'.join('$root/' + path for path in libraries)
    text += f'exec "$root/{loader}" --library-path "{paths}" "$here/libexec/{name}" "$@"\n'
    script.write_text(text)
    script.chmod(0o755)


def server_alias(directory, loader, libraries, environment):
    """directory/gufo-server, Gufo's legacy name that serves every argument.

    Gufo reads the name from argv[0], which the bundled loader sets to the
    program it runs: the alias runs libexec/gufo-server, a link to Gufo.
    """
    (directory / 'libexec/gufo-server').symlink_to('gufo')
    launcher(directory, 'gufo-server', loader, libraries, environment)


def bundle_names(root, destination):
    """File names of every library in the bundle (runtime/ and lib/gufo)."""
    places = [root / 'runtime', destination / 'lib/gufo']
    return {path.name for place in places if place.is_dir() for path in place.rglob('*')
            if path.is_file() or path.is_symlink()}


def check_bundle_contents(root, destination, registry, vendor, extensions, closure):
    """Fail the package, never the run, when the bundle lacks something Gufo or its runtimes open."""
    names = bundle_names(root, destination)
    problems = runtime_bundle.check_registry(registry, 'linux', extensions, names)
    available = {path.name for dependency in closure for top in ('lib', 'opt')
                 for path in (dependency / top).rglob('*.so*')}
    binaries = {}
    for place in (root / 'runtime', destination / 'lib/gufo', destination / 'libexec'):
        for path in sorted(place.rglob('*')):
            if path.is_file() and not path.is_symlink() and path.read_bytes()[:4] == b'\x7fELF':
                binaries[path.relative_to(root).as_posix()] = path
    problems += runtime_bundle.tripwire({'linux': vendor}, 'linux', names, available, binaries)
    stale = runtime_bundle.unused_declarations({'linux': vendor}, 'linux', available)
    problems += [f'{pattern} is declared unused but no closure library has that name' for pattern in stale]
    # Each library is shipped once: a second copy only grows the bundle.
    seen = {}
    for path in binaries.values():
        if '.so' not in path.name:
            continue
        with path.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        if digest in seen:
            problems.append(f'{path.relative_to(root)} duplicates {seen[digest].relative_to(root)}')
        seen.setdefault(digest, path)
    if problems:
        raise ValueError('Incomplete or oversized bundle:\n  ' + '\n  '.join(problems))


def pack(package, revision, destination):
    package = package.resolve(strict=True)
    version = output(str(package / 'bin/gufo'), '--version')
    if not version.splitlines()[0].endswith(f'({revision[:7]})'):
        raise ValueError(f'Package revision mismatch: {version}; expected {revision}')
    root = destination.parent
    closure = [Path(path) for path in output('nix-store', '--query', '--requisites', str(package)).splitlines()]
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'libexec').mkdir()
    executable = package / 'bin/.gufo-wrapped'
    if not executable.is_file():
        executable = package / 'bin/gufo'
    if executable.read_bytes()[:4] != b'\x7fELF':
        raise ValueError('Production package does not contain an ELF executable')
    shutil.copy2(executable, destination / 'libexec/gufo')
    copy_share(package / 'share', destination / 'share')
    # Gufo's own runtime modules (lib/gufo: the XRT module, loaded on first
    # NPU use). The bundled loader is the process image, so Gufo finds them
    # by name through its --library-path.
    modules = package / 'lib/gufo'
    if modules.is_dir():
        copy_share(modules, destination / 'lib/gufo')
    # Preserve the production package's patched ROCr precedence, then use only
    # the pinned closure's libraries. No libraries come from the GPU host.
    wrapper = (package / 'bin/gufo').read_text()
    patched = re.search(r"LD_LIBRARY_PATH='(/nix/store/[^']+)'", wrapper)
    if not patched:
        raise ValueError('Production package does not select its patched ROCr runtime')
    loaders = sorted({(dep / 'lib/ld-linux-x86-64.so.2').resolve() for dep in closure
                      if (dep / 'lib/ld-linux-x86-64.so.2').is_file()})
    if len(loaders) != 1:
        raise ValueError('Expected one pinned glibc ELF loader')
    loader = runtime_path(loaders[0], root).relative_to(root).as_posix()
    # The directories the executable's and its modules' RUNPATHs resolve keep
    # their precedence over the rest of the closure. XRT locates its device
    # shim and driver plugins beside the path libxrt_coreutil was loaded from:
    # the merged XRT package's lib/, not the base XRT's (only the XRT module
    # links it).
    # GPU test executables of the checked package (tools/ci/ctest_bundle.py).
    tests = sorted((package / ctest_bundle.EXECUTABLES).glob('*'))
    listed = [executable, *(sorted(modules.glob('*.so')) if modules.is_dir() else []), *tests]
    linked = resolved_directories(
        line for path in listed
        for line in output(str(loaders[0]), '--list', str(path)).splitlines())
    others = sorted({library.parent for dependency in closure if dependency != package
                     for library in (dependency / 'lib').rglob('*.so*')
                     if library.is_file() or library.is_symlink()})
    search = [Path(patched[1])] + [path for path in linked if path != Path(patched[1])]
    search += [path for path in others if path not in search]
    # The bundle is the import closure of the programs Gufo runs, the libraries
    # Gufo opens itself (src/platform/os/runtime_libraries.json) and what the
    # vendor runtimes open (tools/ci/vendor-runtime-loads.json).
    ffmpeg = [dep for dep in closure if (dep / 'bin/ffmpeg').is_file()]
    if len(ffmpeg) != 1:
        raise ValueError('Expected one pinned FFmpeg package')
    registry = runtime_bundle.load_registry()
    vendor = runtime_bundle.load_vendor()['linux']
    extensions = runtime_bundle.built_extensions(version)
    roots = [*listed, ffmpeg[0] / 'bin/ffmpeg', ffmpeg[0] / 'bin/ffprobe']
    module_search = [modules] if modules.is_dir() else []
    self_opened = []
    for name, pattern in runtime_bundle.required(registry, 'linux', extensions):
        found = find_library(pattern, module_search + search)
        if not found:
            raise ValueError(f'Gufo opens {pattern} ({name}), which the closure lacks')
        self_opened += found
        roots += [path for path in found if path not in roots]
    files, data = import_closure(loaders[0], search, roots, vendor)
    for path in files:
        if path.is_relative_to(package):
            continue
        copy_runtime(path, root)
    environment = {}
    for target, variable in data.items():
        for path in ([target] if target.is_file() else sorted(target.rglob('*'))):
            if (path.is_file() or path.is_symlink()) and kernel_file(path):
                copy_runtime(path, root)
        if variable:
            directory = target if target.is_dir() else target.parent
            environment[variable] = runtime_path(directory, root).relative_to(root).as_posix()
    # HIPBLASLT_TENSILE_LIBPATH stays unset. hipBLASLt finds its RDNA 3.5
    # library beside libhipblaslt.so, as in the Nix package.
    shipped_directories = {path.parent for path in files if not path.is_relative_to(package)}
    libraries = [runtime_path(path, root).relative_to(root).as_posix()
                 for path in search if path in shipped_directories]
    if modules.is_dir():
        libraries.insert(len([path for path in [Path(patched[1]), *linked]
                              if path in shipped_directories]),
                         destination.relative_to(root).as_posix() + '/lib/gufo')
    check_bundle_contents(root, destination, registry, vendor, extensions, closure)
    for name in ('ffmpeg', 'ffprobe'):
        shutil.copy2(ffmpeg[0] / 'bin' / name, destination / 'libexec' / name)
        launcher(destination, name, loader, libraries, {})
        environment['GUFO_' + name.upper()] = destination.relative_to(root).as_posix() + '/' + name
    # The bundled loader is the process image, so Gufo cannot find its NPU
    # designs beside the executable; point it at the copied share directory.
    if (destination / 'share/gufo/npu').is_dir():
        environment['GUFO_NPU_DESIGNS'] = destination.relative_to(root).as_posix() + '/share/gufo/npu'
    launcher(destination, 'gufo', loader, libraries, environment)
    server_alias(destination, loader, libraries, environment)
    checksums = {}
    if tests:
        # tests/<name> runs tests/libexec/<name> with Gufo's runtime environment.
        (destination / 'tests/libexec').mkdir(parents=True)
        for test in tests:
            shutil.copy2(test, destination / 'tests/libexec' / test.name)
            launcher(destination / 'tests', test.name, loader, libraries, environment, depth=2)
            with test.open('rb') as file:
                checksums[test.name] = hashlib.file_digest(file, 'sha256').hexdigest()
    executable = destination / 'libexec/gufo'
    with executable.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    # Harnesses hash the executable entry point; retain the actual ELF identity
    # in that entry point even when only the compiled binary changes.
    script = destination / 'gufo'
    script.write_text(script.read_text().replace('set -eu\n', f'# Gufo ELF SHA-256: {digest}\nset -eu\n', 1))
    manifest = {'schema': 2, 'revision': revision, 'version': version, 'sha256': digest,
                'loader': loader, 'libraries': libraries,
                'runtime_libraries': sorted(path.name for path in self_opened)}
    if checksums:
        manifest['tests'] = checksums
    npu = destination / 'share/gufo/npu'
    if (package / 'share/gufo/npu/npu-artifacts.txt').is_file():
        manifest['npu_artifacts'] = read_manifest(npu / 'npu-artifacts.txt')
        check_artifacts(npu, manifest['npu_artifacts'])
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{version}: portable executable and RDNA 3.5 runtime prepared', flush=True)


def verify(source, revision):
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['schema'] != 2 or manifest['revision'] != revision:
        raise ValueError('Artifact does not match the authorized revision')
    if 'npu_artifacts' in manifest:
        npu = source / 'share/gufo/npu'
        check_artifacts(npu, manifest['npu_artifacts'])
        if read_manifest(npu / 'npu-artifacts.txt') != manifest['npu_artifacts']:
            raise ValueError('Bundled NPU manifest differs from the package')
    with (source / 'libexec/gufo').open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != manifest['sha256']:
            raise ValueError('Linux binary checksum mismatch')
    # Before running anything: every library Gufo opens itself, as packing
    # resolved them from src/platform/os/runtime_libraries.json, is bundled.
    shipped = bundle_names(source.parent, source)
    missing = [name for name in manifest.get('runtime_libraries', []) if name not in shipped]
    if missing:
        raise ValueError('Incomplete bundle: Gufo opens ' + ', '.join(missing) + ', which it lacks')
    version = output(str(source / 'gufo'), '--version')
    if version != manifest['version'] or not version.splitlines()[0].endswith(f'({revision[:7]})'):
        raise ValueError('Linux binary has the wrong revision')
    root = source.parent
    linked = output(str(root / manifest['loader']), '--library-path',
                    ':'.join(str(root / path) for path in manifest['libraries']),
                    '--list', str(source / 'libexec/gufo'))
    if '=> /nix/store/' in linked or 'not found' in linked:
        raise ValueError('Linux binary depends on an unbundled runtime library')
    for name, expected in manifest.get('tests', {}).items():
        with (source / 'tests/libexec' / name).open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != expected:
                raise ValueError(f'Test executable {name} checksum mismatch')
    tests = [source / 'tests/libexec' / name for name in sorted(manifest.get('tests', {}))]
    programs = [source / 'libexec' / name for name in ('ffmpeg', 'ffprobe')
                if (source / 'libexec' / name).is_file()]
    for module in [*sorted((source / 'lib/gufo').glob('*.so')), *programs, *tests]:
        linked = output(str(root / manifest['loader']), '--library-path',
                        ':'.join(str(root / path) for path in manifest['libraries']),
                        '--list', str(module))
        if '=> /nix/store/' in linked or 'not found' in linked:
            raise ValueError(f'{module.name} depends on an unbundled runtime library')
    print(version, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('pack')
    create.add_argument('--package', type=Path, required=True)
    create.add_argument('--output', type=Path, required=True)
    create.add_argument('--revision', required=True)
    check = commands.add_parser('verify')
    check.add_argument('--source', type=Path, required=True)
    check.add_argument('--revision', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.revision):
        parser.error('revision must be an immutable full Git commit SHA')
    if args.command == 'pack':
        pack(args.package, args.revision, args.output)
    else:
        verify(args.source.resolve(), args.revision)


if __name__ == '__main__':
    main()
