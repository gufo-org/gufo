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


STORE = Path('/nix/store')
# RDNA 3.5 parts Gufo supports, mirroring src/runtime/hip/arch.hpp. Tensile and
# hipBLASLt libraries carry the target architecture in their file name, and the
# ROCm closure also holds kernels for other GPUs (gfx942, gfx1030, gfx1101).
# Keep the kernels for either supported part and drop the rest: a package built
# for gfx1150 must not lose its GEMM kernels just because it is not gfx1151.
RDNA35_ARCHES = ('gfx1150', 'gfx1151')


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def runtime_path(source, root):
    return root / 'runtime' / source.relative_to(STORE)


def runtime_file(path):
    architectures = re.findall(r'gfx[0-9a-f]+', path.name)
    if architectures and not all(arch in RDNA35_ARCHES for arch in architectures):
        return False
    return ('.so' in path.name or 'rocblas/library' in path.as_posix()
            or 'hipblaslt/library' in path.as_posix())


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
    for dependency in closure:
        if dependency == package:
            continue
        for library in (dependency / 'lib').rglob('*'):
            if (library.is_file() or library.is_symlink()) and runtime_file(library):
                copy_runtime(library, root)
    # Preserve the production package's patched ROCr precedence, then use only
    # the pinned closure's libraries. No libraries come from the GPU host.
    wrapper = (package / 'bin/gufo').read_text()
    patched = re.search(r"LD_LIBRARY_PATH='(/nix/store/[^']+)'", wrapper)
    if not patched:
        raise ValueError('Production package does not select its patched ROCr runtime')
    preferred = runtime_path(Path(patched[1]), root).relative_to(root).as_posix()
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
    for directory in linked:
        # The closure copy above already holds every <package>/lib directory.
        if directory.parent.parent == STORE:
            continue
        for library in directory.iterdir():
            if (library.is_file() or library.is_symlink()) and runtime_file(library):
                copy_runtime(library, root)
    linked = [runtime_path(path, root).relative_to(root).as_posix() for path in linked]
    directories = sorted({path.parent.relative_to(root).as_posix()
                          for path in (root / 'runtime').rglob('*')
                          if path.is_file() and '.so' in path.name
                          and any(path.is_relative_to(runtime_path(dep, root)) for dep in closure)})
    libraries = [preferred] + [path for path in linked if path != preferred]
    if modules.is_dir():
        libraries.append(destination.relative_to(root).as_posix() + '/lib/gufo')
    libraries += [path for path in directories if path not in libraries]
    environment = {}
    for dependency in closure:
        # HIPBLASLT_TENSILE_LIBPATH stays unset. hipBLASLt finds its RDNA 3.5
        # library beside libhipblaslt.so, as in the Nix package.
        if (dependency / 'lib/rocblas/library').is_dir():
            environment['ROCBLAS_TENSILE_LIBPATH'] = runtime_path(
                dependency / 'lib/rocblas/library', root).relative_to(root).as_posix()
        ids = dependency / 'share/libdrm/amdgpu.ids'
        if ids.is_file():
            copy_runtime(ids, root)
            environment['AMDGPU_ASIC_ID_TABLE_PATHS'] = runtime_path(ids.parent, root).relative_to(root).as_posix()
    ffmpeg = [dep for dep in closure if (dep / 'bin/ffmpeg').is_file()]
    if len(ffmpeg) != 1:
        raise ValueError('Expected one pinned FFmpeg package')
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
                'loader': loader, 'libraries': libraries}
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
    for module in [*sorted((source / 'lib/gufo').glob('*.so')), *tests]:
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
