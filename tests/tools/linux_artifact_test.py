#!/usr/bin/env python3
"""Validate portable artifact provenance before executing model checks."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    'linux_artifact', Path(__file__).resolve().parents[2] / 'tools/ci/linux_artifact.py')
artifact = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(artifact)


class ArtifactTest(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory) / 'candidate'
        (root / 'libexec').mkdir(parents=True)
        (root / 'libexec/gufo').write_bytes(b'ELF fixture')
        manifest = {'schema': 2, 'revision': 'a' * 40, 'version': 'gufo version development (aaaaaaa)',
                    'sha256': hashlib.sha256(b'ELF fixture').hexdigest(),
                    'loader': 'runtime/glibc/lib/ld-linux-x86-64.so.2', 'libraries': ['runtime/glibc/lib']}
        return root, manifest

    def test_wrong_revision_never_executes(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with patch.object(artifact, 'output') as execute:
                with self.assertRaisesRegex(ValueError, 'authorized revision'):
                    artifact.verify(root, 'b' * 40)
                execute.assert_not_called()

    def test_tampered_binary_never_executes(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            (root / 'manifest.json').write_text(json.dumps(manifest))
            (root / 'libexec/gufo').write_bytes(b'tampered')
            with patch.object(artifact, 'output') as execute:
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    artifact.verify(root, 'a' * 40)
                execute.assert_not_called()

    def test_unbundled_runtime_is_rejected_even_on_a_nix_host(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with patch.object(artifact, 'output', side_effect=[manifest['version'],
                    'libc.so.6 => /nix/store/host-glibc/lib/libc.so.6']):
                with self.assertRaisesRegex(ValueError, 'unbundled runtime'):
                    artifact.verify(root, 'a' * 40)

    def test_bundled_test_executables_are_checked_and_linked(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            (root / 'tests/libexec').mkdir(parents=True)
            (root / 'tests/libexec/ds41_quality_test').write_bytes(b'test ELF')
            manifest['tests'] = {'ds41_quality_test': hashlib.sha256(b'test ELF').hexdigest()}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with patch.object(artifact, 'output', side_effect=[manifest['version'], 'libc.so.6 => runtime',
                    'libcrypto.so.3 => /nix/store/host-openssl/lib/libcrypto.so.3']) as execute:
                with self.assertRaisesRegex(ValueError, 'ds41_quality_test depends on an unbundled'):
                    artifact.verify(root, 'a' * 40)
                self.assertEqual(execute.call_args.args[-1], str(root / 'tests/libexec/ds41_quality_test'))
            (root / 'tests/libexec/ds41_quality_test').write_bytes(b'tampered')
            with patch.object(artifact, 'output', side_effect=[manifest['version'], 'libc.so.6 => runtime']):
                with self.assertRaisesRegex(ValueError, 'ds41_quality_test checksum mismatch'):
                    artifact.verify(root, 'a' * 40)

    def test_test_launchers_find_the_bundle_root(self):
        with tempfile.TemporaryDirectory() as directory:
            tests = Path(directory) / 'candidate/tests'
            tests.mkdir(parents=True)
            artifact.launcher(tests, 'ds41_quality_test', 'runtime/ld.so', ['runtime/lib'],
                              {'ROCBLAS_TENSILE_LIBPATH': 'runtime/rocblas'}, depth=2)
            text = (tests / 'ds41_quality_test').read_text()
        self.assertIn('root=$(CDPATH= cd -P -- "$here/../.." && pwd -P)', text)
        self.assertIn('exec "$root/runtime/ld.so" --library-path "$root/runtime/lib" '
                      '"$here/libexec/ds41_quality_test" "$@"', text)

    def test_launcher_runs_through_symbolic_links(self):
        # A fake loader prints what the launcher hands it; the launcher is
        # reached through a chain of relative and absolute links, a renamed
        # link and a directory link, as a PATH entry or service would use it.
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / 'gufo-vX/bundle'
            (root / 'bin/libexec').mkdir(parents=True)
            (root / 'runtime').mkdir()
            loader = root / 'runtime/ld.so'
            loader.write_text('#!/bin/sh\nprintf "%s\\n" "$GUFO_FFMPEG" "$@"\n')
            loader.chmod(0o755)
            artifact.launcher(root / 'bin', 'gufo', 'runtime/ld.so', ['runtime/lib'],
                              {'GUFO_FFMPEG': 'bin/ffmpeg'})
            links = base / 'links'
            links.mkdir()
            (links / 'absolute').symlink_to(root / 'bin/gufo')
            (links / 'gufo').symlink_to('absolute')
            (links / 'relative').symlink_to('../gufo-vX/bundle/bin/gufo')
            (base / 'dir').symlink_to(root / 'bin')
            # A relative link inside a directory reached through a link, as
            # GNU Stow lays out ~/.local/bin: its target counts from real/.
            (base / 'real').mkdir()
            (base / 'real/gufo').symlink_to('../gufo-vX/bundle/bin/gufo')
            (links / 'stow').symlink_to('../real')
            resolved = root.resolve()
            expected = [f'{resolved}/bin/ffmpeg', '--library-path', f'{resolved}/runtime/lib',
                        f'{resolved}/bin/libexec/gufo', 'diagnose', 'two words']
            for start in (root / 'bin/gufo', links / 'gufo', links / 'relative', base / 'dir/gufo',
                          links / 'stow/gufo'):
                with self.subTest(start=start.relative_to(base)):
                    run = subprocess.run(['/bin/sh', '-c', '"$0" diagnose "two words"', str(start)],
                                         check=True, capture_output=True, text=True)
                    self.assertEqual(run.stdout.splitlines(), expected)
            # Run as `sh gufo` from bin/, $0 has no directory.
            run = subprocess.run(['/bin/sh', 'gufo', 'x'], cwd=root / 'bin', check=True,
                                 capture_output=True, text=True)
            self.assertEqual(run.stdout.splitlines()[-1], 'x')

    def test_missing_library_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with patch.object(artifact, 'output', side_effect=[manifest['version'],
                    'libhsa-runtime64.so.1 => not found']):
                with self.assertRaisesRegex(ValueError, 'unbundled runtime'):
                    artifact.verify(root, 'a' * 40)

    def test_kernels_for_either_rdna35_part_are_kept(self):
        # A gfx1150 package must keep its own Tensile kernels. Dropping every
        # name that is not gfx1151 silently produced a gfx1150 archive with no
        # GEMM kernels at all.
        for name in ('rocblas/library/TensileLibrary_gfx1150.co',
                     'rocblas/library/TensileLibrary_gfx1151.dat',
                     'rocblas/library/Kernels_gfx1150-xnack-.hsaco',
                     'hipblaslt/library/TensileLibrary_gfx1151.yaml'):
            self.assertTrue(artifact.kernel_file(Path('/nix/store/x/lib/' + name)), name)

    def test_kernels_for_the_rdna3_part_are_kept(self):
        # gfx1103 (Phoenix/Hawk Point) is a supported target of its own family;
        # its GEMM kernels must survive packaging like the RDNA 3.5 ones.
        for name in ('rocblas/library/TensileLibrary_gfx1103.co',
                     'rocblas/library/Kernels_gfx1103-xnack-.hsaco'):
            self.assertTrue(artifact.kernel_file(Path('/nix/store/x/lib/' + name)), name)

    def test_kernels_for_other_architectures_are_dropped(self):
        for name in ('rocblas/library/TensileLibrary_gfx942.co',
                     'rocblas/library/TensileLibrary_gfx1030.hsaco',
                     'hipblaslt/library/TensileLibrary_gfx1101.dat',
                     'libmiopen_gfx90a.so'):
            self.assertFalse(artifact.kernel_file(Path('/nix/store/x/lib/' + name)), name)

    def test_multiline_extension_provenance_retains_revision_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            manifest['version'] += '\nExtension API: 0.1.1\nExtension selection: discovery\nBuilt extensions: none'
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with patch.object(artifact, 'output', side_effect=[manifest['version'], 'libc.so.6 => /runtime/libc.so.6']):
                artifact.verify(root, 'a' * 40)
            # A later provenance line must not hide an incorrect first-line revision.
            wrong = manifest['version'].replace('(aaaaaaa)', '(bbbbbbb)')
            with patch.object(artifact, 'output', return_value=wrong):
                with self.assertRaisesRegex(ValueError, 'wrong revision'):
                    artifact.verify(root, 'a' * 40)

    def test_missing_npu_program_fails_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            manifest['npu_artifacts'] = ['qwen3pre/qwen3pre_512.bin']
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with patch.object(artifact, 'output') as execute:
                with self.assertRaisesRegex(ValueError, 'Missing or empty NPU artifact'):
                    artifact.verify(root, 'a' * 40)
                execute.assert_not_called()

    def test_resolved_xrt_directory_precedes_the_base_xrt(self):
        # The merged XRT package holds the amdxdna driver plugin beside its
        # libxrt_coreutil; the base XRT's lib/ sorts first in the closure but
        # has no plugin, and XRT then finds no device.
        merged = '/nix/store/f1sq-xrt-amdxdna-2.26/lib'
        lines = ['\tlinux-vdso.so.1 (0x00007ffd)',
                 f'\tlibxrt_coreutil.so.2 => {merged}/libxrt_coreutil.so.2 (0x7f00)',
                 '\tlibuuid.so.1 => /nix/store/zsvi-util-linux/lib/libuuid.so.1 (0x7f01)',
                 f'\tlibxrt_coreutil.so.2 => {merged}/libxrt_coreutil.so.2 (0x7f00)',
                 '\tlibc.so.6 => /nix/store/pqyi-glibc/lib/libc.so.6 (0x7f02)']
        self.assertEqual(artifact.resolved_directories(lines),
                         [Path(merged), Path('/nix/store/zsvi-util-linux/lib'),
                          Path('/nix/store/pqyi-glibc/lib')])

    def test_missing_self_opened_library_fails_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            manifest['runtime_libraries'] = ['libloom_text_embed.so']
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with patch.object(artifact, 'output') as execute:
                with self.assertRaisesRegex(ValueError, 'opens libloom_text_embed.so, which it lacks'):
                    artifact.verify(root, 'a' * 40)
                execute.assert_not_called()

    def test_vendor_loads_join_the_closure(self):
        # XRT opens its shim and plugin beside libxrt_coreutil; rocBLAS reads
        # its kernel directory. Neither is in an import table.
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            xrt = store / 'xrt-merged/lib'
            xrt.mkdir(parents=True)
            for name in ('libxrt_coreutil.so.2', 'libxrt_core.so.2', 'libxrt_driver_xdna.so.2', 'libxrt_hip.so.2'):
                (xrt / name).write_bytes(b'ELF')
            rocblas = store / 'rocblas/lib'
            (rocblas / 'rocblas/library').mkdir(parents=True)
            (rocblas / 'librocblas.so.5').write_bytes(b'ELF')
            vendor = {'loads': [
                {'by': 'libxrt_coreutil.so.2', 'beside': ['libxrt_core.so*', 'libxrt_driver_xdna.so*'], 'why': 'shim'},
                {'by': 'librocblas.so.5', 'data': 'lib/rocblas/library', 'environment': 'ROCBLAS_TENSILE_LIBPATH',
                 'why': 'kernels'}]}
            imports = {'module.so': [xrt / 'libxrt_coreutil.so.2', rocblas / 'librocblas.so.5']}
            with patch.object(artifact, 'STORE', store), \
                 patch.object(artifact, 'resolved_files', side_effect=lambda _l, _s, path: imports.get(path.name, [])):
                files, data = artifact.import_closure(Path('ld.so'), [], [store / 'module.so'], vendor)
            self.assertEqual([path.name for path in files],
                             ['module.so', 'libxrt_coreutil.so.2', 'librocblas.so.5',
                              'libxrt_core.so.2', 'libxrt_driver_xdna.so.2'])
            self.assertEqual(data, {rocblas / 'rocblas/library': 'ROCBLAS_TENSILE_LIBPATH'})
            (xrt / 'libxrt_driver_xdna.so.2').unlink()
            with patch.object(artifact, 'STORE', store), \
                 patch.object(artifact, 'resolved_files', side_effect=lambda _l, _s, path: imports.get(path.name, [])):
                with self.assertRaisesRegex(ValueError, 'opens libxrt_driver_xdna.so\\* beside it'):
                    artifact.import_closure(Path('ld.so'), [], [store / 'module.so'], vendor)

    def test_share_copy_is_removable(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'store/share'
            (source / 'licenses/gufo').mkdir(parents=True)
            (source / 'licenses/gufo/LICENSE').write_text('license')
            for path in [source / 'licenses/gufo/LICENSE', source / 'licenses/gufo',
                         source / 'licenses', source]:
                path.chmod(0o444 if path.is_file() else 0o555)
            try:
                destination = Path(directory) / 'candidate/share'
                artifact.copy_share(source, destination)
                self.assertEqual((destination / 'licenses/gufo/LICENSE').read_text(), 'license')
                shutil.rmtree(destination)
                self.assertFalse(destination.exists())
            finally:
                for path in [source, *source.rglob('*')]:
                    if path.is_dir():
                        path.chmod(0o755)

    def test_server_alias_runs_gufo_under_its_own_name(self):
        # Gufo serves every argument when argv[0] names gufo-server, and the
        # loader passes the program path it runs as argv[0].
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'bin/libexec').mkdir(parents=True)
            (root / 'bin/libexec/gufo').write_text('')
            (root / 'runtime').mkdir()
            loader = root / 'runtime/ld.so'
            loader.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            loader.chmod(0o755)
            artifact.server_alias(root / 'bin', 'runtime/ld.so', ['runtime/lib'], {})
            run = subprocess.run([str(root / 'bin/gufo-server'), '--port', '1'], check=True,
                                 capture_output=True, text=True)
            program = run.stdout.splitlines()[2]
            self.assertEqual(program, f'{root.resolve()}/bin/libexec/gufo-server')
            self.assertEqual(run.stdout.splitlines()[3:], ['--port', '1'])
            self.assertEqual(Path(program).resolve(), (root / 'bin/libexec/gufo').resolve())
            self.assertFalse((root / 'bin/gufo-server').is_symlink())


if __name__ == '__main__':
    unittest.main()
