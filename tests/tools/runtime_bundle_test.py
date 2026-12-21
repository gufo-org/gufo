#!/usr/bin/env python3
"""tools/ci/runtime_bundle.py: a bundle lacking a self-opened or vendor-opened library fails packaging."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('runtime_bundle', ROOT / 'tools/ci/runtime_bundle.py')
bundle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bundle)

VERSION = """gufo version 0.45.0 (abcdef0)
Extension API: 0.3.122
Extension selection: lock
Built extensions:
  embedding_gemma2 0.1.0 (src/models/embedding_gemma2)
  qwen 0.1.0 (src/models/qwen)
  provider embeddinggemma-2: available
"""


class RuntimeBundleTest(unittest.TestCase):
    def test_repository_lists_are_valid(self):
        registry = bundle.load_registry()
        vendor = bundle.load_vendor()
        self.assertTrue(bundle.required(registry, 'linux', {'loom'}))
        self.assertTrue(vendor['windows']['loads'])

    def test_built_extensions_come_from_the_version_report(self):
        self.assertEqual(bundle.built_extensions(VERSION), {'embedding_gemma2', 'qwen'})
        with self.assertRaisesRegex(ValueError, 'no built extensions'):
            bundle.built_extensions('gufo version 0.45.0 (abcdef0)\n')

    def test_only_built_extensions_require_their_libraries(self):
        registry = bundle.load_registry()
        names = {name for name, _ in bundle.required(registry, 'windows', {'qwen'})}
        self.assertNotIn('loom_text_embed', names)
        self.assertNotIn('avcodec', names)
        names = {name for name, _ in bundle.required(registry, 'windows', {'loom', 'embedding_gemma2'})}
        self.assertTrue({'loom_text_embed', 'avcodec', 'avformat', 'avutil', 'swscale'} <= names)

    def test_missing_registry_library_fails(self):
        registry = bundle.load_registry()
        shipped = {'avcodec-63.dll', 'avformat-63.dll', 'avutil-61.dll'}
        self.assertEqual(
            bundle.check_registry(registry, 'windows', {'embedding_gemma2'}, shipped),
            [f'bundle lacks swscale-*.dll, which Gufo opens itself (swscale, {bundle.REGISTRY.as_posix()})'])
        self.assertEqual(
            bundle.check_registry(registry, 'windows', {'embedding_gemma2'}, shipped | {'SWSCALE-10.DLL'}), [])

    def test_driver_library_must_not_ship(self):
        registry = bundle.load_registry()
        self.assertEqual(bundle.check_registry(registry, 'windows', set(), {'xrt_coreutil.dll'}),
                         ['bundle ships xrt_coreutil.dll, which must come from its driver (xrt_coreutil)'])

    def test_library_names_in_binaries(self):
        elf = b'\0libamd_comgr.so.3\0/usr/lib/libfoo.so\0libbar.so.12.1\0.so\0'
        self.assertEqual(bundle.library_names(elf, 'linux'), {'libamd_comgr.so.3', 'libbar.so.12.1'})
        pe = b'\0AMD_COMGR.dll\0\0\0' + 'hiprtc0716.dll'.encode('utf-16-le') + b'\0\0'
        self.assertEqual(bundle.library_names(pe, 'windows'), {'amd_comgr.dll', 'hiprtc0716.dll'})

    def test_tripwire_fails_on_an_undeclared_sdk_library(self):
        vendor = {'windows': {'loads': [], 'unused': {'hsa-amd-aqlprofile64.dll': 'profiler only'}}}
        with tempfile.TemporaryDirectory() as directory:
            hip = Path(directory) / 'amdhip64_7.dll'
            hip.write_bytes(b'\0amd_comgr.dll\0hsa-amd-aqlprofile64.dll\0d3d12.dll\0amdhip64_7.dll\0')
            available = {'amd_comgr.dll', 'hsa-amd-aqlprofile64.dll', 'amdhip64_7.dll'}
            problems = bundle.tripwire(vendor, 'windows', {'amdhip64_7.dll'}, available,
                                       {'amdhip64_7.dll': hip})
            self.assertEqual(len(problems), 1)
            self.assertIn('names amd_comgr.dll', problems[0])
            self.assertEqual(bundle.tripwire(vendor, 'windows', {'amdhip64_7.dll', 'amd_comgr.dll'},
                                             available, {'amdhip64_7.dll': hip}), [])

    def test_stale_unused_declarations_are_reported(self):
        vendor = {'linux': {'unused': {'libGL.so.1': 'interop', 'libgone.so.1': 'removed'}}}
        self.assertEqual(bundle.unused_declarations(vendor, 'linux', {'libGL.so.1'}), ['libgone.so.1'])


if __name__ == '__main__':
    unittest.main()
