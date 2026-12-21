#!/usr/bin/env python3
"""tools/ci/check-runtime-libraries.py: undeclared library loads fail the source gate."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    'check_runtime_libraries', ROOT / 'tools/ci/check-runtime-libraries.py')
lint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lint)


class RuntimeLibrariesTest(unittest.TestCase):
    def tree(self, directory, files, libraries=(), loaders=(), not_loaded=()):
        root = Path(directory)
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        registry = {'libraries': list(libraries), 'loaders': {'sources': list(loaders)},
                    'not_loaded': list(not_loaded)}
        (root / lint.REGISTRY).parent.mkdir(parents=True, exist_ok=True)
        (root / lint.REGISTRY).write_text(json.dumps(registry))
        return root

    def entry(self, name='verbs', linux='libibverbs.so.1', sources=('src/platform/os/rdma.cpp',)):
        return {'name': name, 'provided_by': 'bundle', 'linux': linux, 'sources': list(sources)}

    def test_repository_declares_every_library(self):
        self.assertEqual(lint.check(ROOT), [])

    def test_declared_library_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.tree(directory, {'src/platform/os/rdma.cpp':
                                         'Library library{"libibverbs.so.1"};\n'},
                             [self.entry()])
            self.assertEqual(lint.check(root), [])

    def test_undeclared_call_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.tree(directory, {'src/runtime/x/probe.cpp':
                                         'void* h = dlopen(name, RTLD_NOW);\n'})
            self.assertEqual(lint.check(root), [
                f'src/runtime/x/probe.cpp opens a library; declare it in {lint.REGISTRY}'])

    def test_undeclared_name_fails_even_in_a_listed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.tree(directory, {'src/platform/os/rdma.cpp':
                                         'Library a{"libibverbs.so.1"};\nLibrary b{"librdmacm.so.1"};\n'},
                             [self.entry()])
            self.assertEqual(len(lint.check(root)), 1)
            self.assertIn('librdmacm.so.1', lint.check(root)[0])

    def test_wide_windows_names_and_delay_loads_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.tree(directory, {
                'src/platform/os/budget.cpp': 'LoadLibraryExW(L"dxgi.dll", nullptr, 0);\n',
                'src/platform/npu/CMakeLists.txt': 'target_link_options(x "/DELAYLOAD:xrt_coreutil.dll")\n'},
                [{'name': 'dxgi', 'provided_by': 'system', 'windows': 'DXGI.dll',
                  'sources': ['src/platform/os/budget.cpp']}])
            self.assertEqual(lint.check(root), [
                'src/platform/npu/CMakeLists.txt names library xrt_coreutil.dll, which no '
                f'{lint.REGISTRY} entry declares for that file'])

    def test_comments_suffixes_and_paths_are_not_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.tree(directory, {'src/ext/manager/store.rs':
                                         '// dlopen("libfoo.so.1")\nlet s = ".so";\n'
                                         'let p = "a/modules/id.so";\nformat!("gufo-ext-{name}.so");\n'})
            self.assertEqual(lint.check(root), [])

    def test_stale_entry_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.tree(directory, {'src/platform/os/rdma.cpp': 'int x;\n'}, [self.entry()])
            self.assertEqual(lint.check(root),
                             ['verbs: src/platform/os/rdma.cpp no longer opens a library'])

    def test_names_that_are_not_loaded_are_declared_as_such(self):
        with tempfile.TemporaryDirectory() as directory:
            files = {'src/platform/os/path.cpp': 'bool loader = name == "ld.so";\n'}
            root = self.tree(directory, files)
            self.assertEqual(len(lint.check(root)), 1)
            root = self.tree(directory, files, not_loaded=[
                {'name': 'ld.so', 'why': 'loader name', 'sources': ['src/platform/os/path.cpp']}])
            self.assertEqual(lint.check(root), [])


if __name__ == '__main__':
    unittest.main()
