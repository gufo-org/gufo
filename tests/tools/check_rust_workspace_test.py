#!/usr/bin/env python3
"""Registration errors must fail before Cargo silently omits a component."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('rust_workspace', ROOT / 'tools/ci/check-rust-workspace.py')
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class RegistrationTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        paths = ['Cargo.toml', 'src/platform/ffi/rust_bundle/src/lib.rs', 'src/platform/ffi/rust_bundle/CMakeLists.txt']
        members = tomllib.loads((ROOT / 'Cargo.toml').read_text())['workspace']['members']
        paths += [f'{member}/Cargo.toml' for member in members]
        for name in paths:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        for member in members:
            if (ROOT / member / 'include').is_dir():
                (self.root / member / 'include').mkdir(parents=True)

    def replace(self, path, old, new):
        text = path.read_text()
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1))

    def test_complete_registration(self):
        self.assertEqual(checker.check(self.root), [])

    def test_unlisted_manifest(self):
        target = self.root / 'src/protocol/unlisted/Cargo.toml'
        target.parent.mkdir()
        target.write_text('[package]\nname = "unlisted"\n')
        self.assertTrue(any('workspace members differ' in error for error in checker.check(self.root)))

    def test_unlinked_crate(self):
        target = self.root / 'src/protocol/unlinked/Cargo.toml'
        target.parent.mkdir()
        target.write_text('[package]\nname = "unlinked"\n')
        path = self.root / 'Cargo.toml'
        self.replace(path, 'members = [', 'members = ["src/protocol/unlinked", ')
        self.assertEqual(checker.check(self.root), ["crates not linked through gufo-rust: {'unlinked'}"])

    def test_linked_test_crate(self):
        path = self.root / 'src/formats/png/Cargo.toml'
        self.replace(path, '[dependencies]\n', '[dependencies]\ngufo-testing = { path = "../../../tests/support/rust" }\n')
        self.assertEqual(checker.check(self.root), ["crates for tests linked through gufo-rust: {'gufo-testing'}"])

    def test_missing_extern(self):
        path = self.root / 'src/platform/ffi/rust_bundle/src/lib.rs'
        self.replace(path, 'extern crate gufo_json;', '')
        self.assertTrue(any('extern crates differ' in error for error in checker.check(self.root)))

    def test_missing_header_directory(self):
        path = self.root / 'src/platform/ffi/rust_bundle/CMakeLists.txt'
        self.replace(path, '${PROJECT_SOURCE_DIR}/src/formats/base64/include;', '')
        self.assertTrue(any('include directories differ' in error for error in checker.check(self.root)))


if __name__ == '__main__':
    unittest.main()
