#!/usr/bin/env python3
"""A C header that drifts from its Rust mirror must fail the ABI check."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('rust_abi', ROOT / 'tools/ci/check-rust-abi.py')
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

HEADER = 'src/protocol/chat_response/include/gufo/chat_response.h'


class AbiTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        shutil.copyfile(ROOT / 'Cargo.toml', self.root / 'Cargo.toml')
        for member in tomllib.loads((ROOT / 'Cargo.toml').read_text())['workspace']['members']:
            (self.root / member).mkdir(parents=True)
            shutil.copyfile(ROOT / member / 'Cargo.toml', self.root / member / 'Cargo.toml')
            for part in ('src', 'include'):
                if (ROOT / member / part).is_dir():
                    shutil.copytree(ROOT / member / part, self.root / member / part)

    def edit(self, name, old, new):
        path = self.root / name
        text = path.read_text()
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1))

    def assertFails(self, message):
        errors = checker.check(self.root)
        self.assertTrue(any(message in error for error in errors), errors)

    def test_clean_tree(self):
        self.assertEqual(checker.check(self.root), [])

    def test_swapped_fields(self):
        self.edit(HEADER, '  GufoChatBytes id;\n  GufoChatBytes name;\n', '  GufoChatBytes name;\n  GufoChatBytes id;\n')
        self.assertFails("GufoChatToolCall fields ['name', 'id', 'arguments'] differ")

    def test_field_type(self):
        self.edit(HEADER, '  size_t prompt_tokens;', '  uint32_t prompt_tokens;')
        self.assertFails('GufoChatMetrics.prompt_tokens is u32 in C but usize')

    def test_enum_value(self):
        self.edit(HEADER, 'GUFO_CHAT_RESPONSE_CLOSED = 1,', 'GUFO_CHAT_RESPONSE_CLOSED = 5,')
        self.assertFails('GufoChatResponseStatus values')

    def test_extra_constant(self):
        self.edit(HEADER, 'GUFO_CHAT_RESPONSE_INVALID = 3,', 'GUFO_CHAT_RESPONSE_INVALID = 3,\n  GUFO_CHAT_RESPONSE_EXTRA = 4,')
        self.assertFails('GufoChatResponseStatus values')

    def test_raw_enum_constant(self):
        # GufoChatRole crosses as i32; host.rs keeps its values as ROLE_* consts.
        self.edit('src/protocol/chat_request/include/gufo/chat_request.h',
                  'GUFO_CHAT_ROLE_USER = 2,', 'GUFO_CHAT_ROLE_USER = 7,')
        self.assertFails('GUFO_CHAT_ROLE_USER is 7 in C but ROLE_USER is 2')

    def test_narrow_enum_repr(self):
        self.edit('src/protocol/chat_response/src/lib.rs', '#[repr(C)]\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n'
                  'pub enum GufoChatResponseStatus', '#[repr(u8)]\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n'
                  'pub enum GufoChatResponseStatus')
        self.assertFails('GufoChatResponseStatus is a C int but #[repr(u8)]')

    def test_define_value(self):
        self.edit('src/formats/json/include/gufo/json.h', 'GUFO_JSON_DUMP_SPACED 2u', 'GUFO_JSON_DUMP_SPACED 4u')
        self.assertFails('GUFO_JSON_DUMP_SPACED is 4 in C but 2')

    def test_missing_mirror(self):
        self.edit('src/protocol/chat_response/src/lib.rs', 'pub struct GufoChatToolDelta {', 'pub struct Renamed {')
        self.assertFails('no #[repr(C)] Rust struct mirrors GufoChatToolDelta')

    def test_function_pointer_parameters(self):
        self.edit(HEADER, 'const uint8_t* data, size_t len);', 'const uint8_t* data, uint32_t len);')
        self.assertFails('GufoChatWriteFn is fn(*mut c_void, *const u8, u32) -> bool in C')

    def test_missing_export(self):
        self.edit(HEADER, '/* OpenAI Chat Completions SSE stream */',
                  'void gufo_chat_missing(void);\n/* OpenAI Chat Completions SSE stream */')
        self.assertFails('gufo_chat_missing is declared but no Rust crate exports it')

    def test_undeclared_export(self):
        self.edit(HEADER, 'void gufo_chat_stream_free(GufoChatStream* stream);', '')
        self.assertFails('gufo_chat_stream_free is exported but no header declares it')

    def test_text_alias(self):
        # chat_request mirrors GufoChatBytes with `pub use gufo_ffi::Text as ...`:
        # it passes as is and fails once Text's layout changes.
        self.edit('src/platform/ffi/src/lib.rs', '    pub data: *const u8,\n    pub len: usize,\n',
                  '    pub len: usize,\n    pub data: *const u8,\n')
        errors = checker.check(self.root)
        self.assertTrue(any('chat_request.h' in e and 'GufoChatBytes fields' in e for e in errors), errors)

    def test_stale_exemption(self):
        stale = ('chat_response.h', 'GufoChatGone')
        checker.EXEMPT[stale] = 'no longer declared'
        self.addCleanup(checker.EXEMPT.pop, stale)
        self.assertFails('stale exemption')

    def test_exemption_needed(self):
        key = ('metrics.h', 'GufoMetricsWriteFn')
        reason = checker.EXEMPT.pop(key)
        self.addCleanup(checker.EXEMPT.__setitem__, key, reason)
        self.assertFails('no Rust `type GufoMetricsWriteFn`')

if __name__ == '__main__':
    unittest.main()
