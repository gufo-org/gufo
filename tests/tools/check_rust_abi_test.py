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

HEADER = 'src/formats/json/include/gufo/json.h'
PROGRAM = 'src/serving/program/model/cpp/program_host.hpp'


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

        for header in checker.IMPORTS:
            (self.root / header).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / header, self.root / header)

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
        self.edit(HEADER, '  const uint8_t* text;\n  size_t len;\n', '  size_t len;\n  const uint8_t* text;\n')
        self.assertFails("GufoJsonEvent fields ['kind', 'number', 'len', 'text'] differ")

    def test_field_type(self):
        self.edit(HEADER, '  size_t len;\n} GufoJsonEvent;', '  uint32_t len;\n} GufoJsonEvent;')
        self.assertFails('GufoJsonEvent.len is u32 in C but usize')

    def test_enum_value(self):
        self.edit(HEADER, 'GUFO_JSON_REJECTED = 1,', 'GUFO_JSON_REJECTED = 5,')
        self.assertFails('GufoJsonParse values')

    def test_extra_constant(self):
        self.edit(HEADER, 'GUFO_JSON_INTERNAL = 4,', 'GUFO_JSON_INTERNAL = 4,\n  GUFO_JSON_LATE = 5,')
        self.assertFails('GufoJsonParse values')

    def test_raw_enum_constant(self):
        # GufoChatRole crosses as i32; host.rs keeps its values as ROLE_* consts.
        self.edit('src/protocol/chat_request/include/gufo/chat_request.h',
                  'GUFO_CHAT_ROLE_USER = 2,', 'GUFO_CHAT_ROLE_USER = 7,')
        self.assertFails('GUFO_CHAT_ROLE_USER is 7 in C but ROLE_USER is 2')

    def test_narrow_enum_repr(self):
        derive = '\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\npub enum GufoJsonParse'
        self.edit('src/formats/json/src/lib.rs', '#[repr(C)]' + derive, '#[repr(u8)]' + derive)
        self.assertFails('GufoJsonParse is a C int but #[repr(u8)]')

    def test_define_value(self):
        self.edit(HEADER, 'GUFO_JSON_DUMP_SPACED 2u', 'GUFO_JSON_DUMP_SPACED 4u')
        self.assertFails('GUFO_JSON_DUMP_SPACED is 4 in C but 2')

    def test_missing_mirror(self):
        self.edit('src/formats/json/src/lib.rs', 'pub struct GufoJsonEvent {', 'pub struct Renamed {')
        self.assertFails('no #[repr(C)] Rust struct mirrors GufoJsonEvent')

    def test_function_pointer_parameters(self):
        self.edit(HEADER, 'const uint8_t* data, size_t len);', 'const uint8_t* data, uint32_t len);')
        self.assertFails('GufoJsonBytesFn is fn(*mut c_void, *const u8, u32) -> () in C')

    def test_missing_export(self):
        self.edit(HEADER, '#define GUFO_JSON_DUMP_SPACED 2u',
                  '#define GUFO_JSON_DUMP_SPACED 2u\nvoid gufo_json_missing(void);')
        self.assertFails('gufo_json_missing is declared but no Rust crate exports it')

    def test_undeclared_export(self):
        self.edit(HEADER, 'GufoJsonParse gufo_json_dump(', 'GufoJsonParse gufo_json_renamed(')
        self.assertFails('gufo_json_dump is exported but no header declares it')

    def test_text_alias(self):
        # chat_request mirrors GufoChatBytes with `pub use gufo_ffi::Text as ...`:
        # it passes as is and fails once Text's layout changes.
        self.edit('src/platform/ffi/src/lib.rs', '    pub data: *const u8,\n    pub len: usize,\n',
                  '    pub len: usize,\n    pub data: *const u8,\n')
        errors = checker.check(self.root)
        self.assertTrue(any('chat_request.h' in e and 'GufoChatBytes fields' in e for e in errors), errors)

    def test_stale_exemption(self):
        stale = ('json.h', 'GufoJsonGone')
        checker.EXEMPT[stale] = 'no longer declared'
        self.addCleanup(checker.EXEMPT.pop, stale)
        self.assertFails('stale exemption')

    def test_exemption_needed(self):
        key = ('metrics.h', 'GufoMetricsWriteFn')
        reason = checker.EXEMPT.pop(key)
        self.addCleanup(checker.EXEMPT.__setitem__, key, reason)
        self.assertFails('no Rust `type GufoMetricsWriteFn`')

    def test_import_parameter(self):
        self.edit(PROGRAM, 'void GufoCliArgument(const char* argument, void* context,',
                  'void GufoCliArgument(void* context, const char* argument,')
        self.assertFails("GufoCliArgument has types ['*mut c_void', '*const i8'")

    def test_import_return(self):
        self.edit(PROGRAM, 'std::int32_t GufoCliWithHost(', 'std::int64_t GufoCliWithHost(')
        self.assertFails('GufoCliWithHost has types')

    def test_import_function_pointer(self):
        self.edit(PROGRAM, 'std::size_t len);', 'std::uint32_t len);')
        self.assertFails('GufoCliArgumentFn is fn(*mut c_void, *const u8, u32) -> () in C++')

    def test_import_missing_on_either_side(self):
        self.edit(PROGRAM, 'std::int32_t GufoCliWithHost(', 'std::int32_t GufoCliOther(')
        self.assertFails('GufoCliOther is not declared in')
        self.assertFails('GufoCliWithHost is not declared in')


if __name__ == '__main__':
    unittest.main()
