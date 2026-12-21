#!/usr/bin/env python3
"""CPU-only checks of tools/ci/check-device-code.py on synthetic binaries."""

import contextlib
import importlib.util
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import zlib

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "device_code", ROOT / "tools/ci/check-device-code.py")
DEVICE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DEVICE)

HOST = "host-x86_64-unknown-linux-gnu-"
GPU = "hipv4-amdgcn-amd-amdhsa--gfx1151"


def elf(sections: dict[str, bytes]) -> bytes:
    """A minimal ELF64 little-endian file holding the given PROGBITS sections."""
    names = b"\0"
    offsets = {}
    for name in [*sections, ".shstrtab"]:
        offsets[name] = len(names)
        names += name.encode() + b"\0"
    body = b""
    headers = [bytes(64)]
    base = 64
    for name, payload in [*sections.items(), (".shstrtab", names)]:
        sh_type = 3 if name == ".shstrtab" else 1
        headers.append(struct.pack("<IIQQQQIIQQ", offsets[name], sh_type, 0, 0,
                                   base + len(body), len(payload), 0, 0, 1, 0))
        body += payload
    shoff = base + len(body)
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = ident + struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0, 0, shoff, 0, 64, 0, 0,
                                 64, len(headers), len(headers) - 1)
    return header + body + b"".join(headers)


def code_object(debug: bool) -> bytes:
    sections = {".text": b"\0" * 16}
    if debug:
        sections[".debug_info"] = b"\1" * 8
    return elf(sections)


def ccob(bundle: bytes) -> bytes:
    """A version 3 compressed bundle (zlib, which Python always has)."""
    payload = zlib.compress(bundle)
    return b"CCOB" + struct.pack("<HHQQQ", 3, 0, 32 + len(payload), len(bundle), 0) + payload


def run(path: Path) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), mock.patch(
            "sys.argv", ["check-device-code.py", str(path), "--bundler", __file__]):
        status = DEVICE.main()
    return status, out.getvalue()


class DeviceCodeTest(unittest.TestCase):
    def check(self, fatbin: bytes) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "gufo"
            binary.write_bytes(elf({".text": b"\x90" * 4, ".hip_fatbin": fatbin}))
            (Path(tmp) / "README").write_text("not a binary\n")
            return run(Path(tmp))

    def test_compressed_without_dwarf_passes(self):
        bundle = DEVICE.KR.make_bundle([(HOST, b""), (GPU, code_object(False))])
        status, out = self.check(ccob(bundle) + bytes(8) + ccob(bundle))
        self.assertEqual(status, 0, out)
        self.assertIn("2 bundles, 2 GPU code objects, compressed, no DWARF", out)

    def test_device_dwarf_fails(self):
        bundle = DEVICE.KR.make_bundle([(HOST, b""), (GPU, code_object(True))])
        status, out = self.check(ccob(bundle))
        self.assertEqual(status, 1)
        self.assertIn("1 of 1 GPU code objects have .debug_info", out)

    def test_uncompressed_bundle_fails(self):
        bundle = DEVICE.KR.make_bundle([(HOST, b""), (GPU, code_object(False))])
        status, out = self.check(bundle)
        self.assertEqual(status, 1)
        self.assertIn("1 of 1 offload bundles are not compressed", out)

    def test_no_device_code_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "tool").write_bytes(elf({".text": b"\x90"}))
            status, out = run(Path(tmp))
        self.assertEqual(status, 1)
        self.assertIn("no file with HIP device code", out)

    def test_pe_section(self):
        section = ccob(DEVICE.KR.make_bundle([(GPU, code_object(False))]))
        pe = bytearray(0x200)
        pe[:2] = b"MZ"
        struct.pack_into("<I", pe, 0x3C, 0x80)
        pe[0x80:0x84] = b"PE\0\0"
        struct.pack_into("<HH", pe, 0x84, 0x8664, 1)
        struct.pack_into("<H", pe, 0x80 + 20, 0)
        entry = 0x80 + 24
        pe[entry:entry + 8] = b".hip_fat"
        struct.pack_into("<IIII", pe, entry + 8, len(section), 0x1000, len(section), len(pe))
        pe += section
        self.assertEqual(DEVICE.fatbin(bytes(pe)), section)


if __name__ == "__main__":
    unittest.main()
