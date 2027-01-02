#!/usr/bin/env python3
"""CPU-only regressions for HIP bundle extraction and the comparison of two builds."""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import struct
import subprocess
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "kernel_resources", ROOT / "tools/ci/check-kernel-resources.py")
RESOURCES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RESOURCES)


class KernelResourcesTest(unittest.TestCase):
    def test_bundler_gets_one_output_per_target(self):
        targets = ["host-x86_64-unknown-linux-gnu-", "hipv4-amdgcn-amd-amdhsa--gfx1151"]
        payloads = [b"", b"device code"]
        # An unsupported compression method requires the external fallback,
        # independently of the Python version or installed zstd packages.
        blob = b"CCOB" + struct.pack("<HH", 3, 65535) + bytes(24)

        def bundler(command, **kwargs):
            if "--list" in command:
                return subprocess.CompletedProcess(command, 0, "\n".join(targets))
            outputs = [arg.removeprefix("--output=") for arg in command
                       if arg.startswith("--output=")]
            self.assertEqual(len(outputs), len(targets))
            self.assertIn("--targets=" + ",".join(targets), command)
            for output, payload in zip(outputs, payloads):
                Path(output).write_bytes(payload)
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(RESOURCES.subprocess, "run", side_effect=bundler):
            result = RESOURCES.inflate_ccob(blob, "/hip/clang-offload-bundler")
        self.assertEqual(list(RESOURCES.bundle_entries(result)), list(zip(targets, payloads)))

    def test_hip_bundler_precedes_unrelated_path_compiler(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(RESOURCES.shutil, "which", side_effect=lambda name: "/path/" + name), \
             mock.patch.object(RESOURCES.os.path, "isfile", return_value=True), \
             mock.patch.object(RESOURCES.subprocess, "run", return_value=
                               subprocess.CompletedProcess([], 0, "/hip/bin\n")):
            self.assertEqual(RESOURCES.find_bundler(None), "/hip/bin/clang-offload-bundler")

    def test_missing_explicit_bundler_fails(self):
        with mock.patch.object(RESOURCES.os.path, "isfile", return_value=False):
            with self.assertRaisesRegex(SystemExit, "offload bundler not found"):
                RESOURCES.find_bundler("/missing/bundler")


class WavesPerSimdTest(unittest.TestCase):
    """The occupancy model per target: VGPRs per SIMD from the AMD ROCm GPU
    specification sheet (VGPR file per WGP / 4 SIMDs / 128 bytes per wave32
    VGPR), 16 wave slots per SIMD on RDNA2 and later."""

    def test_gfx1151_model_is_unchanged(self):
        # 768 KiB per WGP -> 1536 VGPRs per SIMD; the model the tool shipped with.
        self.assertEqual(RESOURCES.waves(24, "gfx1151"), 16)
        self.assertEqual(RESOURCES.waves(96, "gfx1151"), 16)
        self.assertEqual(RESOURCES.waves(120, "gfx1151"), 12)
        self.assertEqual(RESOURCES.waves(192, "gfx1151"), 8)

    def test_gfx1150_has_a_smaller_file(self):
        # 512 KiB per WGP -> 1024 VGPRs per SIMD (Strix Point).
        self.assertEqual(RESOURCES.waves(24, "gfx1150"), 16)
        self.assertEqual(RESOURCES.waves(48, "gfx1150"), 16)
        self.assertEqual(RESOURCES.waves(64, "gfx1150"), 14)
        self.assertEqual(RESOURCES.waves(120, "gfx1150"), 8)

    def test_gfx1103_shares_the_gfx1150_file_size(self):
        # 512 KiB per WGP -> 1024 VGPRs per SIMD (RDNA3 Phoenix/Hawk Point).
        self.assertEqual(RESOURCES.waves(24, "gfx1103"), 16)
        self.assertEqual(RESOURCES.waves(48, "gfx1103"), 16)
        self.assertEqual(RESOURCES.waves(64, "gfx1103"), 14)
        self.assertEqual(RESOURCES.waves(120, "gfx1103"), 8)

    def test_feature_suffix_does_not_change_the_model(self):
        self.assertEqual(RESOURCES.waves(64, "gfx1103:sramecc+:xnack-"),
                         RESOURCES.waves(64, "gfx1103"))

    def test_unknown_architecture_is_rejected(self):
        with self.assertRaisesRegex(SystemExit, "gfx1030"):
            RESOURCES.waves(64, "gfx1030")


def kernel(scratch=0, vgpr=24, vgpr_spill=0):
    return {"arch": "gfx1151", "scratch": scratch, "vgpr": vgpr,
            "vgpr_spill": vgpr_spill, "sgpr_spill": 0}


class CompareTest(unittest.TestCase):
    # Mangled name -> demangled name. The table keeps the test independent of
    # the demangler on the machine.
    NAMES = {
        "_Z4gemmILi8ELb1EEvPKf": "void gemm<8, true>(float const*)",
        "_Z4gemmILi8ELb1EEvPKfi": "void gemm<8, true>(float const*, int)",
        "_Z4gemmILi8ELb1EEvPKfj": "void gemm<8, true>(float const*, unsigned int)",
        "_Z4gemmILi8ELb1EEvPKfm": "void gemm<8, true>(float const*, unsigned long)",
        "_Z4gemmILi4ELb1EEvPKfi": "void gemm<4, true>(float const*, int)",
    }
    OLD, INT, UINT, ULONG, OTHER = NAMES

    def compare(self, base, cand):
        out = io.StringIO()
        with mock.patch.object(RESOURCES, "demangle",
                               side_effect=lambda names: {n: self.NAMES[n] for n in names}), \
             contextlib.redirect_stdout(out):
            return RESOURCES.compare(base, cand), out.getvalue()

    def test_equal_signature(self):
        status, _ = self.compare({self.OLD: kernel()}, {self.OLD: kernel()})
        self.assertEqual(status, 0)
        status, _ = self.compare({self.OLD: kernel()}, {self.OLD: kernel(16)})
        self.assertEqual(status, 1)

    def test_changed_signature_is_compared(self):
        status, text = self.compare({self.OLD: kernel()}, {self.INT: kernel(768, 240, 191)})
        self.assertEqual(status, 1)
        self.assertIn(self.NAMES[self.INT], text)
        self.assertIn("scratch increased in 1,", text)
        self.assertIn("1 paired by function name, 0 one side only", text)
        status, _ = self.compare({self.OLD: kernel(768)}, {self.INT: kernel(768)})
        self.assertEqual(status, 0)

    def test_more_spills_alone_are_listed(self):
        # The same as for an equal signature: listed, exit status 0.
        for name in (self.OLD, self.INT):
            status, text = self.compare({self.OLD: kernel(64, 240, 1)}, {name: kernel(64, 240, 9)})
            self.assertEqual(status, 0)
            self.assertIn(self.NAMES[name], text)

    def test_new_kernel_with_scratch_fails(self):
        # Other template arguments make another kernel.
        status, text = self.compare({self.OLD: kernel()}, {self.OLD: kernel(), self.OTHER: kernel(32)})
        self.assertEqual(status, 1)
        self.assertIn("no partner in base", text)
        self.assertIn(self.NAMES[self.OTHER], text)
        status, _ = self.compare({self.OLD: kernel()}, {self.OLD: kernel(), self.OTHER: kernel()})
        self.assertEqual(status, 0)

    def test_removed_kernel_with_scratch_is_only_listed(self):
        status, text = self.compare({self.OLD: kernel(), self.OTHER: kernel(32)}, {self.OLD: kernel()})
        self.assertEqual(status, 0)
        self.assertIn("only in base", text)
        self.assertIn(self.NAMES[self.OTHER], text)

    def test_overloads_stay_unpaired(self):
        status, text = self.compare({self.OLD: kernel(16)},
                                    {self.UINT: kernel(16), self.ULONG: kernel()})
        self.assertEqual(status, 1)
        self.assertIn("0 paired by function name, 3 one side only", text)

    def test_same_name_in_two_files_keeps_the_larger_values(self):
        for order in ((kernel(768, 24, 9), kernel(0, 72)), (kernel(0, 72), kernel(768, 24, 9))):
            kernels = {}
            for k in order:
                RESOURCES.add_kernel(kernels, self.OLD, k)
            self.assertEqual(kernels, {self.OLD: kernel(768, 72, 9)})

    def test_function_name(self):
        for demangled, name in {
            "void a::(anonymous namespace)::k<(a::T)1, 5u>(void (*)(int), int)":
                "a::(anonymous namespace)::k<(a::T)1, 5u>",
            "a::plain(int*)": "a::plain",
            "_ZNot_demangled": "_ZNot_demangled",
        }.items():
            self.assertEqual(RESOURCES.function_name(demangled), name)


if __name__ == "__main__":
    unittest.main()
