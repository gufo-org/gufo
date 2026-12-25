#!/usr/bin/env python3
"""Windows packaging regressions; runs on Linux and Windows (standard library only)."""

import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/windows"))
sys.path.insert(0, str(ROOT / "tools/ci"))
spec = importlib.util.spec_from_file_location("check_bundle", ROOT / "tools/windows/check_bundle.py")
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)
spec = importlib.util.spec_from_file_location("stage_bundle", ROOT / "tools/windows/stage_bundle.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


def portable_executable(path, imports=(), delayed=(), machine=0x8664):
    """A minimal PE32+ image with these import and delay-import DLL names."""
    raw, base = 0x200, 0x1000
    names, strings = {}, b""
    for name in (*imports, *delayed):
        names[name] = base + 0x400 + len(strings)
        strings += name.encode("ascii") + b"\0"
    table = b"".join(struct.pack("<IIIII", 0, 0, 0, names[name], 0) for name in imports) + bytes(20)
    delay = b"".join(struct.pack("<IIIIIIII", 1, names[name], 0, 0, 0, 0, 0, 0) for name in delayed) + bytes(32)
    section = table.ljust(0x200, b"\0") + delay.ljust(0x200, b"\0") + strings
    directories = [(0, 0)] * 16
    directories[1] = (base, len(table))
    directories[13] = (base + 0x200, len(delay))
    optional = bytearray(240)
    struct.pack_into("<H", optional, 0, 0x20B)
    struct.pack_into("<I", optional, 108, 16)
    for index, (rva, size) in enumerate(directories):
        struct.pack_into("<II", optional, 112 + 8 * index, rva, size)
    header = bytearray(0x40)
    header[:2] = b"MZ"
    struct.pack_into("<I", header, 0x3C, 0x40)
    coff = b"PE\0\0" + struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, len(optional), 0x22)
    sections = struct.pack("<8sIIIIIIHHI", b".idata", len(section), base, len(section), raw, 0, 0, 0, 0, 0)
    image = (bytes(header) + coff + bytes(optional) + sections).ljust(raw, b"\0") + section
    Path(path).write_bytes(image)


class WindowsBundleTest(unittest.TestCase):
    def test_missing_transitive_openmp_fails_even_if_installed_on_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gufo.exe").touch()
            (root / "rocalution.dll").touch()
            imports = {
                "gufo.exe": {"rocalution.dll", "kernel32.dll"},
                "rocalution.dll": {"libomp140.x86_64.dll"},
                "LIBOMP140.x86_64.DLL": {"api-ms-win-crt-runtime-l1-1-0.dll"},
            }
            with patch.object(bundle, "imported_dlls", side_effect=lambda p: imports[p.name]):
                self.assertEqual(
                    bundle.check_bundle(root),
                    ["rocalution.dll requires unbundled libomp140.x86_64.dll"],
                )
                (root / "LIBOMP140.x86_64.DLL").touch()
                self.assertEqual(bundle.check_bundle(root), [])

    def test_audio_imports_allow_winmm_but_require_bundled_codecs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("gufo.exe", "sndfile.dll", "out123.dll"):
                (root / name).touch()
            imports = {
                "gufo.exe": {"sndfile.dll"},
                "sndfile.dll": {"libmpg123.dll"},
                "out123.dll": {"WINMM.DLL"},
                "libmpg123.dll": {"kernel32.dll"},
            }
            with patch.object(bundle, "imported_dlls", side_effect=lambda p: imports[p.name]):
                self.assertEqual(
                    bundle.check_bundle(root),
                    ["sndfile.dll requires unbundled libmpg123.dll"],
                )
                (root / "libmpg123.dll").touch()
                self.assertEqual(bundle.check_bundle(root), [])

    def test_video_imports_allow_ncrypt_but_require_bundled_codecs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("gufo.exe", "avformat-63.dll"):
                (root / name).touch()
            imports = {
                "gufo.exe": {"avformat-63.dll"},
                "avformat-63.dll": {"NCRYPT.DLL", "avcodec-63.dll"},
                "avcodec-63.dll": {"kernel32.dll"},
            }
            with patch.object(bundle, "imported_dlls", side_effect=lambda p: imports[p.name]):
                self.assertEqual(
                    bundle.check_bundle(root),
                    ["avformat-63.dll requires unbundled avcodec-63.dll"],
                )
                (root / "avcodec-63.dll").touch()
                self.assertEqual(bundle.check_bundle(root), [])

    def test_rust_standard_library_imports_are_system_dlls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gufo.exe").touch()
            imports = {"gufo.exe": {"bcryptprimitives.dll", "USERENV.dll", "kernel32.dll"}}
            with patch.object(bundle, "imported_dlls", side_effect=lambda p: imports[p.name]):
                self.assertEqual(bundle.check_bundle(root), [])

    def test_lazy_video_libraries_are_required_without_pe_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gufo.exe").touch()
            (root / "gufo-video-libraries.txt").write_text("avformat-63.dll\n", encoding="utf-8")
            with patch.object(bundle, "imported_dlls", return_value={"kernel32.dll"}):
                self.assertEqual(bundle.check_bundle(root),
                                 ["video runtime requires unbundled avformat-63.dll"])
                (root / "AVFORMAT-63.DLL").touch()
                self.assertEqual(bundle.check_bundle(root), [])

    def test_developer_and_crt_libraries_are_not_system_dependencies(self):
        for name in ("libomp140.x86_64.dll", "libomp.dll", "msvcp140.dll", "vcruntime140.dll"):
            with self.subTest(name=name):
                self.assertFalse(bundle.is_system_dll(name))
        self.assertTrue(bundle.is_system_dll("KERNEL32.DLL"))

    def test_normal_and_delay_imports_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "gufo.exe"
            portable_executable(image, imports=["KERNEL32.dll"], delayed=["missing.dll"])
            self.assertEqual(bundle.imported_dlls(image), {"kernel32.dll", "missing.dll"})
            self.assertEqual(bundle.imported_dlls(image, delayed_only=True), {"missing.dll"})
            portable_executable(image, imports=["KERNEL32.dll"], machine=0x14C)
            with self.assertRaisesRegex(ValueError, "x86-64"):
                bundle.imported_dlls(image)
            image.write_bytes(b"MZ" + bytes(100))
            with self.assertRaises(ValueError):
                bundle.imported_dlls(image)

    def test_runtime_library_manifest_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gufo.exe").touch()
            (root / "runtime-libraries.txt").write_text("loom_text_embed.dll\n", encoding="utf-8")
            with patch.object(bundle, "imported_dlls", return_value={"kernel32.dll"}):
                self.assertEqual(bundle.check_bundle(root),
                                 ["runtime requires unbundled loom_text_embed.dll"])
                (root / "loom_text_embed.dll").touch()
                self.assertEqual(bundle.check_bundle(root), [])

    def sdk(self, root):
        """A fake SDK: gufo.exe imports HIP; HIP imports kpack and opens comgr."""
        sdk = root / "sdk"
        (sdk / "rocblas/library").mkdir(parents=True)
        (sdk / "rocblas/library/TensileLibrary_gfx1151.dat").write_bytes(b"kernels")
        portable_executable(sdk / "amdhip64_7.dll", imports=["rocm_kpack.dll", "KERNEL32.dll"])
        with open(sdk / "amdhip64_7.dll", "ab") as file:
            file.write(b"\0amd_comgr.dll\0hsa-amd-aqlprofile64.dll\0")
        portable_executable(sdk / "rocm_kpack.dll", imports=["kernel32.dll"])
        portable_executable(sdk / "amd_comgr.dll", imports=["kernel32.dll"])
        portable_executable(sdk / "rocblas.dll", imports=["amdhip64_7.dll"])
        portable_executable(sdk / "MIOpen.dll", imports=["amdhip64_7.dll"])
        portable_executable(sdk / "hsa-amd-aqlprofile64.dll", imports=["kernel32.dll"])
        portable_executable(sdk / "loom_text_embed.dll", imports=["kernel32.dll"])
        out = root / "out"
        out.mkdir()
        portable_executable(out / "gufo.exe", imports=["rocblas.dll", "KERNEL32.dll"],
                            delayed=["xrt_coreutil.dll"])
        return sdk, out

    def vendor(self, unused=None):
        return {"loads": [
            {"by": "amdhip64_7.dll", "beside": ["amd_comgr.dll"], "why": "code objects"},
            {"by": "rocblas.dll", "data": "rocblas", "why": "kernels"}],
            "unused": unused or {}}

    def test_staging_copies_the_import_closure_and_vendor_loads_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdk, out = self.sdk(Path(tmp))
            registry = stage.runtime_bundle.load_registry()
            copied, required, problems = stage.stage(
                out, [out / "gufo.exe"], [out, sdk], registry,
                self.vendor({"hsa-amd-aqlprofile64.dll": "profiler only"}), {"loom"})
            self.assertEqual(problems, [])
            self.assertEqual(copied, ["amd_comgr.dll", "amdhip64_7.dll", "gufo.exe", "loom_text_embed.dll",
                                      "rocblas.dll", "rocm_kpack.dll"])
            self.assertEqual(required, ["loom_text_embed.dll"])
            self.assertTrue((out / "rocblas/library/TensileLibrary_gfx1151.dat").is_file())
            self.assertFalse((out / "MIOpen.dll").exists())

    def test_a_release_is_staged_from_the_bundle_with_the_sdk_as_last_search(self):
        """The bundle lacks the SDK libraries declared unused, so searching only it fails."""
        with tempfile.TemporaryDirectory() as tmp:
            sdk, bundle_dir = self.sdk(Path(tmp))
            registry = stage.runtime_bundle.load_registry()
            vendor = self.vendor({"hsa-amd-aqlprofile64.dll": "profiler only"})
            stage.stage(bundle_dir, [bundle_dir / "gufo.exe"], [bundle_dir, sdk], registry, vendor, {"loom"})
            portable_executable(bundle_dir / "gpu_test_only.dll", imports=["kernel32.dll"])
            for search, expected in (
                    ([bundle_dir], ["hsa-amd-aqlprofile64.dll is declared unused but no search directory has it"]),
                    ([bundle_dir, sdk], [])):
                release = Path(tmp) / f"release{len(search)}"
                release.mkdir()
                (release / "gufo.exe").write_bytes((bundle_dir / "gufo.exe").read_bytes())
                copied, _, problems = stage.stage(release, [release / "gufo.exe"], [release, *search],
                                                  registry, vendor, {"loom"})
                self.assertEqual(problems, expected)
                self.assertNotIn("gpu_test_only.dll", copied)

    def test_staging_fails_on_undeclared_sdk_names_and_missing_libraries(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdk, out = self.sdk(Path(tmp))
            registry = stage.runtime_bundle.load_registry()
            _, _, problems = stage.stage(out, [out / "gufo.exe"], [out, sdk], registry, self.vendor(), set())
            self.assertEqual(len(problems), 1)
            self.assertIn("amdhip64_7.dll names hsa-amd-aqlprofile64.dll", problems[0])
            for directory in (sdk, out):
                for name in ("rocm_kpack.dll", "loom_text_embed.dll"):
                    (directory / name).unlink(missing_ok=True)
            _, _, problems = stage.stage(out, [out / "gufo.exe"], [out, sdk], registry,
                                         self.vendor({"hsa-amd-aqlprofile64.dll": "profiler only"}), {"loom"})
            self.assertEqual(problems, [
                "no loom_text_embed.dll to bundle, which Gufo opens itself (loom_text_embed)",
                "amdhip64_7.dll imports rocm_kpack.dll, which no search directory has"])

    def test_build_tree_staging_leaves_other_libraries_to_the_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdk, out = self.sdk(Path(tmp))
            portable_executable(out / "gufo.exe", imports=["rocblas.dll", "vcpkg_only.dll"])
            copied, _, problems = stage.stage(out, [out / "gufo.exe"], [sdk], None, self.vendor(), None,
                                              build_tree=True)
            self.assertEqual(problems, [])
            self.assertIn("amd_comgr.dll", copied)
            self.assertNotIn("vcpkg_only.dll", copied)

    def test_driver_libraries_must_be_delay_loaded_and_not_bundled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gufo.exe").touch()
            imports = {"gufo.exe": {"xrt_coreutil.dll", "kernel32.dll"}}
            delayed = {"gufo.exe": set()}

            def fake(path, delayed_only=False):
                return (delayed if delayed_only else imports)[path.name]

            with patch.object(bundle, "imported_dlls", side_effect=fake):
                self.assertEqual(
                    bundle.check_bundle(root),
                    ["gufo.exe must delay-load driver library xrt_coreutil.dll"],
                )
                delayed["gufo.exe"] = {"xrt_coreutil.dll"}
                self.assertEqual(bundle.check_bundle(root), [])
                imports["xrt_coreutil.dll"] = {"kernel32.dll"}
                (root / "xrt_coreutil.dll").touch()
                self.assertEqual(
                    bundle.check_bundle(root),
                    ["bundle ships xrt_coreutil.dll, which must come from its driver"],
                )

    def test_npu_dispatch_libraries_import_system_dlls_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gufo.exe").touch()
            (root / "npu" / "q8gemm").mkdir(parents=True)
            (root / "npu" / "q8gemm" / "q8gemm_dispatch.dll").touch()
            imports = {"gufo.exe": {"kernel32.dll"}, "q8gemm_dispatch.dll": {"kernel32.dll"}}
            with patch.object(bundle, "imported_dlls", side_effect=lambda p: imports[p.name]):
                self.assertEqual(bundle.check_bundle(root), [])
                imports["q8gemm_dispatch.dll"].add("vcruntime140.dll")
                self.assertEqual(
                    bundle.check_bundle(root),
                    ["npu/q8gemm/q8gemm_dispatch.dll requires non-system vcruntime140.dll"],
                )

    def test_missing_executable_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "missing gufo.exe"):
                bundle.check_bundle(Path(tmp))


if __name__ == "__main__":
    unittest.main()
