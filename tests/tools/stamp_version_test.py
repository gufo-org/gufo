import ctypes
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "windows"))
import stamp_version  # noqa: E402


def version_strings(path):
    version = ctypes.WinDLL("version")
    size = version.GetFileVersionInfoSizeW(str(path), None)
    data = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(str(path), 0, size, data):
        raise ctypes.WinError()
    fields = {}
    for name in ("CompanyName", "FileDescription", "FileVersion", "OriginalFilename",
                 "ProductName", "ProductVersion"):
        value = ctypes.c_wchar_p()
        length = ctypes.c_uint()
        query = f"\\StringFileInfo\\040904b0\\{name}"
        if version.VerQueryValueW(data, query, ctypes.byref(value), ctypes.byref(length)):
            fields[name] = value.value
    fixed = ctypes.POINTER(ctypes.c_uint32 * 13)()
    length = ctypes.c_uint()
    version.VerQueryValueW(data, "\\", ctypes.byref(fixed), ctypes.byref(length))
    fields["raw"] = (fixed.contents[2], fixed.contents[3])
    return fields


class StampVersionTest(unittest.TestCase):
    def test_rejects_versions_a_file_version_cannot_hold(self):
        for version in ("0.42", "v0.42.0", "0.42.0-rc1", "0.65536.0"):
            with self.assertRaises(ValueError):
                stamp_version.version_resource(version, "d", "x.dll")

    @unittest.skipUnless(os.name == "nt", "UpdateResourceW is Windows-only")
    def test_stamped_library_reports_version_and_still_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Any DLL serves; python3.dll ships beside every Windows Python.
            library = Path(tmp) / "q8gemm_dispatch.dll"
            shutil.copyfile(Path(sys.base_prefix) / "python3.dll", library)
            stamp_version.stamp(library, "0.42.1", "Gufo NPU dispatch library (q8gemm_dispatch)")
            self.assertEqual(version_strings(library), {
                "CompanyName": "gufo contributors",
                "FileDescription": "Gufo NPU dispatch library (q8gemm_dispatch)",
                "FileVersion": "0.42.1",
                "OriginalFilename": "q8gemm_dispatch.dll",
                "ProductName": "Gufo",
                "ProductVersion": "0.42.1",
                "raw": (42, 1 << 16),
            })
            module = ctypes.WinDLL(str(library))
            ctypes.windll.kernel32.FreeLibrary.argtypes = [ctypes.c_void_p]
            ctypes.windll.kernel32.FreeLibrary(module._handle)


if __name__ == "__main__":
    unittest.main()
