#!/usr/bin/env python3
"""The exported upstream libraries keep HRX's link order, flags and header paths."""

import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/models/loom/upstream"))
import export_upstream  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_windows_words_keep_backslashes_and_quoted_spaces(self):
        self.assertEqual(export_upstream.split(r'lld-link.exe /out:a.dll "C:\Program Files\x.lib" b\c.lib', True),
                         ["lld-link.exe", "/out:a.dll", r"C:\Program Files\x.lib", r"b\c.lib"])

    def test_windows_words_keep_quotes_that_belong_to_a_value(self):
        self.assertEqual(export_upstream.split(r'cl -DV=\"1.2.0\" "-DN=\"a b\"" "C:\dir\\" -DE="" x', True),
                         ["cl", '-DV="1.2.0"', '-DN="a b"', "C:\\dir\\", "-DE=", "x"])

    def test_compile_interface_drops_only_the_stubs_own_files(self):
        words = ["cc", "-DA=1", "-I/src/include", "-isystem", "/src/third", "-O3", "-fPIC", "-MD", "-MT", "x.o",
                 "-MF", "x.d", "-o", "x.o", "-c", "/b/loom_upstream_stub.c"]
        includes, flags = export_upstream.compile_interface(words, Path("/b"), False)
        # resolve(): on Windows the result names the drive.
        self.assertEqual(includes, [("", Path("/src/include").resolve()), ("SYSTEM", Path("/src/third").resolve())])
        self.assertEqual(flags, ["-DA=1", "-O3", "-fPIC"])

    def test_windows_keeps_the_c_runtime_and_finds_the_linker(self):
        words = ["clang-cl.exe", "/nologo", "-TC", "-DA=1", "-I/src/include", "-imsvc/src/third", "/O2", "-MD",
                 "/showIncludes", "/Fostub.obj", "/Fdstub.pdb", "-c", "--", "loom_upstream_stub.c"]
        includes, flags = export_upstream.compile_interface(words, Path("/b"), True)
        self.assertEqual([kind for kind, _ in includes], ["", "SYSTEM"])
        self.assertEqual(flags, ["-DA=1", "/O2", "-MD"])

        compiled = r"C:\llvm\clang-cl.exe /nologo -DA=1 -c -- C:\b\loom_upstream_stub.c"
        linked = (r'cmd.exe /C "cd . && cmake.exe -E vs_link_dll --intdir=x --manifests -- python.exe -B rsp.py '
                  r'--iree-native-linker lld-link.exe /nologo a.lib /out:loom_upstream.dll /dll /INCREMENTAL:NO && cd ."')
        ninja = unittest.mock.Mock(stdout=f"{compiled}\n{linked}\n")
        with unittest.mock.patch.object(export_upstream.subprocess, "run", return_value=ninja):
            _, words = export_upstream.commands(Path("/b"), True)
        self.assertEqual(words, ["lld-link.exe", "/nologo", "a.lib", "/out:loom_upstream.dll", "/dll", "/INCREMENTAL:NO"])


@unittest.skipUnless(sys.platform == "linux" and shutil.which("cmake") and shutil.which("ninja"), "needs cmake and ninja")
class ExportTest(unittest.TestCase):
    """A small project in HRX's place, exported and linked by a second one."""

    def run_cmake(self, *args):
        run = subprocess.run(["cmake", *map(str, args)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_windows_linker_options_are_not_files(self):
        """CMake reads /OPTION as a path on Linux too: ninja then misses a file."""
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp)
            (build / "lib").mkdir()
            (build / "a.lib").write_bytes(b"")
            linked = ["lld-link.exe", "/nologo", "a.lib", "kernel32.lib", "/out:x.dll", "/dll", "/INCREMENTAL:NO", "/OPT:REF"]
            libraries, copies = export_upstream.link_interface(linked, build, True)
            self.assertEqual(copies, {build / "a.lib": "0000.lib"})
            self.assertEqual(libraries[1:], ["kernel32.lib", "-INCREMENTAL:NO", "-OPT:REF"])
            shutil.copyfile(build / "a.lib", build / "lib/0000.lib")
            (build / "loom_upstream.cmake").write_text(
                export_upstream.cmake_file("abc123", [], ['-DV="1 2"', "-O2"], libraries))
            (build / "user.c").write_text('_Static_assert(sizeof(V) == 4, "V is a string of three characters");\n')
            (build / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.26)\nproject(user C)\ninclude(loom_upstream.cmake)\n"
                "add_library(user SHARED user.c)\ntarget_link_libraries(user PRIVATE loom_upstream_libraries)\n"
                "add_library(compiled OBJECT user.c)\ntarget_link_libraries(compiled PRIVATE loom_upstream_libraries)\n")
            self.run_cmake("-S", build, "-B", build / "b", "-GNinja")
            self.run_cmake("--build", build / "b", "--target", "compiled")
            # The options are the Windows linker's, so plan the link only.
            self.run_cmake("--build", build / "b", "--target", "user", "--", "-n")

    def test_a_second_project_builds_against_the_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, build, prefix, user = (Path(tmp) / name for name in ("s", "s/build", "prefix", "user"))
            (source / "include/up").mkdir(parents=True)
            user.mkdir()
            (source / "LICENSE").write_text("license\n")
            (source / "include/up/a.h").write_text("int a(void);\n")
            (source / "a.c").write_text('#include "up/a.h"\n#include "generated.h"\nint a(void) { return GENERATED + VALUE; }\n')
            # An object that nothing references must still be linked.
            (source / "registered.c").write_text("int registered(void) { return 1; }\n")
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.26)\nproject(up C)\nset(CMAKE_POSITION_INDEPENDENT_CODE ON)\n"
                'file(WRITE "${CMAKE_BINARY_DIR}/generated.h" "#define GENERATED 40\\n")\n'
                "add_library(a STATIC a.c)\ntarget_compile_definitions(a PUBLIC VALUE=2)\n"
                'target_include_directories(a PUBLIC include "${CMAKE_BINARY_DIR}")\n'
                "add_library(registered OBJECT registered.c)\n"
                'file(WRITE "${CMAKE_BINARY_DIR}/loom_upstream_stub.c" "int loom_upstream_stub(void) { return 0; }\\n")\n'
                'add_library(loom_upstream SHARED "${CMAKE_BINARY_DIR}/loom_upstream_stub.c")\n'
                "target_link_libraries(loom_upstream PRIVATE a registered m)\n")
            self.run_cmake("-S", source, "-B", build, "-GNinja", "-DCMAKE_BUILD_TYPE=Release")
            self.run_cmake("--build", build, "--target", "loom_upstream", "--", "-d", "keeprsp")
            export_upstream.export(source, build, prefix, "abc123")
            self.assertIn('set(LOOM_UPSTREAM_REVISION "abc123")', (prefix / "loom_upstream.cmake").read_text())
            self.assertTrue((prefix / "include/source/include/up/a.h").is_file())
            self.assertTrue((prefix / "include/build/generated.h").is_file())
            self.assertTrue((prefix / "LICENSE").is_file())
            shutil.rmtree(source)  # The export must stand alone.

            (user / "user.c").write_text('#include "up/a.h"\n#include "generated.h"\n'
                                         "int main(void) { return a() == GENERATED + VALUE ? 0 : 1; }\n")
            (user / "CMakeLists.txt").write_text(
                f'cmake_minimum_required(VERSION 3.26)\nproject(user C)\ninclude("{prefix}/loom_upstream.cmake")\n'
                "add_executable(user user.c)\ntarget_link_libraries(user PRIVATE loom_upstream_libraries)\n"
                "enable_testing()\n")
            self.run_cmake("-S", user, "-B", user / "b", "-GNinja")
            self.run_cmake("--build", user / "b")
            self.assertEqual(subprocess.run([user / "b/user"]).returncode, 0)
            self.assertIn(b"registered", (user / "b/user").read_bytes())


if __name__ == "__main__":
    sys.exit(unittest.main())
