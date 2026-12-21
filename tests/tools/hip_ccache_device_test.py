#!/usr/bin/env python3
"""CPU-only regressions for the Linux HIP compiler-cache launcher."""

import importlib.util
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "cmake/hip_ccache_device.py"
SPEC = importlib.util.spec_from_file_location("hip_ccache_device", SCRIPT)
LAUNCHER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCHER)

# Stands in for clang++: a preprocessing run (-E) writes its pass and the
# DEVICE_TEXT or HOST_TEXT environment value; a compile writes the object.
COMPILER = """#!/bin/sh
echo "compiler $*" >> "$LOG"
[ -n "$CCC_OVERRIDE_OPTIONS" ] && echo "override $CCC_OVERRIDE_OPTIONS" >> "$LOG"
out=
arch=
prev=
for arg in "$@"; do
  [ "$prev" = -o ] && out=$arg
  case $arg in --offload-arch=*) arch=$arg ;; esac
  prev=$arg
done
case " $* " in
  *" --offload-host-only -E "*) echo "host $HOST_TEXT" > "$out" ;;
  *" -E "*) [ -n "$FAIL_DEVICE" ] && exit 1; echo "$arch $DEVICE_TEXT" > "$out" ;;
  *) echo object > "$out" ;;
esac
"""

# Stands in for ccache: records the extra files' contents, then compiles.
CCACHE = """#!/bin/sh
echo "ccache $*" >> "$LOG"
old=$IFS; IFS=:
for extra in $CCACHE_EXTRAFILES; do echo "extra $(cat "$extra")" >> "$LOG"; done
IFS=$old
[ "$1" = base_dir= ] || exit 64
shift
exec "$@"
"""


@unittest.skipIf(os.name == "nt", "the launcher is for Linux builds")
class HipCcacheDeviceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.log = self.dir / "log"
        self.compiler = self.script("clang++", COMPILER)
        self.ccache = self.script("ccache", CCACHE)
        self.object = self.dir / "k.hip.o"
        self.args = ["-O2", "--offload-arch=gfx1150", "--offload-arch=gfx1151",
                     "-MD", "-MT", "k.hip.o", "-MF", "k.hip.o.d",
                     "-o", str(self.object), "-x", "hip", "-c", "k.hip"]

    def tearDown(self):
        self.tmp.cleanup()

    def script(self, name, text):
        path = self.dir / name
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    def run_launcher(self, **env):
        environment = dict(os.environ, LOG=str(self.log), DEVICE_TEXT="v1", HOST_TEXT="h1")
        environment.pop("CCACHE_EXTRAFILES", None)
        environment.update(env)
        result = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), self.ccache, self.compiler] + self.args,
            env=environment)
        return result.returncode, self.log.read_text().splitlines()

    def test_device_command_preprocesses_one_target(self):
        command = LAUNCHER.pass_command("clang++", self.args, "gfx1151", "out.i")
        self.assertEqual(command, [
            "clang++", "-O2", "-x", "hip", "k.hip",
            "--offload-arch=gfx1151", "--offload-device-only", "-E", "-o", "out.i"])

    def test_host_command_keeps_every_target(self):
        command = LAUNCHER.pass_command("clang++", self.args, None, "out.i")
        self.assertEqual(command, [
            "clang++", "-O2", "--offload-arch=gfx1150", "--offload-arch=gfx1151",
            "-x", "hip", "k.hip", "--offload-host-only", "-E", "-o", "out.i"])

    def test_architectures_split_lists_and_drop_repeats(self):
        self.assertEqual(
            LAUNCHER.architectures(["--offload-arch=gfx1150,gfx1151", "--offload-arch=gfx1150"]),
            ["gfx1150", "gfx1151"])

    def test_ccache_hashes_every_pass(self):
        code, log = self.run_launcher()
        self.assertEqual(code, 0)
        self.assertEqual(self.object.read_text(), "object\n")
        self.assertIn("extra host h1", log)
        self.assertIn("extra --offload-arch=gfx1150 v1", log)
        self.assertIn("extra --offload-arch=gfx1151 v1", log)
        # The real compile goes through ccache with its arguments untouched.
        self.assertIn("ccache base_dir= " + " ".join([self.compiler] + self.args), log)
        self.assertEqual(sorted(p.name for p in self.dir.glob("*.i")), [])

    def test_device_text_reaches_the_key(self):
        _, first = self.run_launcher()
        self.log.unlink()
        _, second = self.run_launcher(DEVICE_TEXT="v2")
        self.log.unlink()
        _, third = self.run_launcher(HOST_TEXT="h2")
        extras = lambda log: [line for line in log if line.startswith("extra ")]
        self.assertNotEqual(extras(first), extras(second))
        self.assertNotEqual(extras(first), extras(third))

    def test_existing_extra_files_are_kept(self):
        other = self.dir / "other"
        other.write_text("kept\n")
        _, log = self.run_launcher(CCACHE_EXTRAFILES=str(other))
        self.assertIn("extra kept", log)
        self.assertIn("extra --offload-arch=gfx1151 v1", log)

    def test_failed_device_pass_compiles_without_ccache(self):
        code, log = self.run_launcher(FAIL_DEVICE="1")
        self.assertEqual(code, 0)
        self.assertEqual(self.object.read_text(), "object\n")
        self.assertFalse([line for line in log if line.startswith("ccache ")])

    def test_compile_without_a_gpu_target_is_not_cached(self):
        self.args = [arg for arg in self.args if not arg.startswith("--offload-arch=")]
        code, log = self.run_launcher()
        self.assertEqual(code, 0)
        self.assertFalse([line for line in log if line.startswith("ccache ")])


    def restore(self, args, edits):
        """What the clang driver makes of `args` under CCC_OVERRIDE_OPTIONS:
        each s/<regex>/<replacement>/ edit rewrites every argument's first
        match."""
        words = edits.split()
        self.assertEqual(words[0], "#")
        for edit in words[1:]:
            pattern, replacement = edit[2:-1].split("/")
            args = [re.sub(pattern, replacement, arg, count=1) for arg in args]
        return args

    def test_mixed_xarch_options_reach_clang_unchanged(self):
        xarch = ["-Xarch_host", "-ffunction-sections", "-gline-tables-only",
                 "-Xarch_device", "-mllvm=-amdgpu-sched-strategy=iterative-ilp",
                 "-Xarch_host", "-gz=zlib", "-Xarch_device", "-g0"]
        self.args = self.args[:1] + xarch + self.args[1:]
        code, log = self.run_launcher()
        self.assertEqual(code, 0)
        compile_line = next(line for line in log if line.startswith("ccache "))
        self.assertNotIn("-Xarch_", compile_line)
        hidden = compile_line.split()[3:]
        self.assertIn("--gufo-xarch=device", hidden)
        self.assertIn("--gufo-xarch-value=-g0", hidden)
        # The clang driver restores the original command, in order.
        self.assertIn("override " + LAUNCHER.XARCH_RESTORE, log)
        self.assertEqual(self.restore(hidden, LAUNCHER.XARCH_RESTORE), self.args)
        # The passes preprocess the original options.
        passes = [line for line in log if line.startswith("compiler ") and " -E " in line]
        self.assertEqual(len(passes), 3)
        self.assertTrue(all("-Xarch_device -g0" in line for line in passes))

    def test_compile_without_xarch_options_gets_no_edits(self):
        _, log = self.run_launcher()
        self.assertFalse([line for line in log if line.startswith("override ")])

    def test_callers_override_options_keep_xarch_options(self):
        self.args = ["-Xarch_device", "-g0"] + self.args
        _, log = self.run_launcher(CCC_OVERRIDE_OPTIONS="# +-v")
        self.assertIn("override # +-v", log)
        self.assertIn("ccache base_dir= " + " ".join([self.compiler] + self.args), log)


if __name__ == "__main__":
    unittest.main()
