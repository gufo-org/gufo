#!/usr/bin/env python3
"""Exercise production discovery/selection using actual model/family directories."""
import copy
import json
import os
import re
import shutil
import stat
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]


PKG_CONFIG = (os.environ.get("GUFO_PKG_CONFIG_EXECUTABLE")
              or shutil.which("pkg-config") or shutil.which("pkgconf"))


# What `discovery_test.py --compiler-check <directory>` saved: CMake's compiler
# and thread library checks, which every new fixture tree would repeat. CTest
# runs that once before the cases; without it each case does its own.
COMPILER_CHECK = os.environ.get("GUFO_DISCOVERY_COMPILER_CHECK")


def save_compiler_check(directory):
    shutil.rmtree(directory, ignore_errors=True)
    with tempfile.TemporaryDirectory(prefix="gufo-discovery-") as temporary:
        source, build = Path(temporary).resolve(), Path(temporary).resolve() / "build"
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.21)\nproject(compiler_check LANGUAGES CXX)\n"
            "find_package(Threads REQUIRED)\n")
        subprocess.run(["cmake", "-S", str(source), "-B", str(build), "-GNinja"], check=True)
        (compiler,) = (path.parent for path in build.glob("CMakeFiles/*/CMakeCXXCompiler.cmake"))
        shutil.copytree(compiler, directory / "CMakeFiles" / compiler.name)
        # CMake reads the copied files only with this marker, as in a tree it
        # configured before. A CMake that ignores it repeats the checks. Some
        # results, such as CMAKE_NM, are only in the cache.
        cache = [("CMAKE_PLATFORM_INFO_INITIALIZED", "INTERNAL", "1"), *re.findall(
            r"^(CMAKE_\w+(?=:FILEPATH)|CMAKE_HAVE_\w+|CMAKE_EXECUTABLE_FORMAT):(FILEPATH|INTERNAL)=(.*)$",
            (build / "CMakeCache.txt").read_text(), re.M)]
    (directory / "cache.cmake").write_text(
        "".join(f'set({name} [==[{value}]==] CACHE {kind} "")\n' for name, kind, value in cache))


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.compiler_checks = 0
        self.timings = {"configure": 0.0, "build": 0.0}
        self.calls = {"configure": 0, "build": 0}
        self.temporary = tempfile.TemporaryDirectory(prefix="gufo-discovery-")
        self.addCleanup(self.temporary.cleanup)
        # Windows may spell TEMP with 8.3 short names, while the manifest glob
        # returns long ones; relative extension sources need one spelling.
        self.source = Path(self.temporary.name).resolve()
        self.build = self.source / "build"
        # Each case has a fresh source tree. Normalize its temporary paths so
        # unchanged runtime objects remain reusable across cases and CI runs.
        # clang-cl also hashes the working directory without debug flags.
        # These disposable fixtures need no directory-specific debug paths;
        # keep header/content validation but share objects across temp roots.
        self.env = dict(os.environ, CCACHE_BASEDIR=str(self.source), CCACHE_NOHASHDIR="true")
        (self.source / "extensions.lock").write_text('{"schema":1,"extensions":[]}')
        (self.source / "main.cpp").write_text('''#include <iostream>
#include "gufo/ext/registry.hpp"
#include "src/formats/json/cpp/json.hpp"
using gufo::json::Value;
Value Entry(const gufo::ext::ExtensionInfo& extension) {
  auto entry = Value::object();
  entry["name"] = extension.name;
  entry["source"] = extension.source;
  if (!extension.revision.empty()) {
    entry["revision"] = extension.revision;
    entry["dirty"] = extension.dirty;
  }
  return entry;
}
int main(int argc, char**) {
  gufo::ext::Registry registry; gufo::ext::RegisterBuiltExtensions(registry);
  if (argc > 1) {
    std::cout << registry.ExcludedKeyDiagnostic("gguf:beta");
    return 0;
  }
  auto built = Value::array(), excluded = Value::array(), providers = Value::array();
  for (const auto& extension : registry.Extensions()) built.push_back(Entry(extension));
  for (const auto& extension : registry.Excluded()) {
    auto entry = Entry(extension.extension);
    entry["reason"] = extension.reason;
    excluded.push_back(std::move(entry));
  }
  for (const auto& provider : registry.Providers()) {
    auto entry = Value::object();
    entry["id"] = provider.id;
    entry["available"] = provider.available;
    entry["reason"] = provider.unavailable_reason;
    providers.push_back(std::move(entry));
  }
  auto report = Value::object();
  report["selectionMode"] = std::string(gufo::ext::ExtensionSelectionMode());
  report["builtExtensions"] = std::move(built);
  report["excludedExtensions"] = std::move(excluded);
  report["providers"] = std::move(providers);
  std::cout << report.dump() << "\\n";
}
''')
        (self.source / "CMakeLists.txt").write_text(f'''cmake_minimum_required(VERSION 3.21)
project(discovery_fixture LANGUAGES CXX)
include("{ROOT.as_posix()}/cmake/CompilerCache.cmake")
set(CMAKE_CXX_STANDARD 20)
set(ENGINE_ENABLE_HIP OFF)
include("{ROOT.as_posix()}/cmake/GufoExtensionDiscovery.cmake")
gufo_discover_extensions()
set(discovery_root "${{PROJECT_SOURCE_DIR}}")
set(PROJECT_SOURCE_DIR "{ROOT.as_posix()}")
find_package(Threads REQUIRED)
add_subdirectory("{ROOT.as_posix()}/src/platform/os" platform)
add_subdirectory("{ROOT.as_posix()}/src/ext" runtime)
set(PROJECT_SOURCE_DIR "${{discovery_root}}")
add_executable(fixture main.cpp)
target_include_directories(fixture PRIVATE "{ROOT.as_posix()}")
gufo_build_discovered_extensions()
get_property(selected GLOBAL PROPERTY GUFO_SELECTED_EXTENSIONS)
gufo_target_extensions(fixture EXTENSIONS ${{selected}})
''')
        self.add("base", family=True)
        self.add("alpha", depends=["base"])
        self.add("beta", hip=True)

    def tearDown(self):
        # CTest retains this in LastTest.log even for successful cases.
        print(f"discovery timing: {self._testMethodName}: "
              f"configure={self.timings['configure']:.2f}s/{self.calls['configure']} calls, "
              f"build={self.timings['build']:.2f}s/{self.calls['build']} calls, "
              f"compiler checks={self.compiler_checks}", flush=True)

    def timed_run(self, phase, command):
        start = time.monotonic()
        try:
            return subprocess.run(command, env=self.env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        finally:
            self.timings[phase] += time.monotonic() - start
            self.calls[phase] += 1

    def add(self, name, depends=None, family=False, hip=False):
        directory = self.source / (f"src/families/test/{name}" if family else f"src/models/{name}")
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {"schema": 1, "name": name, "version": "1.2.3", "api_version": ">= 0.3.0",
                    "depends": depends or [], "platforms": ["linux", "windows"],
                    "targets": {f"{name}_registration": {"requires": []}}}
        if family:
            manifest["kind"] = "library"
            body = f"int {name}_value() {{ return 1; }}"
        else:
            manifest.update(entry=f"{name}_register", registration_target=f"{name}_registration",
                            providers=[{"id": name, "capability": "embeddings", "keys": [f"gguf:{name}"],
                                        "model_ids": [f"{name}-model"], "target": f"{name}_provider", "entry": f"{name}_provide"}],
                            options=[{"name": f"--{name}-path", "type": "path", "commands": ["serve"]}])
            manifest["targets"][f"{name}_provider"] = {"requires": ["hip"] if hip else []}
            body = f'#include "gufo/ext/registry.hpp"\nvoid {name}_register(gufo::ext::Registry&) {{}}'
        (directory / "extension.json").write_text(json.dumps(manifest))
        (directory / "registration.cpp").write_text(body)
        cmake = f"gufo_extension_target(NAME {name}_registration SOURCES registration.cpp LINK_LIBRARIES gufo_ext_runtime)\n"
        if not family:
            (directory / "provider.cpp").write_text(f'''#include "gufo/ext/registry.hpp"
#include "gufo/ext/generated/{name}_constants.hpp"
void {name}_provide(gufo::ext::Registry& r) {{ r.AddProvider(gufo::ext::generated::extension_{name}::kProvider_{name}); }}
''')
            cmake += f"gufo_extension_target(NAME {name}_provider SOURCES provider.cpp LINK_LIBRARIES gufo_ext_runtime)\n"
        (directory / "extension.cmake").write_text(cmake)
        return directory

    def configure(self, *flags, error=None):
        # The first case keeps CMake's own checks, as in a user's build.
        if (COMPILER_CHECK and self._testMethodName != "test_default_lock_excluded_runtime"
                and not (self.build / "CMakeCache.txt").exists()):
            shutil.copytree(Path(COMPILER_CHECK) / "CMakeFiles", self.build / "CMakeFiles", dirs_exist_ok=True)
            flags = ("-C", str(Path(COMPILER_CHECK) / "cache.cmake"), *flags)
        result = self.timed_run("configure", ["cmake", "-S", str(self.source), "-B", str(self.build), "-GNinja", *flags])
        self.compiler_checks += result.stdout.count("The CXX compiler identification is")
        if error:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(error, " ".join(result.stdout.split()))
        else:
            self.assertEqual(result.returncode, 0, result.stdout)
        return result.stdout

    def run_fixture(self):
        result = self.timed_run("build", ["cmake", "--build", str(self.build), "--target", "fixture", "--parallel", "2"])
        self.assertEqual(result.returncode, 0, result.stdout)
        return json.loads(subprocess.check_output([str(self.build / "fixture")], text=True))

    def lock(self, names):
        (self.source / "extensions.lock").write_text(json.dumps({"schema": 1, "extensions": names}))

    def test_default_lock_excluded_runtime(self):
        self.configure()
        report = self.run_fixture()
        self.assertEqual(report["selectionMode"], "discovery")
        self.assertEqual([e["name"] for e in report["builtExtensions"]], ["base", "alpha", "beta"])
        self.assertEqual(report["builtExtensions"][1]["source"], "src/models/alpha")
        self.assertFalse(report["providers"][1]["available"])
        self.assertIn("hip", report["providers"][1]["reason"])
        self.lock(["alpha", "base"])
        self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=ON")
        report = self.run_fixture()
        self.assertEqual(report["selectionMode"], "lock")
        self.assertEqual([e["name"] for e in report["excludedExtensions"]], ["beta"])
        diagnostic = subprocess.check_output([str(self.build / "fixture"), "key"], text=True)
        self.assertIn("built without extension beta", diagnostic)
        self.assertIn("-DGUFO_EXTENSIONS=beta", diagnostic)
        registry = (self.build / "extensions/fixture/extension_registry.cpp").read_text()
        self.assertNotIn("::beta_register", registry)
        self.assertNotIn("::beta_provide", registry)
        # Existing metadata changes and new/removed glob matches automatically
        # reconfigure through a normal build, without another cmake -S command.
        self.add("gamma")
        report = self.run_fixture()
        self.assertEqual([e["name"] for e in report["excludedExtensions"]], ["beta", "gamma"])
        self.assertEqual(report, self.run_fixture())

    def test_explicit_empty_selector_selects_none(self):
        # An empty GUFO_EXTENSIONS is a deliberate selection of none, distinct
        # from '*' (discovery) and from the lock-mode conflict case.
        self.configure("-DGUFO_EXTENSIONS=")
        report = self.run_fixture()
        self.assertEqual(report["selectionMode"], "explicit")
        self.assertEqual(report["builtExtensions"], [])
        self.assertEqual([e["name"] for e in report["excludedExtensions"]], ["alpha", "base", "beta"])
        self.assertEqual([e["reason"] for e in report["excludedExtensions"]],
                         ["not selected in explicit mode"] * 3)

    def test_missing_lock_is_an_error_in_every_mode(self):
        (self.source / "extensions.lock").unlink()
        self.configure(error="extension lock: missing")
        self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=ON", error="extension lock: missing")

    def test_unshipped_reporting_at_configure_time(self):
        # Unshipped means "discovered but not in extensions.lock", independently
        # of the selection mode, so an empty lock marks all three as unshipped.
        output = self.configure()
        for name in ("alpha", "base", "beta"):
            self.assertIn(f"gufo: unshipped discovered extension {name}", output)
        self.lock(["alpha", "base"])
        output = self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=ON")
        self.assertIn("gufo: unshipped discovered extension beta", output)
        self.assertNotIn("gufo: unshipped discovered extension alpha", output)

    def test_collision_names_the_first_recorded_owner(self):
        # Names are visited dependency-first over sorted names: base, alpha,
        # beta, gamma. Two unshipped extensions claim the same artifact key as
        # shipped gamma, so the diagnostic must name the first recorded holder
        # (alpha) rather than whichever was seen last.
        for name in ("alpha", "beta", "gamma"):
            if name == "gamma":
                directory = self.add("gamma")
            else:
                directory = self.source / f"src/models/{name}"
            path = directory / "extension.json"
            data = json.loads(path.read_text())
            data["providers"][0]["keys"] = ["gguf:shared"]
            path.write_text(json.dumps(data))
        self.lock(["base", "gamma"])
        self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=ON",
                       error="keys collision 'gguf:shared' (alpha, gamma)")

    def test_false_like_name_and_production_test_isolation(self):
        self.add("off")
        # Real alpha/beta/base targets coexist with the separately configured
        # Card04 fixtures even when the root includes its test target list.
        with (self.source / "CMakeLists.txt").open("a") as out:
            out.write(f'\nadd_subdirectory("{ROOT.as_posix()}/tests/extensions" isolated-tests)\n')
        self.lock(["off"])
        self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=ON")
        report = self.run_fixture()
        self.assertEqual([e["name"] for e in report["builtExtensions"]], ["off"])
        self.assertEqual([e["id"] for e in report["providers"]], ["off"])
        self.assertEqual([e["name"] for e in report["excludedExtensions"]], ["alpha", "base", "beta"])

    def test_explicit_reverse_order_builds_dependencies_first(self):
        path = self.source / "src/models/alpha/extension.cmake"
        path.write_text('if(NOT TARGET base_registration)\nmessage(FATAL_ERROR "dependency build order")\nendif()\n' + path.read_text())
        self.configure("-DGUFO_EXTENSIONS=beta;alpha;base")
        self.assertEqual([e["name"] for e in self.run_fixture()["builtExtensions"]], ["base", "alpha", "beta"])

    def test_selection_failures(self):
        self.configure("-DGUFO_EXTENSIONS=missing", error="unknown extension missing")
        self.configure("-DGUFO_EXTENSIONS=alpha", error="missing selected dependency base")
        self.configure("-DGUFO_EXTENSIONS=alpha;alpha", error="duplicate names")
        # A stray separator is a malformed selector, not an unknown name.
        self.configure("-DGUFO_EXTENSIONS=alpha;;beta", error="empty entry")
        self.configure("-DGUFO_EXTENSIONS=", "-DGUFO_EXTENSIONS_FROM_LOCK=ON", error="conflicts")
        self.configure("-DGUFO_EXTENSIONS=*", "-DGUFO_EXTENSIONS_FROM_LOCK=OFF")
        self.lock(["alpha"])
        self.configure(error="missing dependency base")
        self.lock(["unknown"])
        self.configure(error="unknown extension unknown")
        for lock, error in [({"schema": 2, "extensions": []}, "unsupported schema"),
                            ({"schema": 1, "extensions": ["alpha", "alpha"]}, "duplicate value"),
                            ({"schema": 1, "extensions": [], "extra": True}, "only schema"),
                            ({"schema": 1, "extensions": "alpha"}, "must be ARRAY")]:
            (self.source / "extensions.lock").write_text(json.dumps(lock))
            self.configure(error=error)

    def test_unselected_api_and_dependency(self):
        path = self.source / "src/models/beta/extension.json"
        data = json.loads(path.read_text())
        data.update(api_version=">= 1.9.7", depends=["uninstalled"])
        path.write_text(json.dumps(data))
        self.lock(["alpha", "base"])
        self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=ON")
        self.assertEqual([e["name"] for e in self.run_fixture()["excludedExtensions"]], ["beta"])
        self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=OFF", error="incompatible API")

    def test_shipped_unshipped_collisions(self):
        path = self.source / "src/models/beta/extension.json"
        original = json.loads(path.read_text())
        self.lock(["alpha", "base"])
        for field in ("keys", "model_ids"):
            data = copy.deepcopy(original)
            data["providers"][0][field] = ["gguf:alpha" if field == "keys" else "alpha-model"]
            path.write_text(json.dumps(data))
            self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=ON", error=f"{field} collision")

    def test_shipped_unshipped_options_share_one_type(self):
        path = self.source / "src/models/beta/extension.json"
        data = json.loads(path.read_text())
        self.lock(["alpha", "base"])
        data["options"][0]["name"] = "--alpha-path"
        path.write_text(json.dumps(data))
        self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=ON")
        data["options"][0]["type"] = "string"
        path.write_text(json.dumps(data))
        self.configure("-DGUFO_EXTENSIONS_FROM_LOCK=ON", error="conflicting option types")

    # The build passes its pkg-config, which Windows finds in vcpkg's tools.
    @unittest.skipUnless(PKG_CONFIG, "needs pkg-config")
    def test_selected_extension_packages(self):
        # Only a selected extension requires its manifest's pkg-config modules,
        # which it then links as PkgConfig::<module>.
        flag = f"-DPKG_CONFIG_EXECUTABLE={PKG_CONFIG}"
        pkgconfig = self.source / "pkgconfig"
        pkgconfig.mkdir()
        (pkgconfig / "gufo-fixture-pkg.pc").write_text(
            "Name: gufo-fixture-pkg\nDescription: fixture\nVersion: 1.0\nCflags: -DGUFO_FIXTURE_PKG=1\n")
        self.env["PKG_CONFIG_PATH"] = str(pkgconfig)
        for name, module in (("alpha", "gufo-fixture-pkg"), ("beta", "gufo-missing-pkg")):
            path = self.source / f"src/models/{name}/extension.json"
            manifest = json.loads(path.read_text())
            manifest["packages"] = [{"pkg_config": module}]
            path.write_text(json.dumps(manifest))
        alpha = self.source / "src/models/alpha/extension.cmake"
        alpha.write_text(alpha.read_text().replace(
            "LINK_LIBRARIES gufo_ext_runtime)\n",
            "LINK_LIBRARIES gufo_ext_runtime PkgConfig::gufo-fixture-pkg)\n", 1)
            # Results pkg_check_modules does not cache reach the extension too.
            + 'if(NOT DEFINED gufo-fixture-pkg_LINK_LIBRARIES)\n'
              '  message(FATAL_ERROR "gufo-fixture-pkg_LINK_LIBRARIES is not visible")\n'
              'endif()\n')
        (self.source / "src/models/alpha/registration.cpp").write_text(
            '#include "gufo/ext/registry.hpp"\n'
            "static_assert(GUFO_FIXTURE_PKG == 1);\n"
            "void alpha_register(gufo::ext::Registry&) {}\n")
        self.configure(flag, error="extension beta requires pkg-config module gufo-missing-pkg")
        self.configure(flag, "-DGUFO_EXTENSIONS=alpha;base")
        self.assertEqual([e["name"] for e in self.run_fixture()["builtExtensions"]], ["base", "alpha"])
        # An extension cannot link a module only another extension declares.
        beta_cmake = self.source / "src/models/beta/extension.cmake"
        beta_cmake.write_text(beta_cmake.read_text().replace(
            "NAME beta_registration SOURCES registration.cpp LINK_LIBRARIES gufo_ext_runtime)",
            "NAME beta_registration SOURCES registration.cpp LINK_LIBRARIES gufo_ext_runtime PkgConfig::gufo-fixture-pkg)"))
        beta = self.source / "src/models/beta/extension.json"
        manifest = json.loads(beta.read_text())
        manifest["packages"] = []
        beta.write_text(json.dumps(manifest))
        self.configure(flag, "-DGUFO_EXTENSIONS=alpha;base;beta",
                       error="links PkgConfig::gufo-fixture-pkg, which extension beta does not declare")
        # Two selected extensions may declare one module; it is checked once.
        manifest["packages"] = [{"pkg_config": "gufo-fixture-pkg"}]
        beta.write_text(json.dumps(manifest))
        self.configure(flag, "-DGUFO_EXTENSIONS=alpha;base;beta")

    def test_disabled_target_dependency(self):
        path = self.source / "src/models/alpha/extension.cmake"
        path.write_text(path.read_text().replace("LINK_LIBRARIES gufo_ext_runtime)",
                                                 "LINK_LIBRARIES gufo_ext_runtime beta_provider)"))
        self.configure(error="requires unavailable dependency beta_provider")

    def test_missing_build_manifest(self):
        (self.source / "src/models/beta/extension.cmake").unlink()
        self.configure()
        report = self.run_fixture()
        self.assertEqual([e["name"] for e in report["builtExtensions"]], ["base", "alpha"])
        self.assertEqual([e["name"] for e in report["excludedExtensions"]], ["beta"])
        self.assertEqual(report["excludedExtensions"][0]["reason"], "metadata only")
        self.configure("-DGUFO_EXTENSIONS=beta", error="missing")
        self.configure("-DGUFO_EXTENSIONS=alpha;base")

    def test_platform_selection(self):
        path = self.source / "src/models/beta/extension.json"
        host = "windows" if os.name == "nt" else "linux"
        data = json.loads(path.read_text()); data["platforms"] = ["linux" if host == "windows" else "windows"]
        path.write_text(json.dumps(data))
        self.configure()
        self.assertIn(f"unsupported platform {host}", self.run_fixture()["excludedExtensions"][0]["reason"])
        self.configure("-DGUFO_EXTENSIONS=beta", error=f"unavailable on {host}")
        self.lock(["beta"])
        self.configure("-DGUFO_EXTENSIONS=*", "-DGUFO_EXTENSIONS_FROM_LOCK=ON", error=f"unavailable on {host}")

    def test_external_extension_discovery(self):
        external_dir = Path(self.temporary.name) / "external_model"
        external_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": 1,
            "name": "external_model",
            "version": "1.0.0",
            "api_version": ">= 0.3.0",
            "entry": "external_model_register",
            "registration_target": "gufo_external_model",
            "depends": [],
            "platforms": ["linux", "windows"],
            "providers": [
                {
                    "id": "external-provider",
                    "capability": "embeddings",
                    "keys": ["safetensors:external"],
                    "model_ids": ["external-model"],
                    "target": "gufo_external_model",
                    "entry": "external_model_provider_register",
                }
            ],
            "options": [],
            "targets": {"gufo_external_model": {"requires": []}},
        }
        (external_dir / "extension.json").write_text(json.dumps(manifest))
        (external_dir / "src").mkdir(exist_ok=True)
        (external_dir / "src/external.cpp").write_text("""#include "gufo/ext/registry.hpp"
void external_model_provider_register(gufo::ext::Registry&) {}
void external_model_register(gufo::ext::Registry&) {}
""")
        (external_dir / "extension.cmake").write_text("""gufo_extension_target(
  NAME gufo_external_model
  SOURCES src/external.cpp
  LINK_LIBRARIES gufo_ext_runtime
)
""")
        self.configure(f"-DGUFO_EXTENSION_DIRS={external_dir.as_posix()}")
        report = self.run_fixture()
        self.assertIn("external_model", [e["name"] for e in report["builtExtensions"]])

    def external(self, name):
        directory = Path(self.temporary.name) / name
        (directory / "src").mkdir(parents=True)
        manifest = {
            "schema": 1, "name": name, "version": "1.0.0", "api_version": ">= 0.3.0",
            "entry": f"{name}_register", "registration_target": f"gufo_{name}",
            "depends": [], "platforms": ["linux", "windows"], "options": [],
            "providers": [{"id": f"{name}-provider", "capability": "embeddings",
                           "keys": [f"safetensors:{name}"], "model_ids": [f"{name}-model"],
                           "target": f"gufo_{name}", "entry": f"{name}_provider_register"}],
            "targets": {f"gufo_{name}": {"requires": []}},
        }
        (directory / "extension.json").write_text(json.dumps(manifest))
        (directory / "src/external.cpp").write_text(f"""#include "gufo/ext/registry.hpp"
void {name}_provider_register(gufo::ext::Registry&) {{}}
void {name}_register(gufo::ext::Registry&) {{}}
""")
        (directory / "extension.cmake").write_text(
            f"gufo_extension_target(NAME gufo_{name} SOURCES src/external.cpp LINK_LIBRARIES gufo_ext_runtime)\n")
        return directory

    def git(self, directory, *arguments):
        return subprocess.check_output(
            ["git", "-C", str(directory), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
             "-c", "commit.gpgsign=false", *arguments], text=True, env=self.env).strip()

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_external_extension_git_revision(self):
        tracked = self.external("tracked_ext")
        self.git(tracked, "init", "--quiet")
        self.git(tracked, "add", ".")
        self.git(tracked, "commit", "--quiet", "-m", "first")
        self.configure(f"-DGUFO_EXTENSION_DIRS={tracked.as_posix()}")

        def built():
            return {e["name"]: e for e in self.run_fixture()["builtExtensions"]}
        report = built()
        self.assertEqual(report["tracked_ext"]["revision"], self.git(tracked, "rev-parse", "HEAD"))
        self.assertIs(report["tracked_ext"]["dirty"], False)
        # In-tree extensions share the revision of the tree they live in.
        self.assertNotIn("revision", report["alpha"])
        self.assertNotIn("dirty", report["alpha"])
        # A new commit reaches the next build without another cmake -S command.
        (tracked / "src/external.cpp").write_text((tracked / "src/external.cpp").read_text() + "// second\n")
        self.git(tracked, "commit", "--quiet", "-am", "second")
        report = built()
        self.assertEqual(report["tracked_ext"]["revision"], self.git(tracked, "rev-parse", "HEAD"))
        self.assertIs(report["tracked_ext"]["dirty"], False)
        # So does staging a change, and so does an untracked file once
        # configure runs again.
        (tracked / "src/external.cpp").write_text((tracked / "src/external.cpp").read_text() + "// third\n")
        self.git(tracked, "add", "src/external.cpp")
        report = built()
        self.assertEqual(report["tracked_ext"]["revision"], self.git(tracked, "rev-parse", "HEAD"))
        self.assertIs(report["tracked_ext"]["dirty"], True)
        self.git(tracked, "commit", "--quiet", "-m", "third")
        self.assertIs(built()["tracked_ext"]["dirty"], False)
        (tracked / "untracked.txt").write_text("new")
        self.configure()
        self.assertIs(built()["tracked_ext"]["dirty"], True)

    def test_external_extension_declared_revision(self):
        # A directory without Git metadata, such as a Nix store path, reports
        # the revision the build declares for it, or "unknown".
        first = self.external("plain_ext")
        second = self.external("other_ext")
        directories = f"-DGUFO_EXTENSION_DIRS={first.as_posix()};{second.as_posix()}"
        self.configure(directories)

        def built():
            return {e["name"]: e for e in self.run_fixture()["builtExtensions"]}
        report = built()
        self.assertEqual((report["plain_ext"]["revision"], report["plain_ext"]["dirty"]), ("unknown", False))
        self.configure(directories, "-DGUFO_EXTENSION_DIR_REVISIONS=0123abc-dirty;sha256-AbC+/=")
        report = built()
        self.assertEqual((report["plain_ext"]["revision"], report["plain_ext"]["dirty"]), ("0123abc", True))
        self.assertEqual((report["other_ext"]["revision"], report["other_ext"]["dirty"]), ("sha256-AbC+/=", False))
        self.configure(directories, "-DGUFO_EXTENSION_DIR_REVISIONS=0123abc;unknown")
        self.assertEqual(built()["other_ext"]["revision"], "unknown")
        self.configure(directories, "-DGUFO_EXTENSION_DIR_REVISIONS=0123abc",
                       error="needs one entry per GUFO_EXTENSION_DIRS entry (2), got 1")
        # A declared revision is free text, such as a tag name.
        self.configure(directories, '-DGUFO_EXTENSION_DIR_REVISIONS=v1.0@a"b\\c;unknown')
        self.assertEqual(built()["plain_ext"]["revision"], 'v1.0@a"b\\c')

    def fresh(self):
        """A new fixture tree within one case, keeping the case's timings."""
        timings, calls, compiler_checks = self.timings, self.calls, self.compiler_checks
        self.setUp()
        self.timings, self.calls, self.compiler_checks = timings, calls, compiler_checks

    EXPORT_BASE = "gufo_extension_export(TARGET base_registration NAME base)\n"

    def dependent(self, depends=("base",), link="gufo::base", base_extra=EXPORT_BASE,
                  aext_extra="", aext_targets=None, name="aext"):
        """External `name`, sorted before base, links what base exports."""
        base = self.source / "src/families/test/base"
        (base / "base.hpp").write_text("int base_value();\n")
        with (base / "extension.cmake").open("a") as out:
            # The header lives under src/: an external target may see it only
            # through the audited in-tree export.
            out.write("target_include_directories(base_registration PUBLIC ${GUFO_EXTENSION_BUILD_ROOT})\n"
                      + base_extra)
        directory = self.external(name)
        path = directory / "extension.json"
        manifest = dict(json.loads(path.read_text()), depends=list(depends))
        manifest["targets"].update(aext_targets or {})
        path.write_text(json.dumps(manifest))
        (directory / "src/external.cpp").write_text(f"""#include "gufo/ext/registry.hpp"
#include "base.hpp"
void {name}_provider_register(gufo::ext::Registry&) {{ (void)base_value(); }}
void {name}_register(gufo::ext::Registry&) {{}}
""")
        guard = ('if(NOT TARGET base_registration)\nmessage(FATAL_ERROR "dependency build order")\nendif()\n'
                 if "base" in depends else "")
        (directory / "extension.cmake").write_text(
            guard + f"gufo_extension_target(NAME gufo_{name} SOURCES src/external.cpp "
            f"LINK_LIBRARIES gufo_ext_runtime {link})\n" + aext_extra)
        return directory

    def test_external_dependency_links_export(self):
        # Locked and discovered external extensions build after their in-tree
        # dependency and link its gufo:: export, headers included.
        # A Gufo link contract may share a dependency's gufo:: namespace, as
        # gufo::qwen_family shares the qwen extension's.
        cmake = self.source / "CMakeLists.txt"
        cmake.write_text(cmake.read_text().replace(
            "gufo_build_discovered_extensions()",
            "add_library(base_contract INTERFACE)\nadd_library(gufo::base_contract ALIAS base_contract)\n"
            "gufo_build_discovered_extensions()"))
        directories = f"-DGUFO_EXTENSION_DIRS={self.dependent(link='gufo::base gufo::base_contract').as_posix()}"
        self.lock(["aext", "base"])
        output = self.configure(directories, "-DGUFO_EXTENSIONS_FROM_LOCK=ON")
        self.assertIn("mode=lock; included=[base;aext]", output)
        self.assertEqual([e["name"] for e in self.run_fixture()["builtExtensions"]], ["base", "aext"])
        output = self.configure(directories, "-DGUFO_EXTENSIONS_FROM_LOCK=OFF")
        self.assertIn("mode=discovery; included=[base;aext;alpha;beta]", output)
        self.lock(["aext"])
        self.configure(directories, "-DGUFO_EXTENSIONS_FROM_LOCK=ON",
                       error="extension lock: missing dependency base required by aext")

    def test_dependency_link_failures(self):
        for depends, link, error in [
                ((), "gufo::base", 'exported by extension base; add "base" to depends'),
                ((), "base_registration", 'base_registration, a target of extension base; add "base" to depends'),
                (("base",), "gufo::base_hip", "gufo::base_hip, which extension base does not export"),
                (("absent",), "gufo::base", "missing dependency absent required by aext; no extension"),
        ]:
            with self.subTest(depends=depends, link=link):
                self.fresh()
                self.configure(f"-DGUFO_EXTENSION_DIRS={self.dependent(depends, link).as_posix()}", error=error)
        # The cycle is named in full, from where the visit entered it.
        self.fresh()
        path = self.source / "src/families/test/base/extension.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), depends=["alpha"])))
        self.configure(error="cyclic dependency alpha -> base -> alpha")

    def edit_manifest(self, path, **fields):
        data = json.loads(path.read_text())
        data.update(fields)
        path.write_text(json.dumps(data))

    def test_dependency_isolation_failures(self):
        base = self.source / "src/families/test/base"
        hip_target = {"base_registration": {"requires": []}, "base_hip": {"requires": ["hip"]}}
        helper = ("add_library(aext_helper STATIC ${GUFO_EXTENSION_BUILD_ROOT}/src/external.cpp)\n"
                  "target_link_libraries(aext_helper PRIVATE gufo_aext)\n")
        cases = [
            # A transitive INTERFACE hop from a helper target, without depends.
            ("transitive", dict(depends=(), link="",
                                aext_extra="target_link_libraries(gufo_aext INTERFACE base_registration)\n" + helper),
             None, 'base_registration, a target of extension base; add "base" to depends'),
            ("genex", dict(depends=(), link="",
                           aext_extra="target_link_libraries(gufo_aext PRIVATE $<BUILD_INTERFACE:base_registration>)\n"),
             None, 'base_registration, a target of extension base; add "base" to depends'),
            # Only an extension's own, discovery-run extension.cmake exports it,
            # whatever its variables say.
            ("stolen", dict(base_extra="", link="", aext_extra=(
                "unset(GUFO_EXTENSION_BUILD_ROOT)\ngufo_extension_export(TARGET base_registration NAME base_stolen)\n")),
             None, "base_registration belongs to extension base; only its extension.cmake can export it, not aext's"),
            ("test target", dict(link="", aext_targets={"gufo_aext_test": {"requires": [], "role": "test"}},
                                 aext_extra="gufo_extension_target(NAME gufo_aext_test SOURCES src/external.cpp)\n"
                                            "gufo_extension_export(TARGET gufo_aext_test NAME aext_test)\n"),
             None, "gufo_aext_test is a test target"),
            ("duplicate", dict(base_extra=self.EXPORT_BASE * 2), None, "duplicate export gufo::base"),
            # base may not take a name in the namespace of base_more.
            ("squat", dict(link="", base_extra="gufo_extension_export(TARGET base_registration NAME base_more_x)\n"),
             lambda: self.add("base_more", family=True), "NAME base_more_x is in the namespace of extension base_more, not base"),
            ("prefix", dict(link="", base_extra="gufo_extension_export(TARGET base_registration NAME other)\n"),
             None, "NAME other must be base or start with base_"),
            # An export disabled by its requires reaches the unavailable path.
            ("disabled", dict(link="gufo::base_hip", base_extra=(
                "gufo_extension_target(NAME base_hip SOURCES registration.cpp LINK_LIBRARIES gufo_ext_runtime)\n"
                "gufo_extension_export(TARGET base_hip NAME base_hip)\n")),
             lambda: self.edit_manifest(base / "extension.json", targets=hip_target),
             "requires unavailable dependency gufo::base_hip"),
            # A dependency's target that is not an export gets no audit.
            ("unexported", dict(base_extra="", link="base_registration"), None, "include allowlist"),
        ]
        for label, arguments, setup, error in cases:
            with self.subTest(label):
                self.fresh()
                base = self.source / "src/families/test/base"
                if setup:
                    setup()
                directory = self.dependent(**arguments)
                self.configure(f"-DGUFO_EXTENSION_DIRS={directory.as_posix()}", error=error)

    def test_module_dependency_rules(self):
        # A module may depend on an in-tree extension built into the host and
        # links its export compile-only; the SDK records the host extensions
        # and the build identity pins the exporter.
        cmake = self.source / "CMakeLists.txt"
        cmake.write_text(cmake.read_text().replace(
            "gufo_target_extensions(fixture EXTENSIONS ${selected})",
            "list(REMOVE_ITEM selected ${GUFO_EXTENSION_MODULES})\n"
            "gufo_target_extensions(fixture EXTENSIONS ${selected})\n"
            "set(GUFO_EXTENSION_MODULE_HOST fixture)\n"
            # The build identity digests Gufo's own surface headers.
            f"set(PROJECT_SOURCE_DIR \"{ROOT.as_posix()}\")\n"
            "gufo_extension_modules(EXTENSIONS ${GUFO_EXTENSION_MODULES})\n"
            "set(PROJECT_SOURCE_DIR \"${discovery_root}\")\n"
            "if(TARGET gufo_aext)\n"
            "  get_target_property(links gufo_aext LINK_LIBRARIES)\n"
            "  message(STATUS \"aext links: ${links}\")\n"
            "endif()\n"
            f"include(\"{ROOT.as_posix()}/cmake/GufoExtensionHost.cmake\")\n"
            "_gufo_host_export_libraries(kept)\n"
            "message(STATUS \"host keeps: ${kept}\")\n"
            "_gufo_host_extensions_record(record)\n"
            "file(WRITE \"${CMAKE_BINARY_DIR}/host-extensions.cmake\" \"${record}\")\n"))
        directory = f"-DGUFO_EXTENSION_DIRS={self.dependent().as_posix()}"
        if os.name == "nt":
            self.configure(directory, "-DGUFO_EXTENSION_MODULES=aext",
                           error="which loadable extension modules do not support on Windows yet")
            return
        output = self.configure(directory, "-DGUFO_EXTENSION_MODULES=aext")
        # The module links the stand-in the SDK would give it, not base's library.
        self.assertIn("aext links: $<COMPILE_ONLY:gufo_ext_runtime>;gufo_module_export_aext_base", output)
        self.assertIn("host keeps: base_registration", output)
        record = (self.build / "host-extensions.cmake").read_text()
        self.assertIn("gufo_host_extension(NAME base IDENTITY \"1.2.3:", record)
        self.assertIn("gufo_host_export(NAME base EXTENSION base COMPILE_FEATURES [==[cxx_std_20]==])", record)
        self.assertNotIn("NAME aext", record)
        # Only the dependent module's identity covers base; the host's does not.
        module_id = (self.build / "extension-modules/gufo-ext-aext-build-id.txt").read_text()
        self.assertRegex(module_id, r"host_extension=base:1\.2\.3:[0-9a-f]{64}")
        self.assertNotIn("host_extension", (self.build / "extension-build-id.txt").read_text())
        # The dependency must stay in the host, and only exports cross.
        self.configure(directory, "-DGUFO_EXTENSION_MODULES=aext;base",
                       error="links gufo::base of extension base, which this gufo does not build in")
        for label, extra, error in [
                ("by name", None, "a module links only its gufo:: exports"),
                # Usage requirements a module could not reproduce fail closed.
                ("genex", "target_compile_definitions(base_registration INTERFACE $<$<CONFIG:Debug>:BASE_DEBUG>)\n",
                 "a generator expression a loadable module could not reproduce"),
                ("sources", "target_sources(base_registration INTERFACE ${GUFO_EXTENSION_BUILD_ROOT}/registration.cpp)\n",
                 "sets INTERFACE_SOURCES, which loadable modules cannot reproduce"),
                # The host keeps only gufo_* libraries behind an export.
                ("helper", "add_library(helper STATIC ${GUFO_EXTENSION_BUILD_ROOT}/registration.cpp)\n"
                           "target_link_libraries(base_registration PRIVATE helper)\n",
                 "gufo::base links helper, a STATIC_LIBRARY outside Gufo's gufo_* and manifest libraries"),
        ]:
            with self.subTest(label):
                self.fresh()
                cmake = self.source / "CMakeLists.txt"
                cmake.write_text(cmake.read_text().replace(
                    "gufo_target_extensions(fixture EXTENSIONS ${selected})",
                    "list(REMOVE_ITEM selected ${GUFO_EXTENSION_MODULES})\n"
                    "gufo_target_extensions(fixture EXTENSIONS ${selected})\n"
                    f"include(\"{ROOT.as_posix()}/cmake/GufoExtensionHost.cmake\")\n"
                    "_gufo_host_export_libraries(kept)\n"))
                if extra is None:
                    aext = self.dependent(link="base_registration")
                else:
                    aext = self.dependent(base_extra=self.EXPORT_BASE + extra)
                self.configure(f"-DGUFO_EXTENSION_DIRS={aext.as_posix()}",
                               "-DGUFO_EXTENSION_MODULES=aext", error=error)

    def test_external_export_is_checked(self):
        # One external extension's export is checked like any external target.
        bext = self.external("bext")
        with (bext / "extension.cmake").open("a") as out:
            out.write("gufo_extension_export(TARGET gufo_bext NAME bext)\n")
        aext = self.dependent(depends=("bext",), link="gufo::bext", base_extra="")
        directories = f"-DGUFO_EXTENSION_DIRS={aext.as_posix()};{bext.as_posix()}"
        (aext / "src/external.cpp").write_text("""#include "gufo/ext/registry.hpp"
void aext_provider_register(gufo::ext::Registry&) {}
void aext_register(gufo::ext::Registry&) {}
""")
        self.assertIn("included=[bext;aext;base;alpha;beta]", self.configure(directories))
        with (bext / "extension.cmake").open("a") as out:
            out.write(f"target_include_directories(gufo_bext INTERFACE {(self.source / 'src/families/test/base').as_posix()})\n")
        self.configure(directories, error="violates include allowlist")

    def vendoring(self, name, value="7"):
        """External `name` vendoring the CMake project vlib and linking it."""
        directory = self.external(name)
        vlib = directory / "third_party/vlib"
        vlib.mkdir(parents=True)
        # The project's own target names and an option, as ggml's.
        (vlib / "CMakeLists.txt").write_text(
            "add_library(vlib STATIC vlib.cpp)\nadd_library(vlib::vlib ALIAS vlib)\n"
            "target_compile_definitions(vlib PRIVATE VLIB_VALUE=${VLIB_VALUE})\n")
        (vlib / "vlib.cpp").write_text("int vlib_value() { return VLIB_VALUE; }\n")
        (directory / "src/external.cpp").write_text(f"""#include "gufo/ext/registry.hpp"
int vlib_value();
void {name}_provider_register(gufo::ext::Registry&) {{ (void)vlib_value(); }}
void {name}_register(gufo::ext::Registry&) {{}}
""")
        (directory / "extension.cmake").write_text(
            f"set(VLIB_VALUE {value})\n"
            "gufo_extension_vendor(NAME vlib SOURCE_DIR third_party/vlib)\n"
            f"gufo_extension_target(NAME gufo_{name} SOURCES src/external.cpp "
            "LINK_LIBRARIES gufo_ext_runtime vlib::vlib)\n")
        return directory

    def test_external_vendored_project(self):
        # Extensions vendoring identical copies of one project share it in
        # one configure. A different copy fails, naming what differs, and so
        # does a link to the copy from an extension that doesn't vendor it.
        aext, bext = self.vendoring("aext"), self.vendoring("bext")
        output = self.configure(f"-DGUFO_EXTENSION_DIRS={aext.as_posix()};{bext.as_posix()}")
        self.assertNotIn("CMP0218", output)
        built = [e["name"] for e in self.run_fixture()["builtExtensions"]]
        self.assertIn("aext", built)
        self.assertIn("bext", built)
        cext = self.vendoring("cext", value="8")
        self.configure(f"-DGUFO_EXTENSION_DIRS={aext.as_posix()};{cext.as_posix()}",
                       error="extensions aext and cext vendor different copies of vlib "
                             "(they differ in variable VLIB_VALUE)")
        dext = self.vendoring("dext")
        with (dext / "third_party/vlib/vlib.cpp").open("a") as out:
            out.write("// patched\n")
        self.configure(f"-DGUFO_EXTENSION_DIRS={aext.as_posix()};{dext.as_posix()}",
                       error="extensions aext and dext vendor different copies of vlib (they differ in sources)")
        eext = self.external("eext")
        (eext / "extension.cmake").write_text(
            "gufo_extension_target(NAME gufo_eext SOURCES src/external.cpp LINK_LIBRARIES gufo_ext_runtime vlib)\n")
        self.configure(f"-DGUFO_EXTENSION_DIRS={aext.as_posix()};{eext.as_posix()}",
                       error="extension target gufo_eext links vlib, which aext vendored as vlib")

    def test_external_extension_allowlist_violation(self):
        external_dir = Path(self.temporary.name) / "bad_ext"
        external_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": 1,
            "name": "bad_ext",
            "version": "1.0.0",
            "api_version": ">= 0.3.0",
            "entry": "bad_ext_register",
            "registration_target": "gufo_bad_ext",
            "depends": [],
            "platforms": ["linux", "windows"],
            "providers": [
                {
                    "id": "bad-provider",
                    "capability": "embeddings",
                    "keys": ["safetensors:bad"],
                    "model_ids": ["bad-model"],
                    "target": "gufo_bad_ext",
                    "entry": "bad_ext_provider_register",
                }
            ],
            "options": [],
            "targets": {"gufo_bad_ext": {"requires": []}},
        }
        (external_dir / "extension.json").write_text(json.dumps(manifest))
        (external_dir / "bad.cpp").write_text("""extern "C" {
void bad_ext_provider_register(void*) {}
void bad_ext_register(void*) {}
}
""")
        (external_dir / "extension.cmake").write_text("""gufo_extension_target(
  NAME gufo_bad_ext
  SOURCES bad.cpp
  LINK_LIBRARIES gufo_core
)
""")
        self.configure(f"-DGUFO_EXTENSION_DIRS={external_dir.as_posix()}", error="links prohibited target 'gufo_core'")

        (external_dir / "extension.cmake").write_text("""gufo_extension_target(
  NAME gufo_bad_ext
  SOURCES bad.cpp
  LINK_LIBRARIES gufo_ext_runtime
)
target_include_directories(gufo_bad_ext PRIVATE "${PROJECT_SOURCE_DIR}/src")
""")
        self.configure(f"-DGUFO_EXTENSION_DIRS={external_dir.as_posix()}", error="violates include allowlist")

        (external_dir / "extension.cmake").write_text("""gufo_extension_target(
  NAME gufo_bad_ext
  SOURCES bad.cpp
  LINK_LIBRARIES gufo_ext_runtime
)
target_link_libraries(gufo_bad_ext PRIVATE gufo_core)
""")
        self.configure(f"-DGUFO_EXTENSION_DIRS={external_dir.as_posix()}", error="violates allowlist: links prohibited target 'gufo_core'")

        (external_dir / "extension.cmake").write_text("""gufo_extension_target(
  NAME gufo_bad_ext
  SOURCES bad.cpp
  LINK_LIBRARIES gufo_ext_runtime
)
target_compile_options(gufo_bad_ext PRIVATE "-I${PROJECT_SOURCE_DIR}/src/runtime")
""")
        self.configure(f"-DGUFO_EXTENSION_DIRS={external_dir.as_posix()}", error="violates include allowlist")

        (external_dir / "extension.cmake").write_text("""gufo_extension_target(
  NAME gufo_bad_ext
  SOURCES bad.cpp
  LINK_LIBRARIES gufo_ext_runtime
)
add_library(intermediate STATIC bad.cpp)
target_link_libraries(intermediate PUBLIC gufo_core)
target_link_libraries(gufo_bad_ext PRIVATE intermediate)
""")
        self.configure(f"-DGUFO_EXTENSION_DIRS={external_dir.as_posix()}", error="violates allowlist: links prohibited target 'gufo_core'")

    def template(self):
        external = self.source / "external template"
        shutil.copytree(ROOT / "examples/extension_template", external)
        # Nix store fixtures are read-only; the tests mutate their local copy.
        for path in [external, *external.rglob("*")]:
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
        return external

    def test_external_public_link_targets(self):
        external_dir = Path(self.temporary.name) / "linked_ext"
        external_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": 1, "name": "linked_ext", "version": "1.0.0", "api_version": ">= 0.3.0",
            "entry": "linked_ext_register", "registration_target": "gufo_linked_ext",
            "depends": [], "platforms": ["linux", "windows"], "options": [],
            "providers": [{"id": "linked-provider", "capability": "embeddings",
                           "keys": ["safetensors:linked"], "model_ids": ["linked-model"],
                           "target": "gufo_linked_ext", "entry": "linked_ext_provider_register"}],
            "targets": {"gufo_linked_ext": {"requires": []}},
        }
        (external_dir / "extension.json").write_text(json.dumps(manifest))
        (external_dir / "linked.cpp").write_text("""extern "C" {
void linked_ext_provider_register(void*) {}
void linked_ext_register(void*) {}
}
""")
        (external_dir / "extension.cmake").write_text("""gufo_extension_target(
  NAME gufo_linked_ext
  SOURCES linked.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core gufo_ext_cache
)
""")
        cmake = self.source / "CMakeLists.txt"
        cmake.write_text(cmake.read_text().replace("gufo_build_discovered_extensions()", """add_library(gufo_core INTERFACE)
add_library(gufo_cache INTERFACE)
add_library(gufo_ext_core INTERFACE)
target_link_libraries(gufo_ext_core INTERFACE $<LINK_ONLY:gufo_core>)
add_library(gufo_ext_cache INTERFACE)
target_link_libraries(gufo_ext_cache INTERFACE $<LINK_ONLY:gufo_cache>)
gufo_build_discovered_extensions()"""))
        self.configure(f"-DGUFO_EXTENSION_DIRS={external_dir.as_posix()}")

    def test_external_template_installs_license(self):
        external = self.template()
        self.configure(f"-DGUFO_EXTENSION_DIRS={external}")
        self.run_fixture()
        prefix = self.source / "installed"
        result = subprocess.run(["cmake", "--install", str(self.build), "--prefix", str(prefix)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        notice = prefix / "share/licenses/gufo/extensions/template_model/LICENSE"
        self.assertEqual(notice.read_bytes(), (external / "LICENSE").read_bytes())

    def test_external_template_public_headers(self):
        external = self.template()
        # Exercise forwarding headers with the root include absent.
        source = external / "src/template_model.cpp"
        source.write_text('#include <gufo/ext/cache.hpp>\n'
                          '#include <gufo/ext/json.hpp>\n'
                          '#include <gufo/ext/platform/fs.hpp>\n' + source.read_text())
        with (external / "extension.cmake").open("a") as out:
            out.write('\ntarget_compile_options(gufo_template_model PRIVATE "$<$<CONFIG:Debug>:-Wall>" '
                      # Several options in one expression, as Gufo's own size flags use.
                      '"$<$<COMPILE_LANGUAGE:CXX>:-DTEMPLATE_A=1;-DTEMPLATE_B=1>")\n'
                      'target_include_directories(gufo_template_model PRIVATE '
                      '"$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>" '
                      '"$<INSTALL_INTERFACE:${PROJECT_SOURCE_DIR}/src>")\n')
        self.configure(f"-DGUFO_EXTENSION_DIRS={external}", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
        self.run_fixture()
        commands = json.loads((self.build / "compile_commands.json").read_text())
        # CMake uses forward slashes even when Python spells Windows paths with
        # backslashes. Resolve relative database paths against their build dir.
        command = next(c["command"] for c in commands
                       if (Path(c["directory"]) / c["file"]).resolve() == source.resolve())
        self.assertNotIn(f'-I{ROOT} ', command)
        self.assertNotIn(f'-I{self.source} ', command)
        # A private header outside the API SURFACE must fail to compile.
        source.write_text('#include "src/runtime/logging/trace.hpp"\n' + source.read_text())
        result = subprocess.run(["cmake", "--build", str(self.build), "--target", "gufo_template_model"],
                                env=self.env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("src/runtime/logging/trace.hpp", result.stdout)

    def test_external_settings_validation(self):
        external = self.template()
        manifest = external / "extension.cmake"
        original = manifest.read_text()
        target = "gufo_template_model"
        cases = [
            (f'target_link_libraries({target} PRIVATE "$<LINK_ONLY:gufo_core>")', "links prohibited target"),
            (f'target_link_libraries({target} PRIVATE "$<BUILD_INTERFACE:$<LINK_ONLY:gufo_core>>")', "links prohibited target"),
            (f'target_link_libraries({target} PRIVATE "$<$<CONFIG:Release>:gufo_core>")', "links prohibited target"),
            (f'target_link_libraries({target} PRIVATE "$<TARGET_NAME_IF_EXISTS:gufo_core>")', "unvalidated generator expression"),
            (f'target_include_directories({target} PRIVATE "$<BUILD_INTERFACE:${{PROJECT_SOURCE_DIR}}/src>")', "violates include allowlist"),
            (f'target_include_directories({target} PRIVATE "$<$<CONFIG:Debug>:${{PROJECT_SOURCE_DIR}}>")', "violates include allowlist"),
            (rf'target_compile_options({target} PRIVATE "SHELL:-isystem \"${{PROJECT_SOURCE_DIR}}/src\"")', "violates include allowlist"),
            (f'target_compile_options({target} PRIVATE -I "${{PROJECT_SOURCE_DIR}}/src")', "violates include allowlist"),
            (f'target_compile_options({target} PRIVATE "/external:I${{PROJECT_SOURCE_DIR}}/src")', "violates include allowlist"),
            (f'target_compile_options({target} PRIVATE "/clang:-I${{PROJECT_SOURCE_DIR}}/src")', "violates include allowlist"),
            (f'target_compile_options({target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-I${{PROJECT_SOURCE_DIR}}/src>")', "violates include allowlist"),
            (f'target_compile_options({target} PRIVATE "$<$<CONFIG:Debug>:-Wall;-Wextra")', "unvalidated generator expression"),
            (r'set(CMAKE_CXX_FLAGS "-I\"${PROJECT_SOURCE_DIR}/src\"")', "violates include allowlist"),
            (r'set(CMAKE_CXX_FLAGS_RELEASE "-isystem \"${PROJECT_SOURCE_DIR}/src\"")', "violates include allowlist"),
            ('set(CMAKE_HIP_FLAGS_CUSTOM "-I${PROJECT_SOURCE_DIR}/src")', "violates include allowlist"),
            ('set(CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/src")', "violates include allowlist"),
            (f'set_target_properties({target} PROPERTIES COMPILE_FLAGS "-Wall -I${{PROJECT_SOURCE_DIR}}/src")', "violates include allowlist"),
            ('set_source_files_properties("${GUFO_EXTENSION_BUILD_ROOT}/src/template_model.cpp" PROPERTIES COMPILE_OPTIONS "-I${PROJECT_SOURCE_DIR}/src")', "violates include allowlist"),
            ('set_source_files_properties("${GUFO_EXTENSION_BUILD_ROOT}/src/template_model.cpp" PROPERTIES COMPILE_FLAGS "-Wall -I${PROJECT_SOURCE_DIR}/src")', "violates include allowlist"),
            ('set_source_files_properties("${GUFO_EXTENSION_BUILD_ROOT}/src/template_model.cpp" PROPERTIES INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}")', "violates include allowlist"),
            (f'add_library(helper INTERFACE)\ntarget_include_directories(helper INTERFACE "${{PROJECT_SOURCE_DIR}}")\ntarget_link_libraries({target} PRIVATE helper)', "violates include allowlist"),
            (f'add_library(helper INTERFACE)\ntarget_compile_options(helper INTERFACE "-I${{PROJECT_SOURCE_DIR}}/src")\ntarget_link_libraries({target} PRIVATE helper)', "violates include allowlist"),
            (f'add_library(gufo_core INTERFACE)\nadd_library(hidden_core ALIAS gufo_core)\ntarget_link_libraries({target} PRIVATE hidden_core)', "links prohibited target"),
            ('add_library(helper STATIC "${GUFO_EXTENSION_BUILD_ROOT}/src/template_model.cpp")\ntarget_include_directories(helper PRIVATE "${PROJECT_SOURCE_DIR}/src")', "violates include allowlist"),
            (f'target_include_directories({target} PRIVATE "${{PROJECT_SOURCE_DIR}}/src/../src/core")', "violates include allowlist"),
        ]
        if os.name != "nt":
            (self.source / "private-link").symlink_to(self.source / "src", target_is_directory=True)
            cases.append((f'target_include_directories({target} PRIVATE "${{PROJECT_SOURCE_DIR}}/private-link")',
                          "violates include allowlist"))
        relative = os.path.relpath(self.source / "src", self.build).replace(os.sep, "/")
        cases.append((f'target_compile_options({target} PRIVATE "-I{relative}")', "violates include allowlist"))
        for cmake, error in cases:
            with self.subTest(cmake=cmake):
                manifest.write_text(original + "\n" + cmake + "\n")
                self.configure(f"-DGUFO_EXTENSION_DIRS={external}", error=error)

    def test_external_parent_flags_and_late_mutations(self):
        external = self.template()
        for flag in ("CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_DEBUG"):
            with self.subTest(flag=flag):
                self.configure(f"-DGUFO_EXTENSION_DIRS={external}",
                               f"-D{flag}=-I{self.source}/src", error="violates include allowlist")
                # Each flag is inherited from the cache; clear it for the next case.
                self.configure(f"-D{flag}=")
        with (self.source / "CMakeLists.txt").open("a") as out:
            out.write('\ntarget_include_directories(gufo_template_model PRIVATE "${PROJECT_SOURCE_DIR}")\n')
        self.configure(error="violates include allowlist")



if __name__ == "__main__":
    if sys.argv[1:2] == ["--compiler-check"]:
        save_compiler_check(Path(sys.argv[2]))
        raise SystemExit(0)
    # CTest runs one case per test; a case that only skips reports 77, which
    # CTest shows as skipped rather than passed.
    result = unittest.main(exit=False).result
    if not result.wasSuccessful():
        raise SystemExit(1)
    raise SystemExit(77 if result.testsRun and len(result.skipped) == result.testsRun else 0)
