#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include "src/platform/os/os_info.hpp"
#include "src/platform/os/program_path.hpp"

#if defined(__linux__) && defined(__GLIBC__)
#include <elf.h>
#include <link.h>
#endif

namespace {

// Checks stay active under NDEBUG: several conditions carry the call under
// test.
void Require(bool ok, const char* condition, int line) {
  if (!ok) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, condition);
    std::exit(1);
  }
}
#define CHECK(condition) Require((condition), #condition, __LINE__)

constexpr std::string_view kPrintFlag = "--print-executable-path";

#if defined(__linux__) && defined(__GLIBC__)
// The ELF interpreter (PT_INTERP) of this executable: the loader that maps
// it, which can also run it directly.
std::string Interpreter() {
  std::string interpreter;
  dl_iterate_phdr(
      [](dl_phdr_info* info, std::size_t, void* data) {
        for (int i = 0; i < info->dlpi_phnum; ++i) {
          if (info->dlpi_phdr[i].p_type == PT_INTERP) {
            *static_cast<std::string*>(data) = reinterpret_cast<const char*>(
                info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
            return 1;
          }
        }
        return 1;  // The first object is the executable; stop there.
      },
      &interpreter);
  return interpreter;
}

std::string Run(const std::string& command) {
  std::string output;
  FILE* pipe = popen(command.c_str(), "r");
  CHECK(pipe != nullptr);
  char buffer[4096];
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr)
    output += buffer;
  CHECK(pclose(pipe) == 0);
  while (!output.empty() && output.back() == '\n')
    output.pop_back();
  return output;
}
#endif

}  // namespace

int main(int argc, char* argv[]) {
  namespace fs = std::filesystem;
  namespace platform = gufo::platform;

  if (argc == 2 && argv[1] == kPrintFlag) {
    std::printf("%s\n", platform::ExecutablePath().string().c_str());
    return 0;
  }

  // An ordinary image is the program; a directly run loader runs argv[0],
  // made absolute (on Windows, on the current drive).
  const auto absolute = [](const char* path) {
    return fs::absolute(path).lexically_normal();
  };
  CHECK(platform::ProgramPath("/opt/gufo/bin/gufo", "gufo") ==
        fs::path("/opt/gufo/bin/gufo"));
  CHECK(platform::ProgramPath(
            "/opt/gufo/runtime/x-glibc-2.44/lib/ld-linux-x86-64.so.2",
            "/opt/gufo/bin/libexec/gufo") ==
        absolute("/opt/gufo/bin/libexec/gufo"));
  CHECK(platform::ProgramPath("/lib/ld-musl-x86_64.so.1", "/a/./b/gufo") ==
        absolute("/a/b/gufo"));
  CHECK(platform::ProgramPath("/lib64/ld-linux-x86-64.so.2", "") ==
        fs::path("/lib64/ld-linux-x86-64.so.2"));
  CHECK(platform::ProgramPath("/lib64/ld-linux-x86-64.so.2", "bin/gufo") ==
        absolute("bin/gufo"));

  // Installed data sits in share/gufo two levels above the executable.
  const auto root =
      fs::temp_directory_path() /
      ("gufo_executable_path_test_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  const auto data = root / "bin" / "share" / "gufo" / "eval" / "suite.json";
  fs::create_directories(data.parent_path());
  std::ofstream(data) << "{}";
  const auto executable = root / "bin" / "libexec" / "gufo";
  CHECK(platform::InstalledData(executable, "eval/suite.json") == data);
  CHECK(!platform::InstalledData(executable, "eval/missing.json"));
  CHECK(!platform::InstalledData(executable, "eval"));  // Not a file.
  CHECK(!platform::InstalledData(root / "gufo", "eval/suite.json"));
  fs::remove_all(root);

  const auto self = platform::ExecutablePath();
  CHECK(self.is_absolute());
  CHECK(fs::equivalent(self, fs::absolute(argv[0])));

#if defined(__linux__) && defined(__GLIBC__)
  // Run through its own loader, as the portable Linux archive runs Gufo,
  // this executable still reports itself rather than the loader.
  const auto interpreter = Interpreter();
  CHECK(!interpreter.empty());
  const auto reported = Run("'" + interpreter + "' '" + self.string() + "' " +
                            std::string(kPrintFlag));
  CHECK(fs::path(reported) == self);
#endif
  std::printf("platform_executable_path_test passed\n");
  return 0;
}
