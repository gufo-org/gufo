#include "src/platform/os/os_info.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "src/platform/os/program_path.hpp"

#if defined(_WIN32)
// clang-format off: psapi.h and bcrypt.h need the windows.h types above them,
// and the console and CRT isatty calls need the io and stdio headers.
#include <windows.h>
#include <bcrypt.h>
#include <psapi.h>
#include <io.h>
#include <stdio.h>
// clang-format on
#else
#include <errno.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace gufo::platform {

#if defined(_WIN32)
namespace {
// How far the page files can still grow, within the free space of their
// volumes. No documented call reports a page file's maximum size.
std::optional<std::uint64_t> PageFileGrowthBytes() {
  struct PageFile {
    ULONG next_offset, total_pages, pages_in_use, peak_pages;
    USHORT name_bytes, name_capacity;
    const wchar_t* name;
    ULONG minimum_pages, maximum_pages;
  };
  constexpr int kSystemPageFileInformationEx = 144;
  using QueryFn = LONG(WINAPI*)(int, void*, ULONG, ULONG*);
  const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
  const auto query = ntdll == nullptr
                         ? nullptr
                         : reinterpret_cast<QueryFn>(GetProcAddress(
                               ntdll, "NtQuerySystemInformation"));
  alignas(PageFile) std::byte buffer[16 * 1024];
  ULONG size = 0;
  if (query == nullptr ||
      query(kSystemPageFileInformationEx, buffer, sizeof(buffer), &size) < 0)
    return std::nullopt;
  std::uint64_t growth = 0;
  for (std::size_t offset = 0; offset + sizeof(PageFile) <= size;) {
    PageFile file;
    std::memcpy(&file, buffer + offset, sizeof(file));
    if (file.maximum_pages > file.total_pages) {
      // The name is an NT path, "\??\C:\pagefile.sys".
      std::wstring_view name(file.name, file.name_bytes / sizeof(wchar_t));
      if (name.starts_with(L"\\??\\"))
        name.remove_prefix(4);
      std::error_code error;
      const auto space = std::filesystem::space(
          std::filesystem::path(name).root_path(), error);
      if (!error)
        growth += std::min<std::uint64_t>(
            std::uint64_t{file.maximum_pages - file.total_pages} *
                PageSizeBytes(),
            space.available);
    }
    if (file.next_offset == 0)
      break;
    offset += file.next_offset;
  }
  return growth;
}
}  // namespace
#endif

std::size_t PageSizeBytes() {
#if defined(_WIN32)
  SYSTEM_INFO info{};
  GetSystemInfo(&info);
  return info.dwPageSize != 0 ? static_cast<std::size_t>(info.dwPageSize)
                              : static_cast<std::size_t>(4096);
#else
  const long page_size = ::sysconf(_SC_PAGESIZE);
  return page_size > 0 ? static_cast<std::size_t>(page_size)
                       : static_cast<std::size_t>(4096);
#endif
}

std::uint64_t AvailableMemoryBytes() {
#if defined(_WIN32)
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if (!GlobalMemoryStatusEx(&status))
    return 0;
  return status.ullAvailPhys;
#else
  const long pages = ::sysconf(_SC_AVPHYS_PAGES);
  const long page_size = ::sysconf(_SC_PAGESIZE);
  return (pages > 0 && page_size > 0)
             ? static_cast<std::uint64_t>(pages) * page_size
             : 0;
#endif
}

std::optional<std::uint64_t> AvailableCommitBytes() {
#if defined(_WIN32)
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if (const auto growth = PageFileGrowthBytes();
      growth && GlobalMemoryStatusEx(&status))
    return status.ullAvailPageFile + *growth;
#endif
  return std::nullopt;
}

int ProcessId() noexcept {
#if defined(_WIN32)
  return static_cast<int>(GetCurrentProcessId());
#else
  return ::getpid();
#endif
}

std::optional<HostIdentity> QueryHostIdentity() {
#if defined(_WIN32)
  // RtlGetVersion reports the real NT version; GetVersionEx is capped by the
  // application manifest.
  using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
  const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
  const auto get_version = ntdll == nullptr
                               ? nullptr
                               : reinterpret_cast<RtlGetVersionFn>(
                                     GetProcAddress(ntdll, "RtlGetVersion"));
  OSVERSIONINFOW version{};
  version.dwOSVersionInfoSize = sizeof(version);
  if (get_version == nullptr || get_version(&version) != 0)
    return std::nullopt;
  HostIdentity identity;
  identity.sysname = "Windows";
  char name[MAX_COMPUTERNAME_LENGTH + 1]{};
  DWORD length = sizeof(name);
  if (GetComputerNameA(name, &length))
    identity.nodename.assign(name, length);
  identity.release = std::to_string(version.dwMajorVersion) + "." +
                     std::to_string(version.dwMinorVersion) + "." +
                     std::to_string(version.dwBuildNumber);
  identity.version = "build " + std::to_string(version.dwBuildNumber);
  identity.machine = "x86_64";
  return identity;
#else
  struct utsname uts{};
  if (::uname(&uts) != 0)
    return std::nullopt;
  return HostIdentity{uts.sysname, uts.nodename, uts.release, uts.version,
                      uts.machine};
#endif
}

const char* HostOsName() noexcept {
#if defined(_WIN32)
  return "Windows";
#else
  return "Linux";
#endif
}

std::optional<HostCpu> QueryHostCpu() {
#if defined(_WIN32)
  HostCpu cpu;
  cpu.logical_cores = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
  DWORD bytes = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
  if (bytes != 0) {
    std::vector<std::byte> buffer(bytes);
    auto* const first =
        reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buffer.data());
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, first,
                                         &bytes)) {
      for (DWORD offset = 0; offset < bytes;) {
        const auto* const entry =
            reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                buffer.data() + offset);
        ++cpu.physical_cores;
        offset += entry->Size;
      }
    }
  }
  constexpr const char* kProcessorKey =
      "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0";
  const auto read_string = [&](const char* value) {
    char text[256]{};
    DWORD size = sizeof(text);
    if (RegGetValueA(HKEY_LOCAL_MACHINE, kProcessorKey, value, RRF_RT_REG_SZ,
                     nullptr, text, &size) != ERROR_SUCCESS)
      return std::string();
    std::string result(text);
    const auto end = result.find_last_not_of(' ');
    result.erase(end == std::string::npos ? 0 : end + 1);
    return result;
  };
  cpu.model_name = read_string("ProcessorNameString");
  cpu.vendor = read_string("VendorIdentifier");
  if (cpu.logical_cores == 0 && cpu.physical_cores == 0)
    return std::nullopt;
  return cpu;
#else
  const long online = ::sysconf(_SC_NPROCESSORS_ONLN);
  if (online <= 0)
    return std::nullopt;
  HostCpu cpu;
  cpu.logical_cores = static_cast<std::uint32_t>(online);
  return cpu;
#endif
}

std::optional<HostMemory> QueryHostMemory() {
#if defined(_WIN32)
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if (!GlobalMemoryStatusEx(&status))
    return std::nullopt;
  return HostMemory{status.ullTotalPhys, status.ullAvailPhys};
#else
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long page_size = ::sysconf(_SC_PAGESIZE);
  if (pages <= 0 || page_size <= 0)
    return std::nullopt;
  return HostMemory{static_cast<std::uint64_t>(pages) * page_size,
                    AvailableMemoryBytes()};
#endif
}

bool LocalTime(std::time_t seconds, std::tm* out) noexcept {
#if defined(_WIN32)
  return ::localtime_s(out, &seconds) == 0;
#else
  return ::localtime_r(&seconds, out) != nullptr;
#endif
}

bool UtcTime(std::time_t seconds, std::tm* out) noexcept {
#if defined(_WIN32)
  return ::gmtime_s(out, &seconds) == 0;
#else
  return ::gmtime_r(&seconds, out) != nullptr;
#endif
}

bool StderrIsTerminal() noexcept {
#if defined(_WIN32)
  return ::_isatty(::_fileno(stderr)) != 0;
#else
  return ::isatty(STDERR_FILENO) != 0;
#endif
}

bool StdinIsTerminal() noexcept {
#if defined(_WIN32)
  return ::_isatty(::_fileno(stdin)) != 0;
#else
  return ::isatty(STDIN_FILENO) != 0;
#endif
}

std::filesystem::path ExecutablePath() {
#if defined(_WIN32)
  std::wstring path(MAX_PATH, L'\0');
  while (true) {
    const DWORD length = GetModuleFileNameW(nullptr, path.data(),
                                            static_cast<DWORD>(path.size()));
    if (length == 0)
      throw std::runtime_error("cannot determine the executable path");
    if (length < path.size()) {
      path.resize(length);
      return std::filesystem::path(path);
    }
    path.resize(path.size() * 2);
  }
#else
  std::error_code ec;
  auto path = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (ec)
    throw std::runtime_error("cannot determine the executable path: " +
                             ec.message());
#if defined(__GLIBC__)
  // glibc sets program_invocation_name from argv[0], which a directly run
  // loader points at the program it starts.
  if (program_invocation_name != nullptr)
    return ProgramPath(path, program_invocation_name);
#endif
  return path;
#endif
}

PageFaults ReadPageFaults() noexcept {
#if defined(_WIN32)
  // The Windows counter totals soft and hard faults; the split is not
  // reported, so the count lands in the minor field.
  PROCESS_MEMORY_COUNTERS counters{};
  counters.cb = sizeof(counters);
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
    return {};
  return {counters.PageFaultCount, 0};
#else
  struct rusage usage{};
  if (::getrusage(RUSAGE_SELF, &usage) != 0)
    return {};
  return {static_cast<std::uint64_t>(usage.ru_minflt),
          static_cast<std::uint64_t>(usage.ru_majflt)};
#endif
}

bool FillRandomBytes(std::span<std::uint8_t> out) noexcept {
  if (out.empty())
    return true;
#if defined(_WIN32)
  return BCryptGenRandom(nullptr, out.data(), static_cast<ULONG>(out.size()),
                         BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
  return ::getrandom(out.data(), out.size(), 0) ==
         static_cast<ssize_t>(out.size());
#endif
}

}  // namespace gufo::platform
