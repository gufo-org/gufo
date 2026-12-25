#include "src/platform/os/gpu_budget.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <dxgi1_4.h>
#include <windows.h>
#include <wrl/client.h>

#include <cstdlib>
#include <cstring>
#include <string>

#include "src/platform/os/env.hpp"

namespace gufo::platform {
namespace {

// The runtime's address range in MiB, and what it uses without the variable.
constexpr const char* kAddressRangeEnvironment = "OCL_SET_SVM_SIZE";
constexpr std::uint64_t kDefaultAddressRangeMib = std::uint64_t{256} << 10;
constexpr std::uint64_t kAddressRangeMib = std::uint64_t{4} << 20;

using CreateDxgiFactoryFn = HRESULT(WINAPI*)(REFIID, void**);

// CreateDXGIFactory1, from the System32 dxgi.dll loaded on first use and kept
// for the life of the process. Loading it at run time keeps dxgi.dll out of
// the executable's imports, which the Windows bundle check would reject.
// Null when the library or the entry point is missing.
CreateDxgiFactoryFn LoadCreateDxgiFactory() noexcept {
  static const CreateDxgiFactoryFn create = [] {
    const HMODULE dxgi =
        LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return dxgi == nullptr ? nullptr
                           : reinterpret_cast<CreateDxgiFactoryFn>(
                                 GetProcAddress(dxgi, "CreateDXGIFactory1"));
  }();
  return create;
}

}  // namespace

std::optional<GpuLocalBudget> QueryGpuLocalBudget(
    std::span<const std::uint8_t, 8> luid, unsigned node) noexcept {
  const CreateDxgiFactoryFn create_factory = LoadCreateDxgiFactory();
  if (create_factory == nullptr)
    return std::nullopt;
  LUID adapter_luid{};
  static_assert(sizeof(adapter_luid) == 8);
  std::memcpy(&adapter_luid, luid.data(), sizeof(adapter_luid));
  // The adapter is resolved afresh and released on return, so no DXGI object
  // outlives the call, whichever device the calling thread has selected.
  Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
  Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
  DXGI_QUERY_VIDEO_MEMORY_INFO info{};
  if (FAILED(create_factory(IID_PPV_ARGS(factory.GetAddressOf()))) ||
      FAILED(factory->EnumAdapterByLuid(
          adapter_luid, IID_PPV_ARGS(adapter.GetAddressOf()))) ||
      FAILED(adapter->QueryVideoMemoryInfo(
          node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
    return std::nullopt;
  }
  DXGI_ADAPTER_DESC1 desc{};
  const std::uint64_t dedicated =
      SUCCEEDED(adapter->GetDesc1(&desc)) ? desc.DedicatedVideoMemory : 0;
  return GpuLocalBudget{.budget_bytes = info.Budget,
                        .usage_bytes = info.CurrentUsage,
                        .dedicated_bytes = dedicated};
}

void WidenGpuAddressRange() {
  if (const char* value = std::getenv(kAddressRangeEnvironment);
      !value || !*value)
    (void)SetEnv(kAddressRangeEnvironment, std::to_string(kAddressRangeMib));
}

std::uint64_t GpuAddressReserveLimit() noexcept {
  const char* const value = std::getenv(kAddressRangeEnvironment);
  std::uint64_t mib = value ? std::strtoull(value, nullptr, 10) : 0;
  if (mib == 0)
    mib = kDefaultAddressRangeMib;
  return (mib << 20) / 4 * 3;
}

}  // namespace gufo::platform
