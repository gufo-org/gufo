// The only code that calls XRT (see xrt_backend.hpp). Nothing here links to a
// Gufo symbol (interrupted.hpp and xrt_wait.hpp are header-only): on Linux
// this is a module beside an executable that exports Gufo's symbols to
// extensions, and its own code must not bind to them.

#include "src/platform/npu/xrt_backend.hpp"

#include <xrt/experimental/xrt_system.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "src/platform/npu/interrupted.hpp"
#include "src/platform/npu/xrt_wait.hpp"

#if defined(_WIN32)
#define GUFO_NPU_XRT_EXPORT
#else
#define GUFO_NPU_XRT_EXPORT __attribute__((visibility("default")))
#endif

namespace {

thread_local std::string last_error;

template<typename F>
const char* Guard(F&& f) noexcept {
  try {
    f();
    return nullptr;
  } catch (const std::exception& e) {
    last_error = e.what();
  } catch (...) {
    last_error = "unknown XRT error";
  }
  return last_error.c_str();
}

struct Device {
  xrt::device device;
  std::mutex name_mu;
  std::string name;
  bool name_loaded{false};
  std::mutex register_mu;
};

struct Program {
  std::shared_ptr<Device> device;
  xrt::hw_context context;
  xrt::kernel kernel;
  std::string kernel_name;
};

struct Buffer {
  std::shared_ptr<Device> device;
  xrt::bo bo;
};

struct Run {
  std::shared_ptr<Device> device;
  xrt::run run;
  bool stuck{false};
};

#if !defined(_WIN32)
// Process-wide shared xrt::device handles on Linux (kept alive for the process
// lifetime to avoid -EBUSY on close/reopen and static-destruction races with
// XRT). Scoped to Linux so Windows ProbeDevices() releases enumerated handles.
std::mutex& SharedDevicesMutex() {
  static auto* mu = new std::mutex();
  return *mu;
}

std::map<unsigned, std::shared_ptr<Device>>& SharedDevices() {
  static auto* devices = new std::map<unsigned, std::shared_ptr<Device>>();
  return *devices;
}
#endif

bool IsPendingState(int state) noexcept {
  return state == static_cast<int>(ERT_CMD_STATE_NEW) ||
         state == static_cast<int>(ERT_CMD_STATE_QUEUED) ||
         state == static_cast<int>(ERT_CMD_STATE_RUNNING) ||
         state == static_cast<int>(ERT_CMD_STATE_SUBMITTED) ||
         state == static_cast<int>(ERT_CMD_STATE_TIMEOUT);
}

int WaitBounded(Run& r) {
  static const auto timeout = std::chrono::milliseconds(
      gufo::npu::ParseWaitTimeoutMs(std::getenv("GUFO_NPU_WAIT_TIMEOUT_MS")));
  return gufo::npu::WaitBoundedRun(
      timeout, static_cast<int>(ERT_CMD_STATE_TIMEOUT),
      [&](std::chrono::milliseconds slice) {
        return static_cast<int>(r.run.wait(slice));
      },
      [&]() { return static_cast<int>(r.run.state()); }, IsPendingState,
      &r.stuck);
}

// Handles are owning pointers to shared_ptr so that programs, buffers and
// runs share the device.
std::shared_ptr<Device>& DeviceOf(void* handle) {
  return *static_cast<std::shared_ptr<Device>*>(handle);
}

const char* DeviceCount(unsigned* count) {
  return Guard([&] { *count = xrt::system::enumerate_devices(); });
}

const char* DeviceOpen(unsigned index, void** device) {
  return Guard([&] {
#if !defined(_WIN32)
    std::lock_guard<std::mutex> lock(SharedDevicesMutex());
    auto& cache = SharedDevices();
    auto it = cache.find(index);
    if (it == cache.end()) {
      auto opened = std::make_shared<Device>();
      gufo::npu::RetryInterrupted([&] { opened->device = xrt::device(index); });
      it = cache.emplace(index, std::move(opened)).first;
    }
    *device = new std::shared_ptr<Device>(it->second);
#else
    auto opened = std::make_shared<Device>();
    gufo::npu::RetryInterrupted([&] { opened->device = xrt::device(index); });
    *device = new std::shared_ptr<Device>(std::move(opened));
#endif
  });
}

const char* DeviceName(void* device, const char** name) {
  return Guard([&] {
    Device& d = *DeviceOf(device);
    std::lock_guard<std::mutex> lock(d.name_mu);
    if (!d.name_loaded) {
      d.name = d.device.get_info<xrt::info::device::name>();
      d.name_loaded = true;
    }
    *name = d.name.c_str();
  });
}

const char* DeviceWake(void* device) {
  // A query that the driver has to ask the device for each time.
  return Guard([&] {
    (void)DeviceOf(device)->device.get_info<xrt::info::device::platform>();
  });
}

void DeviceClose(void* device) {
  delete static_cast<std::shared_ptr<Device>*>(device);
}

const char* ProgramLoad(void* device, const char* path, const char* prefix,
                        void** program, const char** kernel_name) {
  return Guard([&] {
    const std::shared_ptr<Device>& d = DeviceOf(device);
    xrt::xclbin file{std::string(path)};
    auto out = std::make_unique<Program>();
    out->device = d;
    gufo::npu::RetryInterrupted([&] {
      std::lock_guard<std::mutex> lock(d->register_mu);
      d->device.register_xclbin(file);
#if !defined(_WIN32)
      const xrt::hw_context::cfg_param_type qos{
          {"priority", gufo::npu::kAmdxdnaQosNormalPriority}};
      try {
        out->context = xrt::hw_context(d->device, file.get_uuid(), qos);
      } catch (const std::exception& e) {
        if (gufo::npu::Interrupted(e) || !gufo::npu::IsUnsupportedQosError(e))
          throw;
        static std::once_flag warned;
        std::call_once(warned, [&] {
          std::fprintf(
              stderr,
              "[gufo::npu] XRT rejected normal-priority QoS (%s); falling back "
              "to default hardware context without QoS\n",
              e.what());
        });
        out->context = xrt::hw_context(d->device, file.get_uuid());
      }
#else
      out->context = xrt::hw_context(d->device, file.get_uuid());
#endif
    });
    const std::string wanted(prefix);
    for (const auto& k : file.get_kernels()) {
      if (k.get_name().rfind(wanted, 0) == 0) {
        out->kernel_name = k.get_name();
        gufo::npu::RetryInterrupted(
            [&] { out->kernel = xrt::kernel(out->context, out->kernel_name); });
        *kernel_name = out->kernel_name.c_str();
        *program = out.release();
        return;
      }
    }
    throw std::runtime_error(std::string(path) + ": no kernel named " + wanted +
                             "*");
  });
}

void ProgramClose(void* program) {
  delete static_cast<Program*>(program);
}

const char* BufferAllocate(void* program, std::size_t bytes, unsigned argument,
                           int cacheable, void** buffer, std::byte** map) {
  return Guard([&] {
    const Program& p = *static_cast<Program*>(program);
    const auto flags =
        cacheable ? xrt::bo::flags::cacheable : xrt::bo::flags::host_only;
    auto out = std::make_unique<Buffer>();
    out->device = p.device;
    out->bo = xrt::bo(p.device->device, bytes, flags,
                      p.kernel.group_id(static_cast<int>(argument)));
    *map = out->bo.map<std::byte*>();
    *buffer = out.release();
  });
}

const char* BufferImport(void* program, std::byte* memory, std::size_t bytes,
                         unsigned argument, void** buffer) {
  return Guard([&] {
    const Program& p = *static_cast<Program*>(program);
    auto out = std::make_unique<Buffer>();
    out->device = p.device;
    out->bo =
        xrt::bo(p.device->device, memory, bytes, xrt::bo::flags::host_only,
                p.kernel.group_id(static_cast<int>(argument)));
    *buffer = out.release();
  });
}

const char* BufferSync(void* buffer, int to_device, std::size_t bytes,
                       std::size_t offset) {
  return Guard([&] {
    static_cast<Buffer*>(buffer)->bo.sync(
        to_device ? XCL_BO_SYNC_BO_TO_DEVICE : XCL_BO_SYNC_BO_FROM_DEVICE,
        bytes, offset);
  });
}

void BufferClose(void* buffer) {
  delete static_cast<Buffer*>(buffer);
}

const char* RunStart(void* program, std::uint32_t opcode,
                     int instruction_argument, void* instructions,
                     std::uint32_t words, unsigned first_argument,
                     void* const* buffers, std::size_t count, void** run) {
  return Guard([&] {
    const Program& p = *static_cast<Program*>(program);
    auto out = std::make_unique<Run>();
    out->device = p.device;
    xrt::run r(p.kernel);
    r.set_arg(0, opcode);
    r.set_arg(instruction_argument, static_cast<Buffer*>(instructions)->bo);
    r.set_arg(2, words);
    for (std::size_t i = 0; i < count; ++i) {
      if (buffers[i] != nullptr)
        r.set_arg(static_cast<int>(first_argument + i),
                  static_cast<Buffer*>(buffers[i])->bo);
    }
    r.start();
    out->run = std::move(r);
    *run = out.release();
  });
}

const char* RunWait(void* run, int* state) {
  return Guard([&] { *state = WaitBounded(*static_cast<Run*>(run)); });
}

void RunClose(void* run, int waited) {
  std::unique_ptr<Run> owned(static_cast<Run*>(run));
  if (!owned)
    return;
  if (!waited && !owned->stuck) {
    try {
      (void)WaitBounded(*owned);
    } catch (...) {
      owned->stuck = true;
    }
  }
  if (owned->stuck) {
    // Never destroy an active/stuck xrt::run handle after a quiesce timeout,
    // which can trigger ERT_ABORT or hang/abort inside XRT's destructor.
    // Leaking Run retains Device (not Program/Buffer handles); best-effort
    // trade-off over hanging indefinitely in run.wait().
    std::fprintf(
        stderr,
        "[gufo::npu] NPU run did not quiesce before close; leaking handle to "
        "avoid XRT destructor hang/abort\n");
    (void)owned.release();
  }
}

constexpr GufoNpuXrt kApi{
    GUFO_NPU_XRT_VERSION,
    DeviceCount,
    DeviceOpen,
    DeviceName,
    DeviceWake,
    DeviceClose,
    ProgramLoad,
    ProgramClose,
    BufferAllocate,
    BufferImport,
    BufferSync,
    BufferClose,
    RunStart,
    RunWait,
    RunClose,
    static_cast<int>(ERT_CMD_STATE_COMPLETED),
};

}  // namespace

extern "C" GUFO_NPU_XRT_EXPORT const GufoNpuXrt* gufo_npu_xrt(void) {
  return &kApi;
}
