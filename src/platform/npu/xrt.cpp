// The NPU runtime on XRT, through the backend of xrt_load.hpp.

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "src/platform/npu/npu.hpp"
#include "src/platform/npu/xrt_load.hpp"

namespace gufo::npu {
namespace {

// mlir-aie's NPU kernels: argument 0 is the opcode, 1 the instruction
// buffer, 2 its word count, 3 and up the data buffers.
constexpr unsigned kOpcode = 3;
constexpr int kInstructionArgument = 1;
constexpr unsigned kFirstDataArgument = 3;

void Check(const std::string& what, const char* error) {
  if (error)
    throw Error(what + ": " + error);
}

std::size_t FileBytes(const std::filesystem::path& file) {
  std::error_code ec;
  const auto bytes = std::filesystem::file_size(file, ec);
  if (ec)
    throw Error("cannot stat " + file.string() + ": " + ec.message());
  return static_cast<std::size_t>(bytes);
}

void ReadFile(const std::filesystem::path& file, std::byte* dst,
              std::size_t bytes) {
  std::FILE* f = std::fopen(file.string().c_str(), "rb");
  if (!f)
    throw Error("cannot open " + file.string());
  const std::size_t got = std::fread(dst, 1, bytes, f);
  std::fclose(f);
  if (got != bytes)
    throw Error(file.string() + ": short read");
}

// Keeps the NPU awake between uses that follow each other. Linux suspends it
// after five idle seconds, and the next run then waits 110 ms for it. With
// programs loaded it takes 3 W awake, so it sleeps after half a minute.
class Awake {
public:
  Awake(const GufoNpuXrt* xrt, void* device) : xrt_(xrt), device_(device) {}
  ~Awake() { Stop(); }
  Awake(const Awake&) = delete;
  Awake& operator=(const Awake&) = delete;

  // The NPU is in use, or will be at once if `wake`. For any thread.
  void Use(bool wake) {
    if (!kSuspends)
      return;
    used_.store(Clock::now().time_since_epoch().count(),
                std::memory_order_relaxed);
    if (!wake && !asleep_.load(std::memory_order_acquire))
      return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_)
        return;
      if (!thread_.joinable()) {
        try {
          thread_ = std::thread([this] { Loop(); });
        } catch (const std::system_error&) {
          return;  // runs then wait for the NPU
        }
      }
      asleep_.store(false, std::memory_order_release);
      due_ |= wake;
    }
    changed_.notify_one();
  }
  // Before the device closes.
  void Stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    changed_.notify_one();
    if (thread_.joinable())
      thread_.join();
  }

private:
  using Clock = std::chrono::steady_clock;
#if defined(_WIN32)
  static constexpr bool kSuspends = false;  // not known there
#else
  static constexpr bool kSuspends = true;
#endif
  static constexpr auto kInterval = std::chrono::seconds(4);
  static constexpr auto kFor = std::chrono::seconds(30);

  void Loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop_) {
      if (asleep_.load(std::memory_order_relaxed)) {
        changed_.wait(lock, [&] {
          return stop_ || !asleep_.load(std::memory_order_relaxed);
        });
      } else if (changed_.wait_for(lock, kInterval,
                                   [&] { return stop_ || due_; })) {
        if (stop_)
          return;
      }
      due_ = false;
      if (Clock::now().time_since_epoch().count() -
              used_.load(std::memory_order_relaxed) >
          Clock::duration(kFor).count()) {
        asleep_.store(true, std::memory_order_release);
        continue;
      }
      lock.unlock();
      (void)xrt_->device_wake(device_);  // a run reports what is wrong
      lock.lock();
    }
  }

  const GufoNpuXrt* xrt_;
  void* device_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::thread thread_;
  std::atomic<Clock::rep> used_{0};
  std::atomic<bool> asleep_{true};
  bool due_{false}, stop_{false};
};

}  // namespace

// Each Impl owns one backend handle. The backend keeps the XRT device open
// while any program, buffer or run made from it is alive.
struct Device::Impl {
  const GufoNpuXrt* xrt{};
  void* device{};
  std::shared_ptr<Awake> awake;            // none when counting
  std::unique_ptr<std::uint64_t> counted;  // only when counting
  ~Impl() {
    if (awake)
      awake->Stop();
    if (device && !counted)
      xrt->device_close(device);
  }
};

struct Buffer::Impl {
  const GufoNpuXrt* xrt{};
  void* bo{};
  std::byte* map{};
  std::size_t size{};
  ~Impl() {
    if (bo)
      xrt->buffer_close(bo);
  }
};

struct Run::Impl {
  const GufoNpuXrt* xrt{};
  void* run{};
  bool waited{};
  ~Impl() {
    if (run)
      xrt->run_close(run, waited ? 1 : 0);  // waits for a started run
  }
};

struct Program::Impl {
  const GufoNpuXrt* xrt{};
  void* program{};
  std::string kernel_name;
  std::shared_ptr<Awake> awake;
  std::mutex enter;      // guards the two below
  Instructions nothing;  // changes nothing, from the first Enter on
  Run entering;          // the last one
  ~Impl() {
    entering = {};
    nothing = {};
    if (program)
      xrt->program_close(program);
  }
};

namespace {

// The backend of Device::Counting(): every handle is the device's sum.
const GufoNpuXrt& CountingXrt() {
  static constexpr GufoNpuXrt kXrt{
      .version = GUFO_NPU_XRT_VERSION,
      .program_load = [](void* device, const char*, const char*, void** program,
                         const char** kernel_name) -> const char* {
        *program = device;
        *kernel_name = "";
        return nullptr;
      },
      .program_close = [](void*) {},
      .buffer_allocate = [](void* program, std::size_t bytes, unsigned, int,
                            void** buffer, std::byte** map) -> const char* {
        constexpr std::size_t kPage = 4096;
        *static_cast<std::uint64_t*>(program) +=
            (bytes + kPage - 1) / kPage * kPage;
        *buffer = program;
        *map = nullptr;
        return nullptr;
      },
      // Memory that the caller has already: nothing to add.
      .buffer_import = [](void* program, std::byte*, std::size_t, unsigned,
                          void** buffer) -> const char* {
        *buffer = program;
        return nullptr;
      },
      .buffer_sync = [](void*, int, std::size_t, std::size_t) -> const char* {
        return "a counting device has no memory";
      },
      .buffer_close = [](void*) {},
  };
  return kXrt;
}

}  // namespace

Device::Device() = default;
Device::~Device() = default;
Device::Device(Device&&) noexcept = default;
Device& Device::operator=(Device&&) noexcept = default;

Device Device::Open(unsigned index) {
  const GufoNpuXrt* xrt = nullptr;
  try {
    xrt = &Xrt();
  } catch (const Error& e) {
    throw Error(std::string("cannot open the NPU: ") + e.what());
  }
  Device out;
  out.impl_ = std::make_shared<Impl>();
  out.impl_->xrt = xrt;
  Check("cannot open the NPU", xrt->device_open(index, &out.impl_->device));
  out.impl_->awake = std::make_shared<Awake>(xrt, out.impl_->device);
  return out;
}

Device Device::Counting() {
  Device out;
  out.impl_ = std::make_shared<Impl>();
  out.impl_->xrt = &CountingXrt();
  out.impl_->counted = std::make_unique<std::uint64_t>(0);
  out.impl_->device = out.impl_->counted.get();
  return out;
}

bool Device::counting() const noexcept {
  return impl_ && impl_->counted;
}
std::uint64_t Device::counted_bytes() const noexcept {
  return counting() ? *impl_->counted : 0;
}

void Device::Wake() const {
  if (impl_ && impl_->awake)
    impl_->awake->Use(/*wake=*/true);
}

std::string Device::name() const {
  if (!impl_ || counting())
    return {};
  const char* name = nullptr;
  Check("NPU name", impl_->xrt->device_name(impl_->device, &name));
  return name ? name : "";
}

Buffer::Buffer() = default;
Buffer::~Buffer() = default;
Buffer::Buffer(Buffer&&) noexcept = default;
Buffer& Buffer::operator=(Buffer&&) noexcept = default;

std::size_t Buffer::size() const noexcept {
  return impl_ ? impl_->size : 0;
}
std::byte* Buffer::data() const {
  return impl_ ? impl_->map : nullptr;
}

namespace {

void Sync(Buffer::Impl* impl, bool to_device, std::size_t offset,
          std::size_t bytes) {
  if (!impl)
    throw Error("sync of an empty NPU buffer");
  const std::size_t size = impl->size;
  if (bytes == Buffer::kWhole)
    bytes = offset <= size ? size - offset : 0;
  if (offset > size || bytes > size - offset)
    throw Error("NPU buffer sync beyond its size");
  if (bytes == 0)
    return;
  Check("NPU buffer sync",
        impl->xrt->buffer_sync(impl->bo, to_device ? 1 : 0, bytes, offset));
}

}  // namespace

void Buffer::ToDevice(std::size_t offset, std::size_t bytes) {
  Sync(impl_.get(), true, offset, bytes);
}
void Buffer::FromDevice(std::size_t offset, std::size_t bytes) {
  Sync(impl_.get(), false, offset, bytes);
}

Run::Run() = default;
Run::~Run() = default;
Run::Run(Run&&) noexcept = default;
Run& Run::operator=(Run&& other) noexcept {
  if (this != &other) {
    Run discard(std::move(*this));  // waits for a started run
    impl_ = std::move(other.impl_);
  }
  return *this;
}

void Run::Wait() {
  if (!impl_ || impl_->waited)
    return;
  impl_->waited = true;
  int state = 0;
  Check("NPU run", impl_->xrt->run_wait(impl_->run, &state));
  if (state != impl_->xrt->completed_state)
    throw Error("NPU run ended in state " + std::to_string(state));
}

Program::Program() = default;
Program::~Program() = default;
Program::Program(Program&&) noexcept = default;
Program& Program::operator=(Program&&) noexcept = default;

Program Program::Load(Device& device, const std::filesystem::path& xclbin,
                      std::string_view kernel_prefix) {
  if (!device.impl_)
    throw Error("NPU device is not open");
  const GufoNpuXrt* xrt = device.impl_->xrt;
  Program out;
  out.impl_ = std::make_unique<Impl>();
  out.impl_->xrt = xrt;
  out.impl_->awake = device.impl_->awake;
  const std::string path = xclbin.string();  // as XRT's xclbin(std::string)
  const char* kernel_name = nullptr;
  Check("cannot load " + xclbin.string(),
        xrt->program_load(device.impl_->device, path.c_str(),
                          std::string(kernel_prefix).c_str(),
                          &out.impl_->program, &kernel_name));
  out.impl_->kernel_name = kernel_name ? kernel_name : "";
  if (out.impl_->awake)
    out.impl_->awake->Use(/*wake=*/false);
  return out;
}

const std::string& Program::kernel_name() const noexcept {
  static const std::string empty;
  return impl_ ? impl_->kernel_name : empty;
}

Buffer Program::Allocate(std::size_t bytes, unsigned argument,
                         Memory memory) const {
  if (!impl_)
    throw Error("NPU program is not loaded");
  if (bytes == 0)
    throw Error("NPU buffers need at least one byte");
  Buffer out;
  out.impl_ = std::make_unique<Buffer::Impl>();
  out.impl_->xrt = impl_->xrt;
  const bool instructions = memory == Memory::kCacheable;
  const char* error = impl_->xrt->buffer_allocate(
      impl_->program, bytes, argument, instructions ? 1 : 0, &out.impl_->bo,
      &out.impl_->map);
  if (error && instructions && impl_->xrt->error_number() == ENOSPC)
    throw InstructionSpaceError(std::string("NPU buffer allocation: ") + error);
  Check("NPU buffer allocation", error);
  out.impl_->size = bytes;
  return out;
}

Buffer Program::Import(std::span<std::byte> memory, unsigned argument) const {
  if (!impl_)
    throw Error("NPU program is not loaded");
  constexpr std::size_t kPage = 4096;
  if (memory.empty() || memory.size() % kPage != 0 ||
      reinterpret_cast<std::uintptr_t>(memory.data()) % kPage != 0)
    throw Error("imported NPU memory must be whole pages");
  Buffer out;
  out.impl_ = std::make_unique<Buffer::Impl>();
  out.impl_->xrt = impl_->xrt;
  Check("NPU memory import",
        impl_->xrt->buffer_import(impl_->program, memory.data(), memory.size(),
                                  argument, &out.impl_->bo));
  out.impl_->map = memory.data();
  out.impl_->size = memory.size();
  return out;
}

Buffer Program::LoadBuffer(const std::filesystem::path& file, unsigned argument,
                           Memory memory) const {
  Buffer out = Allocate(FileBytes(file), argument, memory);
  ReadFile(file, out.data(), out.size());
  out.ToDevice();
  return out;
}

Instructions Program::AllocateInstructions(std::size_t capacity) const {
  Instructions out;
  out.buffer_ =
      Allocate(capacity * 4, kInstructionArgument, Memory::kCacheable);
  return out;
}

Instructions Program::LoadInstructions(
    const std::filesystem::path& file) const {
  const std::size_t bytes = FileBytes(file);
  if (bytes == 0 || bytes % 4 != 0)
    throw Error(file.string() + ": not a stream of 32-bit words");
  Instructions out;
  out.buffer_ = LoadBuffer(file, kInstructionArgument, Memory::kCacheable);
  out.count_ = bytes / 4;
  return out;
}

void Program::Enter() const {
  if (!impl_)
    return;
  const std::lock_guard<std::mutex> lock(impl_->enter);
  try {
    if (!impl_->nothing) {
      // For an array of six rows and eight columns, one operation: a write to
      // a memory tile's descriptor under an empty mask.
      constexpr std::uint32_t kWords[] = {0x06040100, 0x108, 1, 11 * 4, 3,    0,
                                          0x1a0204,   0,     0, 0,      7 * 4};
      Instructions nothing = AllocateInstructions(std::size(kWords));
      nothing.Assign(kWords);
      impl_->nothing = std::move(nothing);
    }
    impl_->entering = {};  // waits for it
    impl_->entering = Start(impl_->nothing, std::span<const Buffer* const>{});
  } catch (const Error&) {  // as the next run will tell
  }
}

Run Program::Start(const Instructions& instructions,
                   std::span<const Buffer* const> arguments) const {
  if (!impl_)
    throw Error("NPU program is not loaded");
  if (!impl_->awake)
    throw Error("a counting NPU device runs nothing");
  if (!instructions || instructions.count() == 0)
    throw Error("NPU run without instructions");
  std::vector<void*> buffers(arguments.size());
  for (std::size_t i = 0; i < arguments.size(); ++i) {
    if (arguments[i] == nullptr)
      continue;
    if (!*arguments[i])
      throw Error("NPU run argument " + std::to_string(kFirstDataArgument + i) +
                  " is empty");
    buffers[i] = arguments[i]->impl_->bo;
  }
  impl_->awake->Use(/*wake=*/false);
  Run out;
  out.impl_ = std::make_unique<Run::Impl>();
  out.impl_->xrt = impl_->xrt;
  Check("NPU run start",
        impl_->xrt->run_start(impl_->program, kOpcode, kInstructionArgument,
                              instructions.buffer().impl_->bo,
                              static_cast<std::uint32_t>(instructions.count()),
                              kFirstDataArgument, buffers.data(),
                              buffers.size(), &out.impl_->run));
  return out;
}

}  // namespace gufo::npu
