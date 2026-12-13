// Linux host-only probe for the small, simultaneous transfers in a two-host
// decode. Use a dedicated USB4STREAM endpoint per host. No model or GPU.
// See docs/internal/usb4stream-probe.md for the timing boundary.
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
using Bytes = std::span<std::uint8_t>;

enum class Result { kOk, kTimeout, kClosed, kError, kMismatch };

// One nonblocking loop services both directions. Writing everything before
// reading can stall both ranks once a message exceeds either link buffer.
// Progress must never refresh the deadline.
Result Exchange(int fd, std::span<const std::uint8_t> tx, Bytes rx,
                Clock::time_point deadline) {
  while (!tx.empty() || !rx.empty()) {
    if (Clock::now() >= deadline)
      return Result::kTimeout;
    if (!tx.empty()) {
      const auto n = ::write(fd, tx.data(), tx.size());
      if (n > 0)
        tx = tx.subspan(static_cast<std::size_t>(n));
      else if (!n)
        return Result::kClosed;
      else if (errno != EAGAIN && errno != EINTR)
        return Result::kError;
    }
    if (!rx.empty()) {
      const auto n = ::read(fd, rx.data(), rx.size());
      if (n > 0)
        rx = rx.subspan(static_cast<std::size_t>(n));
      else if (!n)
        return Result::kClosed;
      else if (errno != EAGAIN && errno != EINTR)
        return Result::kError;
    }
  }
  return Result::kOk;
}

// Every byte depends on the rank, payload size and ordinal. A stale packet
// of the right length must also fail the check.
void Fill(Bytes bytes, unsigned rank, unsigned ordinal) {
  std::uint32_t x = (rank + 1U) * 0x9e3779b9U ^ (ordinal + 1U) * 0x85ebca6bU ^
                    static_cast<std::uint32_t>(bytes.size());
  for (auto& byte : bytes) {
    x = x * 1664525U + 1013904223U;
    byte = static_cast<std::uint8_t>(x >> 24);
  }
}

Result Run(int fd, unsigned rank, bool local) {
  // One or four rows at 2,048 and 2,560 columns with two or four bytes
  // per element. The final case also forces short I/O in the socket test.
  constexpr std::array sizes{4096,  5120,  8192,  10240, 16384,
                             20480, 32768, 40960, 65536};
  const unsigned warmup = local ? 1 : 32;
  const unsigned samples = local ? 2 : 1000;
  unsigned ordinal = 0;
  for (int size : sizes) {
    const auto count = static_cast<std::size_t>(size);
    std::vector<std::uint8_t> tx(count), rx(count), expected(count);
    std::vector<double> us;
    us.reserve(samples);
    for (unsigned i = 0; i < warmup + samples; ++i, ++ordinal) {
      Fill(tx, rank, ordinal);
      Fill(expected, 1U - rank, ordinal);
      const auto start = Clock::now();
      const auto result =
          Exchange(fd, tx, rx, start + (ordinal == 0 && !local ? 30s : 2s));
      const auto stop = Clock::now();
      if (result != Result::kOk) {
        const char* what = result == Result::kTimeout  ? "deadline"
                           : result == Result::kClosed ? "closed"
                                                       : std::strerror(errno);
        std::fprintf(stderr, "rank %u, exchange %u, %d bytes: %s\n", rank,
                     ordinal, size, what);
        return result;
      }
      if (rx != expected) {
        if (!local)
          std::fprintf(stderr,
                       "rank %u, exchange %u, %d bytes: wrong peer payload\n",
                       rank, ordinal, size);
        return Result::kMismatch;
      }
      if (i >= warmup) {
        us.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count());
      }
    }
    if (!local) {
      std::sort(us.begin(), us.end());
      std::printf(
          "rank=%u bytes_each_way=%d n=%u p50_us=%.2f p95_us=%.2f p99_us=%.2f "
          "max_us=%.2f\n",
          rank, size, samples, us[us.size() / 2 - 1],
          us[us.size() * 95 / 100 - 1], us[us.size() * 99 / 100 - 1],
          us.back());
    }
  }
  return Result::kOk;
}

struct Pair {
  int fd[2]{-1, -1};
  bool Open() {
    return ::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0,
                        fd) == 0;
  }
  ~Pair() {
    for (int f : fd)
      if (f >= 0)
        ::close(f);
  }
};

bool SelfTest() {
  Pair pair;
  if (!pair.Open())
    return false;
  for (int fd : pair.fd) {
    const int limit = 2048;
    if (::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &limit, sizeof(limit)))
      return false;
  }
  Result peer = Result::kError;
  std::thread other([&] { peer = Run(pair.fd[1], 1, true); });
  const auto result = Run(pair.fd[0], 0, true);
  other.join();
  if (result != Result::kOk || peer != Result::kOk)
    return false;

  std::array<std::uint8_t, 8> rx{};
  const auto now = Clock::now();
  if (Exchange(pair.fd[0], {}, rx, now + 2ms) != Result::kTimeout)
    return false;
  if (::write(pair.fd[1], "abc", 3) != 3 || ::shutdown(pair.fd[1], SHUT_WR))
    return false;
  if (Exchange(pair.fd[0], {}, rx, Clock::now() + 1s) != Result::kClosed)
    return false;

  // Correct size and direction, wrong ordinal.
  Pair stale;
  if (!stale.Open())
    return false;
  std::array<std::uint8_t, 4096> payload{};
  Fill(payload, 1, 17);
  if (::write(stale.fd[1], payload.data(), payload.size()) !=
      static_cast<ssize_t>(payload.size()))
    return false;
  if (Run(stale.fd[0], 0, true) != Result::kMismatch)
    return false;
  Pair same_rank;
  if (!same_rank.Open())
    return false;
  Fill(payload, 0, 0);
  if (::write(same_rank.fd[1], payload.data(), payload.size()) !=
      static_cast<ssize_t>(payload.size()))
    return false;
  return Run(same_rank.fd[0], 0, true) == Result::kMismatch;
}

bool Endpoint(std::string_view path) {
  constexpr std::string_view prefix = "/dev/tbstream";
  return path.starts_with(prefix) && path.size() > prefix.size() &&
         path.find_first_not_of("0123456789", prefix.size()) ==
             std::string_view::npos;
}
}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  if (argc == 2 && std::string_view(argv[1]) == "--self-test")
    return SelfTest() ? 0 : 1;
  if (argc != 3 ||
      (std::string_view(argv[1]) != "0" && std::string_view(argv[1]) != "1") ||
      !Endpoint(argv[2])) {
    std::fprintf(stderr, "usage: %s --self-test | {0|1} /dev/tbstreamN\n",
                 argv[0]);
    return 2;
  }
  const int fd = ::open(argv[2], O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    std::perror("open USB4STREAM");
    return 1;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISCHR(st.st_mode)) {
    std::fprintf(stderr, "expected a USB4STREAM character device\n");
    ::close(fd);
    return 1;
  }
  const auto result = Run(fd, argv[1][0] == '1' ? 1U : 0U, false);
  ::close(fd);
  return result == Result::kOk ? 0 : 1;
}
