#include "src/serving/program/model/cpp/interrupt.hpp"

#include <csignal>

namespace gufo::cli {
namespace {

volatile std::sig_atomic_t g_interrupted = 0;  // NOLINT

void HandleInterrupt(int) {
  g_interrupted = 1;
}

}  // namespace

void CatchInterrupt(bool on) noexcept {
  static void (*previous)(int) = SIG_DFL;
  if (on) {
    g_interrupted = 0;
    previous = std::signal(SIGINT, HandleInterrupt);
  } else {
    (void)std::signal(SIGINT, previous);
  }
}

bool Interrupted() noexcept {
  return g_interrupted != 0;
}

}  // namespace gufo::cli
