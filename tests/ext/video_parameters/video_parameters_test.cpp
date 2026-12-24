#include "src/ext/video_parameters/cpp/video_parameters.hpp"

#include <iostream>
#include <vector>

#include "src/ext/video.hpp"

namespace {

bool SameAfterLending(const gufo::ext::VideoParameters& a) {
  const auto b =
      gufo::ext::ReadVideoParameters(gufo::ext::LendVideoParameters(a));
  return a.preset == b.preset && a.internal_width == b.internal_width &&
         a.internal_height == b.internal_height &&
         a.output_width == b.output_width &&
         a.output_height == b.output_height && a.frames == b.frames &&
         a.evaluations == b.evaluations && a.active_blocks == b.active_blocks &&
         a.reuse_interval == b.reuse_interval &&
         a.row_parallel_attention == b.row_parallel_attention &&
         a.decode_audio == b.decode_audio && a.mux == b.mux &&
         a.selected_frames == b.selected_frames;
}

}  // namespace

int main() {
  const std::vector<gufo::ext::VideoParameters> cases = {
      {},
      {.preset = "development-256",
       .internal_width = 1,
       .internal_height = 2,
       .output_width = 3,
       .output_height = 4,
       .frames = 5,
       .evaluations = 6,
       .active_blocks = 7,
       .reuse_interval = 8,
       .row_parallel_attention = false,
       .decode_audio = true,
       .mux = false,
       .selected_frames = {0, 11, 21}},
  };
  for (const auto& parameters : cases) {
    if (!SameAfterLending(parameters)) {
      std::cerr << "FAIL: a value is lost on the way to Rust and back\n";
      return 1;
    }
  }
  std::cout << "PASS: every video parameter crosses to Rust and back\n";
  return 0;
}
