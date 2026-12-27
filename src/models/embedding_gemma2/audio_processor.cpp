#include "audio_processor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace gufo::models::embedding_gemma2 {
namespace {
constexpr std::size_t kFft = 512;
constexpr std::size_t kFrame = 320;
constexpr std::size_t kHop = 160;

struct Frontend {
  std::array<float, kFrame> window{};
  std::array<std::array<double, kAudioMelBins>, kFft / 2 + 1> filters{};
  // The bands [first, last) of a frequency that have a weight. The others add
  // zero to their band.
  struct Bands {
    std::size_t first{0}, last{0};
  };
  std::array<Bands, kFft / 2 + 1> bands{};
  std::array<std::complex<double>, kFft / 2> roots{};
  // The place of each sample in the bit-reversed input of the transform.
  std::array<std::uint16_t, kFft> places{};
  Frontend() {
    for (std::size_t i = 0; i < kFft; ++i)
      for (std::size_t bit = 1; bit < kFft; bit *= 2)
        places[i] = static_cast<std::uint16_t>(places[i] * 2 + (i / bit) % 2);
    for (std::size_t i = 0; i < kFrame; ++i)
      window[i] = static_cast<float>(
          0.5 - 0.5 * std::cos(2 * std::numbers::pi * i / kFrame));
    for (std::size_t i = 0; i < roots.size(); ++i)
      roots[i] = std::polar(1.0, -2 * std::numbers::pi * i / kFft);
    std::array<double, kAudioMelBins + 2> edges{};
    const double max_mel = 2595.0 * std::log10(1.0 + 8000.0 / 700.0);
    for (std::size_t i = 0; i < edges.size(); ++i)
      edges[i] =
          700.0 *
          (std::pow(10.0, max_mel * i / (kAudioMelBins + 1) / 2595.0) - 1.0);
    for (std::size_t f = 0; f < filters.size(); ++f) {
      const double hz = 8000.0 * f / (filters.size() - 1);
      for (std::size_t m = 0; m < kAudioMelBins; ++m)
        filters[f][m] = std::max(
            0.0, std::min((hz - edges[m]) / (edges[m + 1] - edges[m]),
                          (edges[m + 2] - hz) / (edges[m + 2] - edges[m + 1])));
      const auto weighted = [](double weight) { return weight != 0.0; };
      const auto& row = filters[f];
      const auto first = std::ranges::find_if(row, weighted);
      const auto last = std::find_if(row.rbegin(), row.rend(), weighted).base();
      if (first != row.end())
        bands[f] = {static_cast<std::size_t>(first - row.begin()),
                    static_cast<std::size_t>(last - row.begin())};
    }
  }
};

// Eight frames are transformed side by side, one in each lane.
constexpr std::size_t kLanes = 8;
using Lanes = double __attribute__((vector_size(kLanes * sizeof(double))));

struct Complex {
  Lanes real, imag;
};

[[gnu::always_inline]] inline void Rotate(Complex& x,
                                          std::complex<double> root) {
  const Lanes real = x.real * root.real() - x.imag * root.imag();
  x.imag = x.real * root.imag() + x.imag * root.real();
  x.real = real;
}
// a, b = a + b, a - b
[[gnu::always_inline]] inline void Butterfly(Complex& a, Complex& b) {
  const Complex sum{a.real + b.real, a.imag + b.imag};
  b = {a.real - b.real, a.imag - b.imag};
  a = sum;
}

// The radix-2 transform of real samples, which are in bit-reversed order. Two
// rounds share a pass over the data, and the last one leaves out the upper half
// of the spectrum; neither changes a bit of the rest.
[[gnu::always_inline]] inline void Transform(
    const std::array<std::complex<double>, kFft / 2>& roots, Complex* x) {
  for (std::size_t i = 0; i < kFft; i += 4) {
    const Lanes a = x[i].real + x[i + 1].real, b = x[i].real - x[i + 1].real;
    const Lanes c = x[i + 2].real + x[i + 3].real;
    Complex d{x[i + 2].real - x[i + 3].real, Lanes{}};
    d.imag = d.real * roots[kFft / 4].imag();
    d.real = d.real * roots[kFft / 4].real();
    x[i] = {a + c, Lanes{}};
    x[i + 1] = {b + d.real, d.imag};
    x[i + 2] = {a - c, Lanes{}};
    x[i + 3] = {b - d.real, -d.imag};
  }
  for (std::size_t half = 4; half < kFft / 2; half *= 4) {
    for (std::size_t begin = 0; begin < kFft; begin += 4 * half) {
      for (std::size_t j = 0; j < half; ++j) {
        Complex* const at = x + begin + j;
        Complex a = at[0], b = at[half], c = at[2 * half], d = at[3 * half];
        const std::size_t step = kFft / (4 * half);
        Rotate(b, roots[2 * j * step]);
        Rotate(d, roots[2 * j * step]);
        Butterfly(a, b);
        Butterfly(c, d);
        Rotate(c, roots[j * step]);
        Rotate(d, roots[(j + half) * step]);
        Butterfly(a, c);
        Butterfly(b, d);
        at[0] = a;
        at[half] = b;
        at[2 * half] = c;
        at[3 * half] = d;
      }
    }
  }
  for (std::size_t j = 0; j < kFft / 2; ++j) {
    Complex odd = x[j + kFft / 2];
    Rotate(odd, roots[j]);
    if (j == 0)
      x[kFft / 2] = {x[0].real - odd.real, x[0].imag - odd.imag};
    x[j] = {x[j].real + odd.real, x[j].imag + odd.imag};
  }
}

// |x| without the scaling that std::hypot() has for extreme numbers. The root
// of the rounded squares is corrected by its own error (Borges, "An improved
// algorithm for hypot(a,b)"), as glibc does.
[[gnu::always_inline]] inline void Magnitude(const Complex& x,
                                             Lanes& magnitude) {
  for (std::size_t lane = 0; lane < kLanes; ++lane) {
    const double real = std::abs(x.real[lane]), imag = std::abs(x.imag[lane]);
    const double a = real < imag ? imag : real, b = real < imag ? real : imag;
    const double root = std::sqrt(a * a + b * b);
    const double near = root - b, far = root - a;
    const double near_error =
        a * (2.0 * near - a) + (near - 2.0 * (a - b)) * near;
    const double far_error =
        2.0 * far * (a - 2.0 * b) + ((4.0 * far - b) * b + far * far);
    const double error = root <= 2.0 * b ? near_error : far_error;
    // Only a root of zero has no quotient.
    const double sum = a + b, corrected = root - error / (2.0 * root);
    magnitude[lane] = b <= a * 0x1p-54 ? sum : corrected;
  }
}

// The arrays Analyze works in. They are not on its stack: clang for Windows
// places them there 8 bytes off the alignment that its vector stores need.
struct Room {
  std::array<Complex, kFft> spectrum;
  std::array<Lanes, kAudioMelBins> mel;
};

// The features of up to eight frames from `first` on.
[[gnu::always_inline]] inline void Analyze(const Frontend& frontend,
                                           std::span<const float> waveform,
                                           std::size_t first,
                                           std::size_t frames, Room& room,
                                           float* features) {
  auto& [spectrum, mel] = room;
  for (std::size_t j = 0; j < kFft; ++j) {
    Lanes& samples = spectrum[frontend.places[j]].real;
    samples = Lanes{};
    for (std::size_t lane = 0; j < kFrame && lane < frames; ++lane) {
      // The first frame begins half a window before the waveform.
      const std::size_t sample = (first + lane) * kHop + j - kFrame / 2;
      // NumPy multiplies two float32 arrays before its float64 FFT.
      if (sample < waveform.size())
        samples[lane] =
            static_cast<double>(waveform[sample] * frontend.window[j]);
    }
  }
  Transform(frontend.roots, spectrum.data());
  mel.fill(Lanes{});
  for (std::size_t f = 0; f <= kFft / 2; ++f) {
    Lanes magnitude;
    Magnitude(spectrum[f], magnitude);
    const auto [begin, end] = frontend.bands[f];
    for (std::size_t m = begin; m < end; ++m)
      mel[m] += magnitude * frontend.filters[f][m];
  }
  for (std::size_t lane = 0; lane < frames; ++lane)
    for (std::size_t m = 0; m < kAudioMelBins; ++m)
      features[lane * kAudioMelBins + m] =
          static_cast<float>(std::log(mel[m][lane] + 0.001));
}

#if defined(__x86_64__)
// The same operations, and so the same features, in fewer instructions.
__attribute__((target("avx512f"))) void AnalyzeAvx512(
    const Frontend& frontend, std::span<const float> waveform,
    std::size_t first, std::size_t frames, Room& room, float* features) {
  Analyze(frontend, waveform, first, frames, room, features);
}
#endif
void AnalyzeAny(const Frontend& frontend, std::span<const float> waveform,
                std::size_t first, std::size_t frames, Room& room,
                float* features) {
  Analyze(frontend, waveform, first, frames, room, features);
}
}  // namespace

std::size_t AudioFeatures::soft_tokens() const noexcept {
  std::size_t count = 0;
  // Each stride-2 convolution slices the mask [::2].
  for (std::size_t i = 0; i < mask.size(); i += 4)
    count += mask[i] != 0;
  return count;
}

bool ValidateAudioProcessor(const std::string& model_dir, std::string* error) {
  std::ifstream file(std::filesystem::path(model_dir) /
                     "processor_config.json");
  std::ostringstream contents;
  contents << file.rdbuf();
  try {
    const auto root = json::parse(contents.str());
    const auto* config = root.find("feature_extractor");
    const auto flag = [&](const char* name, bool expected) {
      const auto* value = config ? config->find(name) : nullptr;
      return value && value->is_bool() && value->as_bool() == expected;
    };
    const auto null = [&](const char* name) {
      const auto* value = config ? config->find(name) : nullptr;
      return value && value->is_null();
    };
    if (config && config->is_object() &&
        config->member_str("feature_extractor_type") ==
            "Gemma4AudioFeatureExtractor" &&
        config->member_size("sampling_rate") == kAudioSampleRate &&
        config->member_size("feature_size") == kAudioMelBins &&
        config->member_size("frame_length") == kFrame &&
        config->member_size("hop_length") == kHop &&
        config->member_size("fft_length") == kFft &&
        config->member_double("min_frequency", -1) == 0 &&
        config->member_double("max_frequency") == 8000 &&
        config->member_double("mel_floor") == 0.001 &&
        config->member_double("dither", -1) == 0 &&
        config->member_double("preemphasis", -1) == 0 &&
        config->member_double("input_scale_factor") == 1 &&
        config->member_double("padding_value", -1) == 0 &&
        config->member_str("padding_side") == "right" &&
        flag("fft_overdrive", false) && flag("preemphasis_htk_flavor", true) &&
        flag("return_attention_mask", true) && null("per_bin_mean") &&
        null("per_bin_stddev"))
      return true;
  } catch (const std::exception&) {
  }
  if (error)
    *error =
        "embedding_gemma2: unsupported or missing audio processor "
        "configuration";
  return false;
}

AudioFeatures ProcessAudio(std::span<const float> waveform,
                           std::size_t padding_samples,
                           const std::function<bool()>& is_cancelled) {
  if (waveform.empty() || waveform.size() > kMaxAudioSamples ||
      padding_samples > kMaxAudioSamples ||
      !std::ranges::all_of(waveform, [](float x) { return std::isfinite(x); }))
    throw std::invalid_argument(
        "embedding audio must contain 1 to 480000 finite 16-kHz samples");
  const std::size_t padded =
      (std::max(waveform.size(), padding_samples) + 127) / 128 * 128;
  // The official unfold consumes frame_length+1 samples, even with zero
  // preemphasis. Its last sample decides the frame mask but is not FFT input.
  const std::size_t frames =
      padded + kFrame / 2 < kFrame + 1
          ? 0
          : (padded + kFrame / 2 - kFrame - 1) / kHop + 1;
  AudioFeatures result;
  result.values.resize(frames * kAudioMelBins, 0);
  result.mask.resize(frames, 0);
  static const Frontend frontend;
  auto* analyze = AnalyzeAny;
#if defined(__x86_64__)
  if (__builtin_cpu_supports("avx512f"))
    analyze = AnalyzeAvx512;
#endif
  // Frames whose centre lies in the waveform; the others stay zero.
  const std::size_t valid =
      std::min(frames, (waveform.size() + kHop - 1 - kFrame / 2) / kHop);
  std::fill_n(result.mask.begin(), valid, 1);
  const auto room = std::make_unique<Room>();
  for (std::size_t first = 0; first < valid; first += kLanes) {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("embedding audio preprocessing cancelled");
    analyze(frontend, waveform, first, std::min(kLanes, valid - first), *room,
            result.values.data() + first * kAudioMelBins);
  }
  return result;
}
}  // namespace gufo::models::embedding_gemma2
