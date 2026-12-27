// Compares prompts in a shared pass with each prompt alone, bit for bit:
//
//   clef_2_pack_check MODEL.gguf [MMPROJ.gguf|- [TOKENS.json]]
//
// TOKENS.json is an object with `input_ids`; without it the tokens are a fixed
// pseudorandom sequence. Every group runs in every rotation, forwards and
// backwards, so members change their place, their neighbours and their
// alignment. With the projector some members hold an image.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <compare>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <gufo/ext/families/qwen/models/flash_next/model.hpp>
#include <gufo/ext/families/qwen/models/flash_next/stages.hpp>
#include <gufo/ext/families/qwen/models/flash_next/weight_source.hpp>
#include <gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp>
#include <gufo/ext/families/qwen/vision/encoder.hpp>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace gufo::models;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kSessions = 8;

double Milliseconds(Clock::time_point from) {
  return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

qwen4exp::HiddenSink Into(std::vector<float>* out) {
  return [out](const qwen4exp::HiddenRows& rows, std::string*) {
    const auto old = out->size();
    out->resize(old + std::size_t{rows.rows} * rows.width);
    auto* stream = static_cast<hipStream_t>(rows.stream);
    return hipMemcpyAsync(out->data() + old, rows.data,
                          (out->size() - old) * sizeof(float),
                          hipMemcpyDeviceToHost, stream) == hipSuccess &&
           hipStreamSynchronize(stream) == hipSuccess;
  };
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: clef_2_pack_check MODEL.gguf [MMPROJ.gguf|- "
                 "[TOKENS.json]]\n";
    return 2;
  }
  std::vector<std::int32_t> tokens;
  if (argc > 3) {
    std::ifstream input(argv[3]);
    const auto document = gufo::json::parse(
        std::string(std::istreambuf_iterator<char>(input), {}));
    for (const auto& id : document.find("input_ids")->items())
      tokens.push_back(static_cast<std::int32_t>(id.as_size()));
  }
  for (std::uint32_t state = 1; tokens.size() < 8192;) {
    state = state * 1664525U + 1013904223U;
    tokens.push_back(static_cast<std::int32_t>((state >> 8) % 100000));
  }
  const std::string projector =
      argc > 2 && std::string(argv[2]) != "-" ? argv[2] : "";
  std::string error;
  constexpr std::uint32_t kContext = 4097;
  const auto model = qwen4exp::Model::Load(
      argv[1],
      qwen4exp::ModelOptions{.max_context = kContext,
                             .vision_model_path = projector,
                             .traits = &qwen4_35b_a3b::Traits(),
                             .ops = &qwen4_35b_a3b::rocm::Ops()},
      nullptr,
      gufo::ext::qwen::qwen4exp::CreateGgufWeightSource("Clef-2", "clef2"),
      &error);
  if (!model) {
    std::cerr << "failed: " << error << '\n';
    return 1;
  }
  if (!model->CanPack()) {
    std::cout << "SKIP: this model's experts do not allow shared passes\n";
    return 77;
  }
  std::vector<std::unique_ptr<qwen4exp::Session>> sessions;
  for (std::size_t i = 0; i < kSessions; ++i) {
    sessions.push_back(model->CreateSession(
        gufo::core::SessionMode::kAutoregressive, kContext, &error));
    if (!sessions.back()) {
      std::cerr << "failed: " << error << '\n';
      return 1;
    }
  }

  if (!projector.empty())
    qwen::vision::PrepareForServing(model->VisionEncoder());

  // A slice of the token sequence, with an image in it when `side` is set.
  struct Member {
    std::size_t first;
    std::size_t length;
    std::uint32_t side{0};  ///< the image's height in merged patches
    auto operator<=>(const Member&) const = default;
  };
  constexpr std::uint32_t kImageOffset = 11;
  const auto prompt = [&](const Member& member) {
    std::vector<std::int32_t> out(
        tokens.begin() + static_cast<std::ptrdiff_t>(member.first),
        tokens.begin() +
            static_cast<std::ptrdiff_t>(member.first + member.length));
    std::fill_n(out.begin() + kImageOffset, member.side * (member.side + 1),
                qwen::vision::kImageToken);
    return out;
  };
  const auto set_image = [&](qwen4exp::Session& session, const Member& member) {
    if (member.side == 0) {
      session.ConfigureVision(nullptr);
      return;
    }
    constexpr auto kPixels =
        qwen::vision::kPatchSize * qwen::vision::kMergeSize;
    gufo::core::Image image;
    image.height = member.side * kPixels;
    image.width = (member.side + 1) * kPixels;
    image.pixels.resize(std::size_t{image.height} * image.width * 3);
    for (std::size_t i = 0; i < image.pixels.size(); ++i)
      image.pixels[i] =
          static_cast<std::uint8_t>((i * (member.first + 7)) >> 6);
    auto out = std::make_shared<qwen::vision::Prompt>();
    const qwen::vision::ImageGrid grid{kImageOffset, member.side,
                                       member.side + 1};
    const auto ids = prompt(member);
    out->tokens.assign(ids.begin(), ids.end());
    out->rope.images.push_back(grid);
    out->images.push_back(
        {std::make_shared<const gufo::core::Image>(std::move(image)),
         grid,
         {}});
    out->images.back().prefix_identity[0] =
        static_cast<std::uint8_t>(member.first / 100);
    out->encoder_identity = model->VisionEncoder()->identity();
    out->cache_identity.assign({static_cast<std::uint8_t>(member.first / 100)});
    session.ConfigureVision(std::move(out));
  };
  std::vector<std::vector<Member>> groups{
      {{0, 579}},
      {{0, 1}, {5, 2}, {9, 95}, {40, 96}, {90, 97}},
      {{0, 127}, {200, 128}, {400, 129}, {600, 8}, {700, 9}},
      {{0, 579}, {600, 579}, {1200, 579}, {1800, 579}},
      {{0, 579}, {600, 1023}, {1700, 1024}, {2800, 1025}},
      {{0, 2047}, {2100, 2048}},
      {{0, 2049}, {2100, 579}, {2700, 33}},
      {{0, 300},
       {300, 301},
       {700, 257},
       {1000, 255},
       {1300, 31},
       {1400, 513},
       {2000, 77},
       {2100, 640}},
  };
  if (!projector.empty()) {
    groups.push_back({{0, 579}, {600, 400, 9}, {1200, 97}, {1800, 700, 16}});
    groups.push_back({{600, 400, 9}, {1700, 400, 9}});
  }
  // The references come first: no pack has run before them.
  std::map<Member, std::vector<float>> alone;
  for (const auto& group : groups) {
    for (const auto& member : group) {
      const auto [entry, added] = alone.try_emplace(member);
      if (!added)
        continue;
      set_image(*sessions[0], member);
      if (!sessions[0]->Encode(prompt(member), Into(&entry->second), &error)) {
        std::cerr << "failed: " << error << '\n';
        return 1;
      }
    }
  }
  int failures = 0;
  const auto run = [&](const std::vector<Member>& group) {
    std::vector<std::vector<float>> rows(group.size());
    std::vector<qwen4exp::HiddenSink> sinks;
    for (auto& out : rows)
      sinks.push_back(Into(&out));
    std::vector<std::vector<std::int32_t>> prompts;
    std::vector<qwen4exp::Session::EncodeItem> items;
    for (std::size_t i = 0; i < group.size(); ++i) {
      set_image(*sessions[i], group[i]);
      prompts.push_back(prompt(group[i]));
      items.push_back({sessions[i].get(), prompts.back(), &sinks[i]});
    }
    if (!qwen4exp::Session::EncodePack(items, &error)) {
      std::cerr << "failed: " << error << '\n';
      ++failures;
      return;
    }
    for (const auto& item : items)
      failures += item.error.empty() ? 0 : 1;
    for (std::size_t i = 0; i < group.size(); ++i) {
      const auto& expected = alone.at(group[i]);
      const bool same = expected.size() == rows[i].size() &&
                        std::memcmp(expected.data(), rows[i].data(),
                                    rows[i].size() * sizeof(float)) == 0;
      if (same)
        continue;
      ++failures;
      std::size_t first = 0;
      while (first < rows[i].size() && first < expected.size() &&
             std::memcmp(&expected[first], &rows[i][first], sizeof(float)) == 0)
        ++first;
      std::cout << "DIFFERENT: member " << i << " of " << group.size()
                << ", length " << group[i].length << ", first at row "
                << first / 2048 << " column " << first % 2048 << '\n';
    }
  };
  std::size_t packs = 0;
  for (auto group : groups) {
    for (int direction = 0; direction < 2; ++direction) {
      for (std::size_t turn = 0; turn < group.size(); ++turn, ++packs) {
        run(group);
        std::ranges::rotate(group, group.begin() + 1);
      }
      std::ranges::reverse(group);
    }
  }
  // One member fails: its sink returns false or throws, or its request is
  // cancelled before the pass or within it. The others keep their bits, and
  // the same sessions then run together again.
  for (int fault = 0; fault < 4; ++fault, packs += 2) {
    const auto& group = groups[3];
    std::vector<std::vector<float>> rows(group.size());
    std::vector<qwen4exp::HiddenSink> sinks;
    for (auto& out : rows)
      sinks.push_back(Into(&out));
    int checks = 0;
    if (fault < 2)
      sinks[1] = [fault](const qwen4exp::HiddenRows&, std::string* message) {
        if (fault == 1)
          throw std::runtime_error("planted");
        *message = "planted";
        return false;
      };
    else
      sessions[1]->SetCancellationCheck(
          [&checks, fault] { return ++checks > (fault == 2 ? 0 : 20); });
    std::vector<std::vector<std::int32_t>> prompts;
    std::vector<qwen4exp::Session::EncodeItem> items;
    for (std::size_t i = 0; i < group.size(); ++i) {
      set_image(*sessions[i], group[i]);
      prompts.push_back(prompt(group[i]));
      items.push_back({sessions[i].get(), prompts.back(), &sinks[i]});
    }
    bool good = qwen4exp::Session::EncodePack(items, &error);
    for (std::size_t i = 0; i < group.size(); ++i)
      good = good &&
             (i == 1 ? !items[i].error.empty()
                     : items[i].error.empty() && rows[i] == alone.at(group[i]));
    good = good && (fault < 2 || rows[1].empty());
    if (!good) {
      ++failures;
      std::cout << "DIFFERENT: fault " << fault << ", " << items[1].error
                << '\n';
    }
    sessions[1]->SetCancellationCheck({});
    run(group);
  }
  std::cout << (failures == 0 ? "PASS" : "FAIL") << ": " << packs << " packs, "
            << failures << " differences\n";

  // Equal prompts, one after another against together.
  const qwen4exp::HiddenSink wait = [](const qwen4exp::HiddenRows& rows,
                                       std::string*) {
    return hipStreamSynchronize(static_cast<hipStream_t>(rows.stream)) ==
           hipSuccess;
  };
  for (auto& session : sessions)
    session->ConfigureVision(nullptr);
  // {prompts, length}: 579 tokens at every pack size, and longer ones.
  for (const auto& [count, length] :
       {std::pair<std::size_t, std::size_t>{2, 579},
        {3, 579},
        {4, 579},
        {7, 579},
        {4, 1000}}) {
    std::vector<std::vector<std::int32_t>> prompts;
    for (std::size_t i = 0; i < count; ++i)
      prompts.push_back(prompt({i * length, length}));
    for (int round = 0; round < 3; ++round) {
      auto start = Clock::now();
      for (std::size_t i = 0; i < count; ++i)
        if (!sessions[i]->Encode(prompts[i], wait, &error))
          ++failures;
      const double serial = Milliseconds(start);
      std::vector<qwen4exp::Session::EncodeItem> items;
      for (std::size_t i = 0; i < count; ++i)
        items.push_back({sessions[i].get(), prompts[i], &wait});
      start = Clock::now();
      if (!qwen4exp::Session::EncodePack(items, &error))
        ++failures;
      std::cout << count << " x " << length << ": one by one " << serial
                << " ms, together " << Milliseconds(start) << " ms\n";
    }
  }
  return failures == 0 ? 0 : 1;
}
