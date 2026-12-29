#include "src/serving/text/text_lora.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <sstream>

#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/lora/lora_leases.hpp"
#include "src/runtime/lora/text_adapter.hpp"

namespace gufo::server {
namespace {
void Append32(std::vector<std::uint8_t>& bytes, std::uint32_t word) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    bytes.push_back(static_cast<std::uint8_t>(word >> shift));
}
}  // namespace

TextLoraRegistry::TextLoraRegistry(ext::TextModelRunner& runner,
                                   const ext::TextLoraOptions& options) {
  if (options.files.empty())
    return;
  auto* capability = runner.TextLora();
  if (!capability)
    throw std::invalid_argument(
        options.files.front().path +
        (options.files.front().kind == ext::TextAdapterKind::kLora
             ? ": runner does not support text LoRA"
             : ": runner does not support steering vectors"));
  std::vector<ext::TextLoraScale> scales;
  for (const auto& file : options.files) {
    const bool steering = file.kind != ext::TextAdapterKind::kLora;
    auto registered = steering
                          ? capability->RegisterSteering(file.path, file.kind)
                          : capability->Register(file.path);
    if (!registered.handle || registered.fingerprint.size() != 64 ||
        registered.fingerprint.find_first_not_of("0123456789abcdef") !=
            std::string::npos ||
        registered.kind != file.kind || registered.ranks.empty() != steering ||
        !std::isfinite(registered.alpha) ||
        std::ranges::any_of(registered.ranks, [](auto r) {
          return r < 1 || r > lora::kTextLoraMaxRank;
        }))
      throw std::invalid_argument(
          file.path + (steering ? ": invalid steering vector registration"
                                : ": invalid text LoRA registration"));
    for (const auto& warning : registered.warnings)
      Logger::Warn("lora", "event=adapter_warning path=" + file.path +
                               " detail=" + warning);
    scales.push_back(
        {entries_.size(), options.init_without_apply ? 0.0f : file.scale});
    entries_.push_back({file.path, std::move(registered)});
  }
  defaults_ = Resolve(scales);
  crypto::Sha256Hasher identity;
  constexpr std::string_view kDomain = "gufo-tp-lora-v1\n";
  identity.Update({reinterpret_cast<const std::uint8_t*>(kDomain.data()),
                   kDomain.size()});
  std::vector<std::uint8_t> words;
  Append32(words, static_cast<std::uint32_t>(entries_.size()));
  identity.Update(words);
  for (std::size_t id = 0; id < entries_.size(); ++id) {
    const auto& reg = entries_[id].registration;
    const float scale = scales[id].scale == 0.0f ? 0.0f : scales[id].scale;
    words.clear();
    Append32(words, static_cast<std::uint32_t>(reg.kind));
    Append32(words, std::bit_cast<std::uint32_t>(scale));
    identity.Update(words);
    identity.Update(
        {reinterpret_cast<const std::uint8_t*>(reg.fingerprint.data()),
         reg.fingerprint.size()});
  }
  startup_identity_ = identity.Finish();
  // Log only once every initial scale is accepted.
  for (const auto& [id, scale] : scales) {
    const auto& [path, reg] = entries_[id];
    std::ostringstream line;
    line << "event=adapter_registered id=" << id << " path=" << path << " kind="
         << (reg.kind == ext::TextAdapterKind::kLora ? "lora"
             : reg.kind == ext::TextAdapterKind::kSteeringAblation
                 ? "steering steering=ablation"
                 : "steering steering=addition")
         << " fingerprint=" << reg.fingerprint << " ranks=";
    if (!reg.ranks.empty()) {
      const auto [low, high] = std::ranges::minmax(reg.ranks);
      line << low << '-' << high;
    }
    line << " alpha=" << reg.alpha << " scale=" << scale
         << " task=" << reg.task_name;
    Logger::Info("lora", line.str());
  }
}

LoraSnapshot TextLoraRegistry::Resolve(
    std::span<const ext::TextLoraScale> input) const {
  if (input.size() > entries_.size())
    throw std::invalid_argument("lora entry " +
                                std::to_string(entries_.size()) +
                                ": list exceeds registered adapter count");
  if (entries_.empty())
    return {};
  // Keep the original index for errors after reordering by registry ID.
  std::vector<std::size_t> ordered(entries_.size(), input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    auto [id, scale] = input[i];
    const auto reject = [&](std::string_view reason) {
      throw std::invalid_argument("lora entry " + std::to_string(i) + ": " +
                                  std::string(reason));
    };
    if (id >= entries_.size())
      reject("unknown id");
    if (ordered[id] != input.size())
      reject("duplicate id");
    if (!std::isfinite(scale))
      reject("scale must be finite");
    ordered[id] = i;
  }
  auto snapshot = std::make_shared<ResolvedLora>();
  // Include explicit stock in the same group. With several registrations
  // stock must never bridge two otherwise incompatible adapters.
  if (entries_.size() == 1) {
    const auto& reg = entries_.front().registration;
    if (reg.mixed_decode)
      snapshot->decode_group = reg.handle;
  }
  std::shared_ptr<ext::TextLoraSelection> terms;
  for (std::size_t id = 0; id < ordered.size(); ++id) {
    if (ordered[id] == input.size())
      continue;
    const float scale = input[ordered[id]].scale;
    if (scale == 0)
      continue;
    const auto& reg = entries_[id].registration;
    if (!terms)
      terms = std::make_shared<ext::TextLoraSelection>();
    auto& term = terms->emplace_back(ext::TextLoraTerm{reg.handle, scale, {}});
    // A steering term's coefficient is its scale; LoRA ranks are empty.
    try {
      for (auto rank : reg.ranks)
        term.multipliers.push_back(
            lora::TextLoraMultiplier(scale, reg.alpha, rank));
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument("lora entry " + std::to_string(ordered[id]) +
                                  " (id " + std::to_string(id) +
                                  "): " + e.what());
    }
    snapshot->scales.push_back({id, scale});
    snapshot->identity.insert(snapshot->identity.end(), reg.fingerprint.begin(),
                              reg.fingerprint.end());
    Append32(snapshot->identity, std::bit_cast<std::uint32_t>(scale));
  }
  snapshot->terms = std::move(terms);
  return snapshot;
}
LoraSnapshot TextLoraRegistry::Admit(
    std::span<const ext::TextLoraScale> input) const {
  if (!input.empty())
    return Resolve(input);
  if (entries_.empty())
    return {};
  std::lock_guard lock(mutex_);
  return defaults_;
}
LoraSnapshot TextLoraRegistry::ResolveExplicit(
    std::span<const ext::TextLoraScale> input) const {
  return Resolve(input);
}
void TextLoraRegistry::Replace(std::span<const ext::TextLoraScale> input) {
  auto next = Resolve(input);
  std::lock_guard lock(mutex_);
  defaults_ = std::move(next);
}
std::vector<LoraListing> TextLoraRegistry::List() const {
  auto defaults = Admit({});
  std::vector<LoraListing> list;
  for (const auto& [path, reg] : entries_)
    list.push_back(
        {list.size(), path, 0, reg.task_name, reg.prompt_prefix, reg.kind});
  if (defaults)
    for (auto [id, scale] : defaults->scales)
      list[id].scale = scale;
  return list;
}
bool RequestLora::Compatible(const RequestLora& other) const {
  return selection_ == other.selection_ ||
         (selection_ && other.selection_ &&
          selection_->scales == other.selection_->scales);
}

void RequestLora::Install(ext::TextModelRunner& runner,
                          ext::TextRunnerState& state) const {
  // A request without a snapshot is stock too: clear any selection an earlier
  // request left on the reused state.
  if (auto* capability = runner.TextLora())
    capability->Install(state, selection_ ? selection_->terms : nullptr);
}

RequestLora::RequestLora(LoraSnapshot selection,
                         const ext::TextPromptContext* context)
    : selection_(std::move(selection)) {
  if (!selection_ || !selection_->terms)
    return;
  const auto tag = hip::PlanTags(*selection_->terms).cache;
  auto hash = [&](std::span<const std::uint8_t> original) {
    crypto::Sha256Hasher hasher;
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size()});
    std::array<std::uint8_t, 8> length{};
    for (unsigned i = 0; i < 8; ++i)
      length[i] =
          static_cast<std::uint8_t>(std::uint64_t(original.size()) >> (8 * i));
    hasher.Update(length);
    hasher.Update(original);
    hasher.Update(selection_->identity);
    auto digest = hasher.Finish();
    return std::vector<std::uint8_t>(digest.begin(), digest.end());
  };
  auto view = std::make_shared<LoraCacheInputs>();
  view->selection = hash({});
  view->cache_identity =
      context ? hash(context->cache_identity) : view->selection;
  if (context)
    for (const auto& p : context->cache_prefixes)
      view->cache_prefixes.push_back({p.token_count, hash(p.identity)});
  inputs_ = std::move(view);
}
}  // namespace gufo::server
