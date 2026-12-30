#pragma once
#include <array>
#include <mutex>

#include "gufo/ext/text.hpp"

namespace gufo::server {

struct ResolvedLora {
  std::vector<ext::TextLoraScale> scales;
  std::shared_ptr<const ext::TextLoraSelection> terms;
  std::vector<std::uint8_t> identity;
  std::shared_ptr<const ext::TextLoraHandle> decode_group;
};
using LoraSnapshot = std::shared_ptr<const ResolvedLora>;

struct LoraListing {
  std::size_t id;
  std::string path;
  float scale;
  std::string task_name, prompt_prefix;
  ext::TextAdapterKind kind{ext::TextAdapterKind::kLora};
};

class TextLoraRegistry {
public:
  TextLoraRegistry(ext::TextModelRunner&, const ext::TextLoraOptions&);
  std::size_t size() const { return entries_.size(); }
  LoraSnapshot Admit(std::span<const ext::TextLoraScale>) const;
  // Resolves an explicit per-request selection without falling back to the
  // registry's mutable defaults (an empty span resolves to stock).
  LoraSnapshot ResolveExplicit(std::span<const ext::TextLoraScale>) const;
  void Replace(std::span<const ext::TextLoraScale>);
  std::vector<LoraListing> List() const;
  // SHA-256 digest of registered adapters' count, order, kinds, content
  // fingerprints and initial scales (all zeros when no adapters are loaded).
  [[nodiscard]] const std::array<std::uint8_t, 32>& StartupIdentity()
      const noexcept {
    return startup_identity_;
  }

private:
  LoraSnapshot Resolve(std::span<const ext::TextLoraScale>) const;
  struct Entry {
    std::string path;
    ext::TextLoraRegistration registration;
  };
  std::vector<Entry> entries_;
  std::array<std::uint8_t, 32> startup_identity_{};
  mutable std::mutex mutex_;
  LoraSnapshot defaults_;
};

// An adapted request's cache inputs (RequestLora::Inputs): the model context's
// input identities hashed with the selection, and the selection, which names
// the request's cache partition (ComponentTextCache).
struct LoraCacheInputs final : ext::TextPromptContext {
  std::vector<std::uint8_t> selection;
};
// The selection of cache inputs, empty for stock ones.
inline std::span<const std::uint8_t> SelectionOf(
    const ext::TextPromptContext* inputs) {
  const auto* adapted = dynamic_cast<const LoraCacheInputs*>(inputs);
  return adapted ? std::span<const std::uint8_t>(adapted->selection)
                 : std::span<const std::uint8_t>{};
}

// Construct once at admission. Keep the host's cache inputs beside the model
// context, whose concrete type and prefill boundaries belong to the provider.
class RequestLora {
public:
  RequestLora() = default;
  RequestLora(LoraSnapshot selection, const ext::TextPromptContext* context);
  const ext::TextPromptContext* Inputs(
      const ext::TextPromptContext* original) const {
    return inputs_ ? inputs_.get() : original;
  }
  void Install(ext::TextModelRunner&, ext::TextRunnerState&) const;
  bool active() const { return bool(inputs_); }
  bool Compatible(const RequestLora& other) const;
  bool DecodeCompatible(const RequestLora& other) const {
    if (selection_ && other.selection_ &&
        (selection_->decode_group || other.selection_->decode_group))
      return selection_->decode_group == other.selection_->decode_group;
    return Compatible(other);
  }
  // The cache input identity of the selection alone, empty without one: a
  // prompt's without other inputs, and every boundary's before the first
  // input with its own identity.
  const std::vector<std::uint8_t>& Selection() const {
    static const std::vector<std::uint8_t> stock;
    return inputs_ ? inputs_->selection : stock;
  }
  [[nodiscard]] std::span<const ext::TextLoraScale> Scales() const noexcept {
    return selection_ ? std::span<const ext::TextLoraScale>(selection_->scales)
                      : std::span<const ext::TextLoraScale>{};
  }

private:
  LoraSnapshot selection_;
  std::shared_ptr<const LoraCacheInputs> inputs_;
};
}  // namespace gufo::server
