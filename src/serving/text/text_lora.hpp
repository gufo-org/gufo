#pragma once
#include <mutex>

#include "gufo/ext/text.hpp"

namespace gufo::server {

struct ResolvedLora {
  std::vector<ext::TextLoraScale> scales;
  std::shared_ptr<const ext::TextLoraSelection> terms;
  std::vector<std::uint8_t> identity;
};
using LoraSnapshot = std::shared_ptr<const ResolvedLora>;

struct LoraListing {
  std::size_t id;
  std::string path;
  float scale;
  std::string task_name, prompt_prefix;
};

class TextLoraRegistry {
public:
  TextLoraRegistry(ext::TextModelRunner&, const ext::TextLoraOptions&);
  std::size_t size() const { return entries_.size(); }
  LoraSnapshot Admit(std::span<const ext::TextLoraScale>) const;
  void Replace(std::span<const ext::TextLoraScale>);
  std::vector<LoraListing> List() const;

private:
  LoraSnapshot Resolve(std::span<const ext::TextLoraScale>) const;
  struct Entry {
    std::string path;
    ext::TextLoraRegistration registration;
  };
  std::vector<Entry> entries_;
  mutable std::mutex mutex_;
  LoraSnapshot defaults_;
};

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

private:
  LoraSnapshot selection_;
  std::shared_ptr<const ext::TextPromptContext> inputs_;
};
}  // namespace gufo::server
