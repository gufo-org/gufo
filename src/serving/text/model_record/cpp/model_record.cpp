#include "src/serving/text/model_record/cpp/model_record.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>

#include "src/serving/text/reasoning_abi.hpp"

namespace gufo::server {
namespace {

GufoModelBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

GufoChatSampling ToC(const sampling::SamplingConfig& config) {
  return {
      .set = GUFO_CHAT_SET_TEMPERATURE | GUFO_CHAT_SET_TOP_K |
             GUFO_CHAT_SET_TOP_P | GUFO_CHAT_SET_MIN_P |
             GUFO_CHAT_SET_MIN_KEEP | GUFO_CHAT_SET_SEED |
             GUFO_CHAT_SET_REPEAT_PENALTY | GUFO_CHAT_SET_REPEAT_LAST_N |
             GUFO_CHAT_SET_FREQUENCY_PENALTY | GUFO_CHAT_SET_PRESENCE_PENALTY,
      .temperature = config.temperature,
      .top_p = config.top_p,
      .min_p = config.min_p,
      .repeat_penalty = config.repeat_penalty,
      .frequency_penalty = config.frequency_penalty,
      .presence_penalty = config.presence_penalty,
      .top_k = config.top_k,
      .min_keep = config.min_keep,
      .repeat_last_n = config.repeat_last_n,
      .seed = config.seed,
  };
}

}  // namespace

ModelRecord::ModelRecord(const Facts& facts) {
  std::vector<GufoModelBytes> names;
  names.reserve(facts.names.size());
  std::ranges::transform(facts.names, std::back_inserter(names), Bytes);
  const GufoModelFacts copied{
      .names = names.data(),
      .names_len = names.size(),
      .path = Bytes(facts.path),
      .version = Bytes(facts.version),
      .ftype = Bytes(facts.ftype),
      .settings =
          {
              .context = facts.context,
              .images = facts.images,
              .lora_count = facts.lora_count,
              .max_tokens = facts.max_tokens,
              .reasoning = server::ToC(facts.reasoning),
              .sampling = {ToC(facts.sampling[0]), ToC(facts.sampling[1]),
                           ToC(facts.sampling[2])},
          },
  };
  const GufoModelRecord* record = gufo_model_record_new(&copied);
  if (record == nullptr)
    throw std::runtime_error("the record of the served model was not made");
  record_ = {record, gufo_model_record_release};
}

std::string_view ModelRecord::name() const {
  const auto name = gufo_model_record_name(record_.get());
  return {reinterpret_cast<const char*>(name.data), name.len};
}

bool ModelRecord::Serves(std::string_view name) const {
  return gufo_model_record_serves(record_.get(), Bytes(name)) == 1;
}

const GufoModelSettings& ModelRecord::settings() const {
  return *gufo_model_record_settings(record_.get());
}

const GufoModelRecord* ModelRecord::Share() const {
  gufo_model_record_retain(record_.get());
  return record_.get();
}

}  // namespace gufo::server
