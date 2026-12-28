// Text LoRA registration for the NemoChonk trunk, target output head and
// input token embedding. The MTP draft head and embedding stay stock.
#include "src/models/nemochonk_nano/nemochonk_lora.hpp"

#include <algorithm>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/host_budget.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/nemochonk_lora_adapter.hpp"

namespace gufo::models::nemochonk {

ext::TextLoraRegistration Engine::RegisterLora(const std::string& path) {
  const std::string architecture(
      reader().GetMetadataString("general.architecture").value_or(""));
  if (architecture != "nemochonk")
    throw std::invalid_argument(path +
                                ": NemoChonk adapter needs architecture "
                                "nemochonk");
  const std::vector<lora::TextSite> sites = LoraSites(config_);
  auto adapter = ReadLoraAdapter(path, architecture, sites, &reader(),
                                 ext::HostSnapshotCeilingBytes());
  const auto on_head = [&](const lora::TextPair& pair) {
    return sites[pair.declaration].id == LoraOutputSite(config_.n_layers);
  };
  if (head_update_ == nullptr && std::ranges::any_of(adapter.pairs, on_head)) {
    constexpr std::size_t bytes =
        std::size_t{kMaxBatchRows} * Config::kVocab * sizeof(float);
    void* update = nullptr;
    HIP_CHECK(hipMalloc(&update, bytes));
    owned_.push_back(update);
    head_update_ = static_cast<float*>(update);
    weight_bytes_ += bytes;
  }
  return hip::UploadDeviceLora(lora_model_, path, sites, std::move(adapter));
}

ext::TextLoraRegistration Engine::RegisterSteering(const std::string& path,
                                                   ext::TextAdapterKind kind) {
  const std::string architecture(
      reader().GetMetadataString("general.architecture").value_or(""));
  if (architecture != "nemochonk")
    throw std::invalid_argument(path +
                                ": NemoChonk steering vector needs "
                                "architecture nemochonk");
  std::vector<hip::SteeringLayerSites> layers;
  layers.reserve(config_.n_layers);
  for (std::uint32_t il = 0; il < config_.n_layers; ++il) {
    const auto mixer = LoraSite(il, LoraSlot::kMixerOut);
    const auto ffn = LoraSite(il, LoraSlot::kFfnDown);
    const bool has_ffn = config_.blocks.at(il).ffn != Ffn::kNone;
    std::vector<std::uint32_t> writes{mixer};
    if (has_ffn)
      writes.push_back(ffn);
    layers.push_back({std::move(writes), has_ffn ? ffn : mixer});
  }
  return hip::RegisterDeviceSteering(lora_model_, path, architecture,
                                     Config::kEmbd, layers, kind);
}

bool Engine::InstallLora(
    Session& session, std::shared_ptr<const ext::TextLoraSelection> selection) {
  const bool requested = selection && !selection->empty();
  if (!requested && !session.lora_)
    return false;
  if (session.lora_ && session.lora_->selection == selection)
    return false;
  // No kernel may still read the factors of the plan being replaced.
  // Preserve the host's device-loss classification. A failed drain must
  // not publish the replacement selection or release the old factors.
  for (auto stream : {stream_, side_, idx_side_})
    if (stream != nullptr)
      HIP_CHECK(hipStreamSynchronize(stream));
  return hip::DeviceLoraPlan::Install(
      session.lora_, session.retired_lora_, lora_model_,
      LoraSiteCount(config_.n_layers), std::move(selection),
      session.lora_scratch_);
}

}  // namespace gufo::models::nemochonk
