#include "src/models/minimax_h3/weight_loader.hpp"

#include <gufo/ext/platform/mapped_file.hpp>
#include <utility>
#include <vector>

namespace gufo::minimax_h3 {

std::unique_ptr<WeightLoader> WeightLoader::Create(
    const ModelInventory& inventory, std::string* error) {
  // The upload keeps its own handles, so these close on return.
  struct Files {
    ~Files() {
      for (const auto& region : regions)
        platform::CloseFile(region.file_descriptor);
    }
    std::vector<core::GgufMappedRegion> regions;
  } files;
  for (const ShardDescriptor& shard : inventory.shards()) {
    const auto path = inventory.model_root() / shard.relative_path;
    std::string open_error;
    const platform::PlatformFile file =
        platform::OpenReadFile(path, &open_error);
    if (!platform::FileValid(file)) {
      if (error != nullptr)
        *error =
            "cannot open MiniMax H3 shard " + path.string() + ": " + open_error;
      return nullptr;
    }
    files.regions.push_back(
        {nullptr, static_cast<std::size_t>(shard.file_bytes), file, path});
  }
  std::unique_ptr<WeightLoader> loader(new WeightLoader());
  loader->inventory_ = &inventory;
  std::string upload_error;
  loader->upload_ = hip::WeightUpload::Create(files.regions, &upload_error);
  if (loader->upload_ == nullptr) {
    if (error != nullptr)
      *error = "MiniMax H3 weight loader: " + upload_error;
    return nullptr;
  }
  return loader;
}

template<typename Copy>
bool WeightLoader::Queue(const TensorDescriptor& descriptor,
                         const CancellationToken* cancellation,
                         const Copy& copy, std::string* error) {
  if (cancellation != nullptr && cancellation->IsCancelled()) {
    if (error != nullptr)
      *error = "MiniMax H3 weight load cancelled before " + descriptor.name;
    return false;
  }
  const auto shards = inventory_->shards();
  std::size_t shard = 0;
  while (shard < shards.size() &&
         shards[shard].relative_path != descriptor.shard)
    ++shard;
  std::string upload_error = "shard is not part of the model inventory";
  if (shard < shards.size() &&
      copy(static_cast<std::uint32_t>(shard), &upload_error))
    return true;
  if (error != nullptr)
    *error =
        "loading MiniMax H3 tensor " + descriptor.name + ": " + upload_error;
  return false;
}

bool WeightLoader::Load(const TensorDescriptor& descriptor, void* device,
                        const CancellationToken* cancellation,
                        std::string* error) {
  return Queue(
      descriptor, cancellation,
      [&](std::uint32_t shard, std::string* failure) {
        return upload_->Copy(shard, descriptor.file_offset,
                             static_cast<std::size_t>(descriptor.payload_bytes),
                             device, failure);
      },
      error);
}

bool WeightLoader::LoadColumns(const TensorDescriptor& descriptor,
                               std::size_t row_bytes, std::size_t offset,
                               std::size_t bytes, void* device,
                               const CancellationToken* cancellation,
                               std::string* error) {
  return Queue(
      descriptor, cancellation,
      [&](std::uint32_t shard, std::string* failure) {
        const hip::WeightUpload::ColumnRange range{offset, bytes};
        return upload_->CopyColumns(
            shard, descriptor.file_offset,
            static_cast<std::size_t>(descriptor.payload_bytes) / row_bytes,
            row_bytes, {&range, 1}, device, failure);
      },
      error);
}

bool WeightLoader::Finish(std::string* error) {
  return Wait(Position(), error);
}

std::uint64_t WeightLoader::Position() const {
  return upload_->Position();
}

bool WeightLoader::Wait(std::uint64_t position, std::string* error) {
  std::string upload_error;
  if (upload_->Wait(position, &upload_error))
    return true;
  if (error != nullptr)
    *error = "MiniMax H3 weight load failed: " + upload_error;
  return false;
}

}  // namespace gufo::minimax_h3
