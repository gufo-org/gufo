// Gufo's component cache over Loom rows: named device checkpoints, or
// portable checkpoint images when a disk tier is configured.
#ifndef GUFO_LOOM_CACHE_HPP_
#define GUFO_LOOM_CACHE_HPP_

#include "loom_model.hpp"

namespace gufo::loom {

// ---------------------------------------------------------------- cache ---

// Free Loom rows, shared by the adapter and its slots.
struct RowPool {
  std::mutex mutex;
  std::vector<bool> used;
};

// Releases a checkpoint that no cache payload names.
struct ReleaseCheckpoint {
  std::shared_ptr<LoomModel> model;
  void operator()(loom_text_embed_checkpoint_t* checkpoint) const {
    std::lock_guard lock(model->mutex());
    loom_text_embed_checkpoint_release(model->embed(), checkpoint);
  }
};
using OwnedCheckpoint =
    std::unique_ptr<loom_text_embed_checkpoint_t, ReleaseCheckpoint>;

inline constexpr std::size_t kImageHeaderBytes = 64;

class LoomSlot final : public cache::Slot {
public:
  LoomSlot(std::uint32_t row, std::shared_ptr<RowPool> pool)
      : row_(row), pool_(std::move(pool)) {}
  ~LoomSlot() override {
    std::lock_guard lock(pool_->mutex);
    pool_->used[row_] = false;
  }
  [[nodiscard]] bool IsValid() const noexcept override { return true; }
  [[nodiscard]] std::uint32_t row() const { return row_; }
  // Tokens Gufo counts as consumed, and the prompt token still deferred
  // (consumed by Gufo's count, not yet by the Loom row).
  std::size_t position{0};
  std::int64_t deferred{-1};
  // A restore in progress loaded its checkpoint.
  bool restore_ok{false};
  // The Loom row must be reset before reuse.
  bool stale{true};
  // Image mode, a restore in progress: the checkpoint its bytes are written
  // to, the image header, the private bytes that arrived, and which rows did.
  OwnedCheckpoint restore;
  std::array<std::uint8_t, kImageHeaderBytes> restore_header{};
  std::size_t restore_private_bytes{0};
  std::vector<bool> restore_have;

private:
  std::uint32_t row_;
  std::shared_ptr<RowPool> pool_;
};

// The one component: the row endpoint, held on device by a Loom checkpoint
// and named in Gufo's cache by {checkpoint id, deferred token}.
inline constexpr cache::ComponentId kEndpoint{1};
inline const cache::ComponentDescriptor kEndpointDescriptor{
    .id = kEndpoint,
    .layout_version = 1,
    .kind = cache::ComponentKind::kPrivateState,
    .state_bytes = kMarkerBytes,
};

// Image mode (a disk cache is configured): the checkpoint travels as bytes.
// Full Loom pages are append rows (rows_per_page equal slices of each); a
// header, the fixed state and the partial last page are private state. Bytes
// move between Gufo's buffers and device pages a piece at a time: a whole
// image is gigabytes, so the host never holds one.
inline constexpr cache::ComponentId kImageState{2};
inline constexpr cache::ComponentId kImagePages{3};
inline constexpr cache::Rows kPagesPerChunk = 4;
inline constexpr std::uint32_t kImageMagic = 0x4c4d4931;  // "LMI1"
struct ImageHeader {
  std::uint32_t magic;
  std::uint32_t loom_position;
  std::uint64_t position;  // Gufo's count (includes a deferred token)
  std::int64_t deferred;
  std::uint32_t source_position;
  std::int32_t token;
  std::int32_t has_prediction;
};
static_assert(sizeof(ImageHeader) <= kImageHeaderBytes);

// Rows are equal slices of the image's page bytes, small enough for Gufo's
// disk staging buffer (one token's slice of a page when it divides evenly).
inline constexpr std::size_t kMaxImageRowBytes = std::size_t{512} << 10;
struct ImageLayout {
  std::uint32_t block_size;
  std::size_t fixed_bytes;
  std::size_t page_bytes;
  std::size_t rows_per_page;
  [[nodiscard]] std::size_t private_bytes() const {
    return kImageHeaderBytes + fixed_bytes + page_bytes;
  }
  [[nodiscard]] std::size_t row_bytes() const {
    return page_bytes / rows_per_page;
  }
  // Where full page `page` starts in an image.
  [[nodiscard]] std::size_t page_offset(std::size_t page) const {
    return fixed_bytes + page * page_bytes;
  }
  // Calls header, fixed and page with the part of private bytes
  // [offset, offset + size) each holds: (offset in it, offset in the bytes,
  // size).
  template<class Header, class Fixed, class Page>
  void ForPrivate(std::size_t offset, std::size_t size, Header&& header,
                  Fixed&& fixed, Page&& page) const {
    std::size_t start = 0;
    const auto part = [&](std::size_t bytes, auto& use) {
      const std::size_t begin = std::max(offset, start);
      const std::size_t end = std::min(offset + size, start + bytes);
      if (begin < end)
        use(begin - start, begin - offset, end - begin);
      start += bytes;
    };
    part(kImageHeaderBytes, header);
    part(fixed_bytes, fixed);
    part(page_bytes, page);
  }
  // The smallest even split of a page into rows that fit.
  static std::optional<std::size_t> RowsPerPage(std::size_t page_bytes,
                                                std::size_t block_size) {
    if (page_bytes % block_size == 0 &&
        page_bytes / block_size <= kMaxImageRowBytes)
      return block_size;
    for (std::size_t rows = 1; rows <= page_bytes; ++rows)
      if (page_bytes % rows == 0 && page_bytes / rows <= kMaxImageRowBytes)
        return rows;
    return std::nullopt;
  }
};

class DoneSignal final : public cache::CompletionSignal {
public:
  explicit DoneSignal(cache::TransferResult result) : result_(result) {}
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return result_;
  }

private:
  cache::TransferResult result_;
};

inline cache::Completion Done(bool ok) {
  return cache::Completion(std::make_unique<DoneSignal>(
      ok ? cache::TransferResult::kSucceeded : cache::TransferResult::kFailed));
}

struct Endpoint {
  std::uint64_t checkpoint;
  std::int64_t deferred;
};

// Owns the bytes of one cache payload; the checkpoint they name lives as
// long as Gufo keeps the payload.
struct EndpointPayload {
  std::shared_ptr<LoomModel> model;
  std::array<std::byte, kMarkerBytes> bytes{};
  ~EndpointPayload() {
    Endpoint endpoint{};
    std::memcpy(&endpoint, bytes.data(), sizeof(endpoint));
    if (endpoint.checkpoint != 0)
      model->Release(endpoint.checkpoint);
  }
};

class LoomAdapter final : public cache::Adapter {
public:
  LoomAdapter(std::shared_ptr<LoomModel> model, std::uint32_t rows,
              std::optional<ImageLayout> images)
      : model_(std::move(model)),
        pool_(std::make_shared<RowPool>()),
        images_(images) {
    pool_->used.assign(rows, false);
    if (images_) {
      image_components_ = {
          cache::ComponentDescriptor{
              .id = kImageState,
              .layout_version = 1,
              .kind = cache::ComponentKind::kPrivateState,
              .state_bytes = images_->private_bytes()},
          cache::ComponentDescriptor{
              .id = kImagePages,
              .layout_version = 1,
              .kind = cache::ComponentKind::kAppendRows,
              .row_bytes = images_->row_bytes(),
              .rows_per_chunk = kPagesPerChunk * images_->rows_per_page}};
    }
  }
  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    // Endpoint mode names device checkpoints (never written to disk); image
    // mode carries portable bytes. A prefill pass is one Loom epoch, so grid
    // captures keep to pass ends and halves (PlanPrefill).
    return {.continuation = true,
            .persistent_encoding = images_.has_value(),
            .grid_on_pass_ends = true};
  }
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    if (images_)
      return image_components_;
    return std::span(&kEndpointDescriptor, 1);
  }
  // From Loom's own driver: asking HIP would open the GPU a second time in a
  // process that never uses HIP.
  [[nodiscard]] std::optional<std::string> DeviceArch() const override {
    return model_->device_arch();
  }
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    std::string id = std::string("loom-text-2:") + model_->info().model_id;
    if (images_)
      id += ":image-1:" + std::to_string(images_->block_size) + ":" +
            std::to_string(images_->rows_per_page) + ":" +
            std::to_string(images_->fixed_bytes) + ":" +
            std::to_string(images_->page_bytes) + ":" + model_->Fingerprint();
    return cache::Identity(id.begin(), id.end());
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override {
    std::lock_guard lock(pool_->mutex);
    for (std::uint32_t row = 0; row < pool_->used.size(); ++row) {
      if (!pool_->used[row]) {
        pool_->used[row] = true;
        return std::make_unique<LoomSlot>(row, pool_);
      }
    }
    throw cache::ResourceExhausted();
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    const auto& loom = dynamic_cast<const LoomSlot&>(slot);
    if (images_) {
      const std::size_t consumed = loom.position - (loom.deferred >= 0 ? 1 : 0);
      return {{.id = kImageState, .valid_rows = loom.position},
              {.id = kImagePages,
               .valid_rows =
                   consumed / images_->block_size * images_->rows_per_page}};
    }
    return {{.id = kEndpoint, .valid_rows = loom.position}};
  }
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override {
    std::vector<cache::Rows> boundaries;
    if (first >= end)
      return boundaries;
    const cache::Rows step =
        std::max<cache::Rows>(model_->info().prefill_capacity, 1);
    for (cache::Rows at = first + step; at < end; at += step)
      boundaries.push_back(at);
    boundaries.push_back(end);
    return boundaries;
  }
  void BeginRestore(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& loom = dynamic_cast<LoomSlot&>(slot);
    loom.restore_ok = false;
    loom.position = positions.empty() ? 0 : positions.front().valid_rows;
    if (images_) {
      std::size_t rows = 0;
      for (const auto& position : positions) {
        if (position.id == kImageState)
          loom.position = position.valid_rows;
        if (position.id == kImagePages)
          rows = position.valid_rows;
      }
      BeginImageRestore(loom, rows);
    }
  }

  // Frees the row's pages and creates the checkpoint that takes the image's
  // bytes. The pool holds one context per session, so the old and the restored
  // pages do not fit together once they exceed one.
  void BeginImageRestore(LoomSlot& loom, std::size_t rows) {
    loom.restore.reset();
    loom.restore_header.fill(0);
    loom.restore_private_bytes = 0;
    loom.restore_have.assign(rows, false);
    std::lock_guard lock(model_->mutex());
    auto* embed = model_->embed();
    loom.stale = true;
    loom_text_embed_row_end(embed, loom.row());
    model_->Run(loom_text_embed_row_reset(embed, loom.row()), "reset");
    if (loom.position == 0)
      return;
    loom_text_embed_checkpoint_t* checkpoint = nullptr;
    // Gufo's position counts a deferred token the row has not consumed: a page
    // only that token would start is returned when the restore finishes.
    if (model_->Check(
            loom_text_embed_checkpoint_create(
                embed, static_cast<std::uint32_t>(loom.position), &checkpoint),
            "create checkpoint", 1) != 0)
      throw cache::ResourceExhausted();
    loom.restore = OwnedCheckpoint(checkpoint, ReleaseCheckpoint{model_});
  }

  void ReadImageLocked(const LoomSlot& slot, std::size_t offset,
                       std::span<std::byte> bytes) const {
    model_->Check(
        loom_text_embed_row_image_read(
            model_->embed(), slot.row(), offset,
            reinterpret_cast<std::uint8_t*>(bytes.data()), bytes.size()),
        "read checkpoint image");
  }
  void WriteImageLocked(const LoomSlot& slot, std::size_t offset,
                        std::span<const std::byte> bytes) const {
    model_->Check(
        loom_text_embed_checkpoint_write(
            model_->embed(), slot.restore.get(), offset,
            reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
        "write checkpoint image");
  }

  [[nodiscard]] cache::Completion CapturePrivatePiece(
      const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<std::byte> bytes, cache::Stream& stream) override {
    if (!images_)
      return cache::Adapter::CapturePrivatePiece(slot, id, offset, bytes,
                                                 stream);
    const auto& loom = dynamic_cast<const LoomSlot&>(slot);
    if (offset > images_->private_bytes() ||
        bytes.size() > images_->private_bytes() - offset)
      return Done(false);
    std::lock_guard lock(model_->mutex());
    loom_text_embed_checkpoint_info_t info{};
    loom_text_embed_row_image_info(model_->embed(), loom.row(), &info);
    if (info.position == 0)
      return Done(false);
    try {
      images_->ForPrivate(
          offset, bytes.size(),
          [&](std::size_t at, std::size_t from, std::size_t size) {
            const ImageHeader header{.magic = kImageMagic,
                                     .loom_position = info.position,
                                     .position = loom.position,
                                     .deferred = loom.deferred,
                                     .source_position = info.source_position,
                                     .token = info.token,
                                     .has_prediction = info.has_prediction};
            std::array<std::byte, kImageHeaderBytes> all{};
            std::memcpy(all.data(), &header, sizeof(header));
            std::memcpy(bytes.data() + from, all.data() + at, size);
          },
          [&](std::size_t at, std::size_t from, std::size_t size) {
            ReadImageLocked(loom, at, bytes.subspan(from, size));
          },
          [&](std::size_t at, std::size_t from, std::size_t size) {
            // The partial last page; zeros when the position ends a page.
            const auto page = bytes.subspan(from, size);
            if (info.position % images_->block_size == 0)
              std::ranges::fill(page, std::byte{0});
            else
              ReadImageLocked(
                  loom,
                  images_->page_offset(info.position / images_->block_size) +
                      at,
                  page);
          });
    } catch (const std::exception&) {
      return Done(false);
    }
    return Done(true);
  }
  [[nodiscard]] cache::Completion CapturePrivate(
      const cache::Slot& slot, cache::ComponentId id,
      std::span<std::byte> bytes, cache::Stream& stream) override {
    if (images_)
      return CapturePrivatePiece(slot, id, 0, bytes, stream);
    const auto& loom = dynamic_cast<const LoomSlot&>(slot);
    std::lock_guard lock(model_->mutex());
    // Loom pins only a nonempty row.
    if (loom_text_embed_row_position(model_->embed(), loom.row()) == 0)
      return Done(false);
    loom_text_embed_checkpoint_t* checkpoint = nullptr;
    if (model_->Run(
            loom_text_embed_row_pin(model_->embed(), loom.row(), &checkpoint),
            "pin", 1) != 0)
      return Done(false);
    const Endpoint endpoint{model_->Keep(checkpoint), loom.deferred};
    std::memcpy(bytes.data(), &endpoint,
                std::min(bytes.size(), sizeof(endpoint)));
    return Done(true);
  }
  [[nodiscard]] cache::Completion CopyRowsOut(
      const cache::Slot& slot, cache::ComponentId, cache::Rows first,
      cache::Rows end, std::span<std::byte> bytes, cache::Stream&) override {
    if (!images_)
      throw std::logic_error("loom endpoints have no rows");
    const auto& loom = dynamic_cast<const LoomSlot&>(slot);
    const std::size_t size = (end - first) * images_->row_bytes();
    if (end < first || bytes.size() < size)
      return Done(false);
    std::lock_guard lock(model_->mutex());
    try {
      ReadImageLocked(loom, images_->fixed_bytes + first * images_->row_bytes(),
                      bytes.first(size));
    } catch (const std::exception&) {
      return Done(false);
    }
    return Done(true);
  }
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot& slot,
                                             cache::ComponentId,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte> bytes,
                                             cache::Stream&) override {
    if (!images_)
      throw std::logic_error("loom endpoints have no rows");
    auto& loom = dynamic_cast<LoomSlot&>(slot);
    const std::size_t size = (end - first) * images_->row_bytes();
    if (end < first || end > loom.restore_have.size() || bytes.size() < size ||
        !loom.restore)
      return Done(false);
    try {
      std::lock_guard lock(model_->mutex());
      WriteImageLocked(loom,
                       images_->fixed_bytes + first * images_->row_bytes(),
                       bytes.first(size));
    } catch (const std::exception&) {
      return Done(false);
    }
    for (cache::Rows row = first; row < end; ++row)
      loom.restore_have[row] = true;
    return Done(true);
  }
  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, cache::Stream& stream) override {
    if (!images_)
      return cache::Adapter::LoadPrivatePiece(slot, id, offset, bytes, stream);
    auto& loom = dynamic_cast<LoomSlot&>(slot);
    if (offset > images_->private_bytes() ||
        bytes.size() > images_->private_bytes() - offset || !loom.restore)
      return Done(false);
    try {
      std::lock_guard lock(model_->mutex());
      images_->ForPrivate(
          offset, bytes.size(),
          [&](std::size_t at, std::size_t from, std::size_t size) {
            std::memcpy(loom.restore_header.data() + at, bytes.data() + from,
                        size);
          },
          [&](std::size_t at, std::size_t from, std::size_t size) {
            WriteImageLocked(loom, at, bytes.subspan(from, size));
          },
          [&](std::size_t at, std::size_t from, std::size_t size) {
            // The page after the full ones; a position that ends a page has
            // none, and its bytes here are zeros.
            const std::size_t page =
                loom.restore_have.size() / images_->rows_per_page;
            if (page * images_->block_size < loom.position)
              WriteImageLocked(loom, images_->page_offset(page) + at,
                               bytes.subspan(from, size));
          });
    } catch (const std::exception&) {
      return Done(false);
    }
    loom.restore_private_bytes += bytes.size();
    return Done(true);
  }
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot& slot,
                                              cache::ComponentId id,
                                              std::span<const std::byte> bytes,
                                              cache::Stream& stream) override {
    if (images_)
      return LoadPrivatePiece(slot, id, 0, bytes, stream);
    auto& loom = dynamic_cast<LoomSlot&>(slot);
    Endpoint endpoint{};
    std::memcpy(&endpoint, bytes.data(),
                std::min(bytes.size(), sizeof(endpoint)));
    std::lock_guard lock(model_->mutex());
    const auto* checkpoint = model_->Use(endpoint.checkpoint);
    int restored = 0;
    if (checkpoint != nullptr)
      model_->Run(loom_text_embed_row_restore(model_->embed(), loom.row(),
                                              checkpoint, &restored),
                  "restore");
    loom.restore_ok = restored != 0;
    loom.deferred = endpoint.deferred;
    loom.stale = !loom.restore_ok;
    return Done(loom.restore_ok);
  }
  [[nodiscard]] bool Validate(
      cache::Slot& slot, std::span<const cache::ComponentPosition>) override {
    auto& loom = dynamic_cast<LoomSlot&>(slot);
    if (images_ && !loom.restore_ok)
      loom.restore_ok = FinishImageRestore(loom);
    return loom.restore_ok;
  }

  // Completes the checkpoint once all its bytes arrived and restores the row
  // from it.
  bool FinishImageRestore(LoomSlot& loom) {
    if (!loom.restore ||
        loom.restore_private_bytes < images_->private_bytes() ||
        std::ranges::find(loom.restore_have, false) != loom.restore_have.end())
      return false;
    ImageHeader header{};
    std::memcpy(&header, loom.restore_header.data(), sizeof(header));
    if (header.magic != kImageMagic || header.position != loom.position ||
        header.loom_position == 0 || header.loom_position > header.position ||
        loom.restore_have.size() !=
            header.loom_position / images_->block_size * images_->rows_per_page)
      return false;
    const loom_text_embed_checkpoint_info_t info{
        .position = header.loom_position,
        .source_position = header.source_position,
        .token = header.token,
        .has_prediction = header.has_prediction};
    std::lock_guard lock(model_->mutex());
    auto* embed = model_->embed();
    model_->Check(
        loom_text_embed_checkpoint_finish(embed, loom.restore.get(), &info),
        "finish checkpoint");
    int restored = 0;
    model_->Run(loom_text_embed_row_restore(embed, loom.row(),
                                            loom.restore.get(), &restored),
                "restore");
    // The row shares the checkpoint's pages and keeps them.
    loom.restore.reset();
    loom.deferred = header.deferred;
    loom.stale = restored == 0;
    return restored != 0;
  }
  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override {
    auto& loom = dynamic_cast<LoomSlot&>(slot);
    loom.restore.reset();
    loom.restore_have.clear();
    loom.position = 0;
    loom.deferred = -1;
    loom.restore_ok = false;
    loom.stale = true;
    return true;
  }

private:
  std::shared_ptr<LoomModel> model_;
  std::shared_ptr<RowPool> pool_;
  std::optional<ImageLayout> images_;
  std::array<cache::ComponentDescriptor, 2> image_components_{};
};

class NullStream final : public cache::Stream {
public:
  [[nodiscard]] cache::TransferResult Synchronize() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

}  // namespace gufo::loom

#endif  // GUFO_LOOM_CACHE_HPP_
