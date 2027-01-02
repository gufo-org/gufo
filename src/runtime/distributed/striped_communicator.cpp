#include "src/runtime/distributed/striped_communicator.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gufo::distributed {
namespace {

class StripedCommunicator final : public TpCommunicator {
public:
  explicit StripedCommunicator(
      std::vector<std::shared_ptr<TpCommunicator>> rails)
      : rails_(std::move(rails)) {}

  [[nodiscard]] std::uint32_t rank() const noexcept override {
    return rails_.front()->rank();
  }
  [[nodiscard]] std::uint32_t world_size() const noexcept override {
    return rails_.front()->world_size();
  }
  [[nodiscard]] int device_index() const noexcept override {
    return rails_.front()->device_index();
  }

  [[nodiscard]] std::string Describe() const override {
    std::string out = "striped_rails=" + std::to_string(rails_.size()) + " [";
    for (std::size_t i = 0; i < rails_.size(); ++i) {
      if (i != 0)
        out += " | ";
      out += rails_[i]->Describe();
    }
    return out + "]";
  }

  [[nodiscard]] std::size_t MaxPartialBytes() const noexcept override {
    std::size_t bytes = rails_.front()->MaxPartialBytes();
    for (const auto& rail : rails_) {
      bytes = std::min(bytes, rail->MaxPartialBytes());
    }
    return bytes;
  }

  void SetSmallExchangeBytes(std::size_t bytes) override {
    for (const auto& rail : rails_)
      rail->SetSmallExchangeBytes(bytes);
  }

  [[nodiscard]] Resident ResidentBytes() const noexcept override {
    Resident total{};
    for (const auto& rail : rails_) {
      const Resident bytes = rail->ResidentBytes();
      total.device_bytes += bytes.device_bytes;
      total.pinned_host_bytes += bytes.pinned_host_bytes;
    }
    return total;
  }

  [[nodiscard]] bool BeginOperation(std::uint64_t scope_id,
                                    std::string* error) override {
    for (const auto& rail : rails_) {
      if (!rail->BeginOperation(scope_id, error))
        return false;
    }
    return true;
  }

  [[nodiscard]] bool EndOperation(std::uint64_t scope_id,
                                  std::string* error) override {
    for (const auto& rail : rails_) {
      if (!rail->EndOperation(scope_id, error))
        return false;
    }
    return true;
  }

  [[nodiscard]] const float* ExchangePartial(const float* data,
                                             std::size_t bytes,
                                             hipStream_t stream,
                                             std::string* error) override {
    return NextRail()->ExchangePartial(data, bytes, stream, error);
  }

  [[nodiscard]] bool StartPartial(const float* data, std::size_t bytes,
                                  hipStream_t stream,
                                  std::string* error) override {
    TpCommunicator* rail = NextRail();
    if (!rail->StartPartial(data, bytes, stream, error))
      return false;
    started_.push_back(rail);
    return true;
  }

  [[nodiscard]] const float* FinishPartial(std::size_t bytes,
                                           std::string* error) override {
    if (started_.empty()) {
      if (error != nullptr) {
        *error = "striped communicator: no started exchange to finish";
      }
      return nullptr;
    }
    TpCommunicator* rail = started_.front();
    started_.pop_front();
    return rail->FinishPartial(bytes, error);
  }

  [[nodiscard]] bool QueuePartial(std::size_t bytes, QueuedPartial* partial,
                                  std::string* error) override {
    return NextRail()->QueuePartial(bytes, partial, error);
  }

  [[nodiscard]] bool CheckQueued(std::string* error) override {
    for (const auto& rail : rails_) {
      if (!rail->CheckQueued(error))
        return false;
    }
    return true;
  }

  [[nodiscard]] bool TransferBulk(const void* send_data, std::size_t send_bytes,
                                  bool send_is_device, void* recv_data,
                                  std::size_t recv_bytes, bool recv_is_device,
                                  hipStream_t stream,
                                  std::string* error) override {
    return rails_.front()->TransferBulk(send_data, send_bytes, send_is_device,
                                        recv_data, recv_bytes, recv_is_device,
                                        stream, error);
  }

  void Abort(const std::string& reason) noexcept override {
    for (const auto& rail : rails_)
      rail->Abort(reason);
  }

private:
  [[nodiscard]] TpCommunicator* NextRail() noexcept {
    TpCommunicator* rail = rails_[next_ % rails_.size()].get();
    ++next_;
    return rail;
  }

  std::vector<std::shared_ptr<TpCommunicator>> rails_;
  std::uint64_t next_{0};
  std::deque<TpCommunicator*> started_;
};

}  // namespace

std::shared_ptr<TpCommunicator> CreateStripedCommunicator(
    std::vector<std::shared_ptr<TpCommunicator>> rails) {
  if (rails.empty())
    return nullptr;
  if (rails.size() == 1)
    return rails.front();
  return std::make_shared<StripedCommunicator>(std::move(rails));
}

}  // namespace gufo::distributed
